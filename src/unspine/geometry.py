"""Common geometric unwarping utilities: map validation, single-pass remap, UV mesh overlay, and curvature metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class GeometryResult:
    engine: str  # "uvdoc" | "mesh" | "homography"
    map_x: np.ndarray  # float32 H x W (raw pixel centers)
    map_y: np.ndarray  # float32 H x W (raw pixel centers)
    unwarped_rgb: np.ndarray  # uint8 H x W x 3
    mesh_overlay_rgb: np.ndarray  # uint8 Hr x Wr x 3
    curvature_before: float | None
    curvature_after: float | None
    clamped_count: int
    model_sha256: str | None = None
    fallback_reason: str | None = None
    flags: list[str] = field(default_factory=list)


def estimate_output_size(
    page_quad_crop: np.ndarray,
    *,
    requested_size: tuple[int, int] | None = None,
    max_long_edge: int = 4096,
) -> tuple[int, int]:
    """Estimate (out_w, out_h) from opposite boundary lengths, capped at max_long_edge unless explicitly sized."""
    if requested_size is not None:
        return int(requested_size[0]), int(requested_size[1])
    q = np.asarray(page_quad_crop, dtype=np.float32)
    top_w = float(np.linalg.norm(q[1] - q[0]))
    bot_w = float(np.linalg.norm(q[2] - q[3]))
    left_h = float(np.linalg.norm(q[3] - q[0]))
    right_h = float(np.linalg.norm(q[2] - q[1]))
    w = max(64.0, 0.5 * (top_w + bot_w))
    h = max(64.0, 0.5 * (left_h + right_h))
    long_edge = max(w, h)
    if long_edge > max_long_edge:
        scale = max_long_edge / long_edge
        w *= scale
        h *= scale
    return int(round(w)), int(round(h))


def build_homography_map(
    page_quad_crop: np.ndarray,
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward map from output pixel centers (0..W-1, 0..H-1) to raw crop pixel centers via planar homography."""
    src_rect = np.array(
        [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
        dtype=np.float32,
    )
    dst_quad = np.asarray(page_quad_crop, dtype=np.float32).reshape(4, 2)
    H = cv2.getPerspectiveTransform(src_rect, dst_quad).astype(np.float64)

    xs = np.arange(out_w, dtype=np.float64)
    ys = np.arange(out_h, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)

    denom = H[2, 0] * grid_x + H[2, 1] * grid_y + H[2, 2]
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    map_x = ((H[0, 0] * grid_x + H[0, 1] * grid_y + H[0, 2]) / denom).astype(np.float32)
    map_y = ((H[1, 0] * grid_x + H[1, 1] * grid_y + H[1, 2]) / denom).astype(np.float32)
    return map_x, map_y


def validate_and_clamp_map(
    map_x: np.ndarray,
    map_y: np.ndarray,
    raw_h: int,
    raw_w: int,
    *,
    max_oob_fraction: float = 0.005,
) -> tuple[bool, str | None, np.ndarray, np.ndarray, int]:
    """Validate backward map finiteness, non-folding Jacobian, and bounds.

    Clamps tiny overshoots before final acceptance and returns (ok, reason, cx, cy, clamped_count).
    """
    if map_x.shape != map_y.shape or map_x.ndim != 2:
        return False, "invalid-map-shape", map_x, map_y, 0
    if not (np.all(np.isfinite(map_x)) and np.all(np.isfinite(map_y))):
        return False, "nonfinite-map", map_x, map_y, 0

    max_x = float(raw_w - 1)
    max_y = float(raw_h - 1)

    # Check severely out-of-bounds centers before clamping (allow 2 px tiny overshoot to be clamped cleanly)
    severe_oob = (map_x < -2.0) | (map_x > max_x + 2.0) | (map_y < -2.0) | (map_y > max_y + 2.0)
    oob_frac = float(np.mean(severe_oob))
    if oob_frac > max_oob_fraction:
        return False, f"out-of-bounds:{oob_frac:.4f}", map_x, map_y, 0

    any_oob = (map_x < 0.0) | (map_x > max_x) | (map_y < 0.0) | (map_y > max_y)
    clamped_count = int(np.sum(any_oob))
    cx = np.clip(map_x, 0.0, max_x).astype(np.float32)
    cy = np.clip(map_y, 0.0, max_y).astype(np.float32)

    # Check cell orientation (Jacobian determinant on coarse grid to catch folds / swaps)
    h, w = cx.shape
    step_y = max(1, h // 64)
    step_x = max(1, w // 48)
    sx = cx[::step_y, ::step_x]
    sy = cy[::step_y, ::step_x]
    if sx.shape[0] >= 3 and sx.shape[1] >= 3:
        dx_du = sx[:-1, 1:] - sx[:-1, :-1]
        dy_du = sy[:-1, 1:] - sy[:-1, :-1]
        dx_dv = sx[1:, :-1] - sx[:-1, :-1]
        dy_dv = sy[1:, :-1] - sy[:-1, :-1]
        det = dx_du * dy_dv - dy_du * dx_dv
        # Allow tiny zero-area boundary cells from clamping on the very outer ring, forbid interior inversions
        interior = det[1:-1, 1:-1] if det.shape[0] > 3 and det.shape[1] > 3 else det
        if interior.size > 0:
            neg_frac = float(np.mean(interior <= 0.0))
            if neg_frac > 0.002:
                return False, f"inverted-cells:{neg_frac:.4f}", cx, cy, clamped_count

    return True, None, cx, cy, clamped_count


def apply_backward_map(raw_rgb: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Single-pass bilinear resampling with BORDER_REPLICATE. Deterministic and byte-replayable."""
    return cv2.remap(
        raw_rgb,
        map_x.astype(np.float32, copy=False),
        map_y.astype(np.float32, copy=False),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def save_map_npz(path: Path, map_x: np.ndarray, map_y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=map_x.astype(np.float32), y=map_y.astype(np.float32))


def load_map_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["x"].astype(np.float32), data["y"].astype(np.float32)


def measure_textline_curvature(rgb: np.ndarray) -> float | None:
    """Measure median p95 absolute deviation of detected text-line tracks from fitted straight lines,
    normalized by image height. Returns None when fewer than 3 tracks are detected.
    """
    h, w = rgb.shape[:2]
    ana_w = min(900, max(360, w))
    scale = ana_w / float(w)
    ana_h = max(120, int(round(h * scale)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if scale != 1.0:
        gray = cv2.resize(gray, (ana_w, ana_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    # Local dark-ink binarization (resistant to uneven lighting/shadows)
    bg = cv2.GaussianBlur(gray, (31, 31), 0)
    diff = bg.astype(np.int16) - gray.astype(np.int16)
    ink = (diff > 18).astype(np.uint8) * 255
    # Exclude outer 3% border noise
    mx, my = int(round(ana_w * 0.03)), int(round(ana_h * 0.03))
    ink[:my, :] = 0
    ink[ana_h - my :, :] = 0
    ink[:, :mx] = 0
    ink[:, ana_w - mx :] = 0

    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    glyphs: list[tuple[float, float, float, float]] = []  # (cx, cy_base, bw, bh)
    min_h = max(4, int(round(ana_h * 0.005)))
    max_h = max(24, int(round(ana_h * 0.045)))
    max_w = max(24, int(round(ana_w * 0.06)))
    for i in range(1, n_labels):
        gx, gy, gw, gh, area = stats[i]
        if min_h <= gh <= max_h and 2 <= gw <= max_w and area >= 6:
            aspect = gw / float(gh)
            if 0.1 <= aspect <= 3.5:
                cx = float(centroids[i][0])
                cy_base = float(gy + gh)
                glyphs.append((cx, cy_base, float(gw), float(gh)))

    if len(glyphs) < 25:
        return None

    med_h = float(np.median([g[3] for g in glyphs]))
    # Keep body-size glyphs (within 0.50x .. 1.90x of median height)
    body = [g for g in glyphs if 0.50 * med_h <= g[3] <= 1.90 * med_h]
    body.sort(key=lambda g: g[0])
    if len(body) < 20:
        return None

    used = [False] * len(body)
    tracks: list[list[tuple[float, float]]] = []
    max_dx = max(20.0, 3.8 * med_h)
    max_dy = max(4.0, 0.55 * med_h)

    for i in range(len(body)):
        if used[i]:
            continue
        chain = [body[i]]
        used[i] = True
        while True:
            lx, ly, _, lh = chain[-1]
            # Extrapolate slight local slope from last 3 points
            if len(chain) >= 3:
                dx_p = chain[-1][0] - chain[-3][0]
                dy_p = chain[-1][1] - chain[-3][1]
                slope = float(np.clip(dy_p / max(dx_p, 1.0), -0.35, 0.35))
            else:
                slope = 0.0
            best_j = -1
            best_cost = 1e9
            for j in range(i + 1, len(body)):
                if used[j]:
                    continue
                nx, ny, _, nh = body[j]
                dx = nx - lx
                if dx < 0.0:
                    continue
                if dx > max_dx:
                    break
                pred_y = ly + slope * dx
                dy = abs(ny - pred_y)
                if dy <= max_dy and abs(nh - lh) <= 0.85 * med_h:
                    cost = dx + 4.5 * dy
                    if cost < best_cost:
                        best_cost = cost
                        best_j = j
            if best_j < 0:
                break
            used[best_j] = True
            chain.append(body[best_j])
        span = chain[-1][0] - chain[0][0]
        if len(chain) >= 12 and span >= 0.32 * ana_w:
            tracks.append([(g[0], g[1]) for g in chain])

    if len(tracks) < 3:
        return None

    p95_residuals: list[float] = []
    for pts in tracks:
        arr = np.asarray(pts, dtype=np.float64)
        xs = arr[:, 0]
        ys = arr[:, 1]
        # Bin into smooth local baseline medians (removes descenders g,p,q,y cleanly)
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        # First reject positive descender outliers (y notably below local 3-pt median)
        if len(ys) >= 7:
            local_med = np.array([float(np.median(ys[max(0, k - 2) : min(len(ys), k + 3)])) for k in range(len(ys))])
            keep = np.abs(ys - local_med) <= max(1.2, 0.14 * med_h)
            if int(np.sum(keep)) >= 8:
                xs, ys = xs[keep], ys[keep]
        # Robust straight-line fit: OLS -> trim > 2.5 MAD -> refit
        coef = np.polyfit(xs, ys, 1)
        res = np.abs(ys - (coef[0] * xs + coef[1]))
        mad = float(np.median(res)) + 1e-6
        inliers = res <= max(2.5 * 1.4826 * mad, 0.8)
        if int(np.sum(inliers)) >= 8:
            coef = np.polyfit(xs[inliers], ys[inliers], 1)
            res = np.abs(ys[inliers] - (coef[0] * xs[inliers] + coef[1]))
        p95_residuals.append(float(np.percentile(res, 95)) / float(ana_h))

    return round(float(np.median(p95_residuals)), 6)


def render_mesh_overlay(
    raw_rgb: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    *,
    planar_map_x: np.ndarray | None = None,
    planar_map_y: np.ndarray | None = None,
    n_cols: int = 25,
    n_rows: int = 33,
) -> np.ndarray:
    """Render the UV backward-mapping proof grid directly onto the untouched raw crop.

    - 25 columns x 33 rows traced at rounded evenly spaced output indices through every mapped point.
    - Antialiased cyan #43F4E2 (1.5 px per 1440 px width) over 3 px charcoal #101316 keyline,
      with every fourth line brighter (#B0FFF6).
    - Amber #FFB54A arrows at every fourth intersection from planar projection to M when displacement > 4 px.
    """
    hr, wr = raw_rgb.shape[:2]
    out_h, out_w = map_x.shape
    canvas = raw_rgb.copy()

    scale_factor = max(0.75, wr / 1440.0)
    key_thick = max(2, int(round(3.0 * scale_factor)))
    line_thick = max(1, int(round(1.5 * scale_factor)))
    major_thick = max(2, int(round(2.2 * scale_factor)))

    charcoal = (16, 19, 22)
    cyan = (67, 244, 226)
    cyan_bright = (186, 255, 248)
    amber = (255, 181, 74)

    col_indices = np.round(np.linspace(0, out_w - 1, n_cols)).astype(np.int32)
    row_indices = np.round(np.linspace(0, out_h - 1, n_rows)).astype(np.int32)

    # Sub-pixel fixed-point precision (shift=4) for crisp antialiased polylines
    shift = 4
    mult = float(1 << shift)

    def _draw_poly(pts_xy: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
        clipped = np.empty_like(pts_xy)
        clipped[:, 0] = np.clip(pts_xy[:, 0], 0.0, float(wr - 1))
        clipped[:, 1] = np.clip(pts_xy[:, 1], 0.0, float(hr - 1))
        ipts = np.round(clipped * mult).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [ipts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA, shift=shift)

    # Pass 1: charcoal keylines so cyan reads cleanly over both bright paper and dark charts
    for ci in col_indices:
        pts = np.stack([map_x[:, ci], map_y[:, ci]], axis=1)
        _draw_poly(pts, charcoal, key_thick)
    for ri in row_indices:
        pts = np.stack([map_x[ri, :], map_y[ri, :]], axis=1)
        _draw_poly(pts, charcoal, key_thick)

    # Pass 2: cyan mesh lines (every 4th line brighter & slightly heavier)
    for idx, ci in enumerate(col_indices):
        is_major = (idx % 4 == 0) or (idx == len(col_indices) - 1)
        pts = np.stack([map_x[:, ci], map_y[:, ci]], axis=1)
        _draw_poly(pts, cyan_bright if is_major else cyan, major_thick if is_major else line_thick)
    for idx, ri in enumerate(row_indices):
        is_major = (idx % 4 == 0) or (idx == len(row_indices) - 1)
        pts = np.stack([map_x[ri, :], map_y[ri, :]], axis=1)
        _draw_poly(pts, cyan_bright if is_major else cyan, major_thick if is_major else line_thick)

    # Pass 3: amber displacement arrows at every 4th intersection (planar -> M when disp > 4 px)
    if planar_map_x is not None and planar_map_y is not None:
        arrow_thick = max(2, int(round(2.0 * scale_factor)))
        for r_idx in range(0, len(row_indices), 4):
            ri = row_indices[r_idx]
            for c_idx in range(0, len(col_indices), 4):
                ci = col_indices[c_idx]
                px0, py0 = float(planar_map_x[ri, ci]), float(planar_map_y[ri, ci])
                px1, py1 = float(map_x[ri, ci]), float(map_y[ri, ci])
                disp = float(np.hypot(px1 - px0, py1 - py0))
                if disp > 4.0:
                    p0 = (int(round(np.clip(px0, 0, wr - 1))), int(round(np.clip(py0, 0, hr - 1))))
                    p1 = (int(round(np.clip(px1, 0, wr - 1))), int(round(np.clip(py1, 0, hr - 1))))
                    cv2.arrowedLine(
                        canvas,
                        p0,
                        p1,
                        charcoal,
                        thickness=arrow_thick + 2,
                        line_type=cv2.LINE_AA,
                        tipLength=0.32,
                    )
                    cv2.arrowedLine(
                        canvas,
                        p0,
                        p1,
                        amber,
                        thickness=arrow_thick,
                        line_type=cv2.LINE_AA,
                        tipLength=0.32,
                    )

    return canvas


def letterbox_contain(
    rgb: np.ndarray,
    target_w: int,
    target_h: int,
    bg_rgb: tuple[int, int, int] = (16, 19, 22),
) -> np.ndarray:
    """Fit rgb inside (target_w, target_h) preserving aspect ratio, centered on bg_rgb (#101316)."""
    h, w = rgb.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    out = np.empty((target_h, target_w, 3), dtype=np.uint8)
    out[:, :] = bg_rgb
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out
