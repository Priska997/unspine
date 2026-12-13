"""Deterministic geometric unwarping engine: paper boundary splines + text-line tracks + cylindrical stretch."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import LSQUnivariateSpline, PchipInterpolator, UnivariateSpline


@dataclass
class MeshFitResult:
    map_x: np.ndarray
    map_y: np.ndarray
    theta_deg: float
    bend_fraction: float
    track_count: int
    low_confidence: bool


def _robust_spline_1d(
    xs: np.ndarray,
    ys: np.ndarray,
    u_eval: np.ndarray,
    *,
    knot_step: float = 0.1,
) -> np.ndarray:
    """Fit a smooth cubic spline with MAD outlier rejection over normalized x in [0, 1]."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]

    # Deduplicate close x values by median y in narrow bins
    if len(xs) > 40:
        bins = np.linspace(xs[0], xs[-1], min(80, max(20, len(xs) // 2)))
        bx: list[float] = []
        by: list[float] = []
        for i in range(len(bins) - 1):
            m = (xs >= bins[i]) & (xs <= bins[i + 1] if i == len(bins) - 2 else xs < bins[i + 1])
            if np.any(m):
                bx.append(float(np.median(xs[m])))
                by.append(float(np.median(ys[m])))
        if len(bx) >= 6:
            xs = np.asarray(bx, dtype=np.float64)
            ys = np.asarray(by, dtype=np.float64)

    if len(xs) < 4:
        return np.interp(u_eval, xs, ys)

    # Initial smooth polynomial to reject > 2.5 MAD outliers
    deg = min(3, len(xs) - 1)
    p = np.polyfit(xs, ys, deg)
    res = np.abs(ys - np.polyval(p, xs))
    mad = float(np.median(res))
    thresh = max(2.5 * 1.4826 * mad, 0.008)
    inliers = res <= thresh
    if int(np.sum(inliers)) >= 5:
        xs = xs[inliers]
        ys = ys[inliers]

    # Ensure strictly increasing x
    uniq_x, inv = np.unique(xs, return_inverse=True)
    if len(uniq_x) < len(xs):
        uniq_y = np.array([float(np.median(ys[inv == i])) for i in range(len(uniq_x))], dtype=np.float64)
        xs, ys = uniq_x, uniq_y

    if len(xs) < 5:
        return np.interp(u_eval, xs, ys)

    x_min, x_max = float(xs[0]), float(xs[-1])
    span = x_max - x_min
    if span < 1e-4:
        return np.full_like(u_eval, float(np.median(ys)), dtype=np.float64)

    # Internal knots every knot_step strictly inside (x_min, x_max) with data support
    n_int = max(1, int(np.floor(span / knot_step)) - 1)
    knots = np.linspace(x_min, x_max, n_int + 2)[1:-1]
    # Keep only knots with points on both sides
    valid_knots = [k for k in knots if np.sum(xs < k) >= 2 and np.sum(xs > k) >= 2]
    # Also ensure every interval between knots has >= 1 point
    filtered_knots: list[float] = []
    prev_k = x_min
    for k in valid_knots:
        if np.sum((xs > prev_k) & (xs < k)) >= 1:
            filtered_knots.append(k)
            prev_k = k

    u_clamped = np.clip(u_eval, x_min, x_max)
    try:
        if len(filtered_knots) >= 1 and len(xs) >= len(filtered_knots) + 4:
            spl = LSQUnivariateSpline(xs, ys, t=filtered_knots, k=3)
            return np.asarray(spl(u_clamped), dtype=np.float64)
    except Exception:
        pass
    try:
        spl = UnivariateSpline(xs, ys, k=3, s=len(xs) * (0.004 ** 2))
        return np.asarray(spl(u_clamped), dtype=np.float64)
    except Exception:
        p = np.polyfit(xs, ys, min(3, len(xs) - 1))
        return np.asarray(np.polyval(p, u_clamped), dtype=np.float64)


def _cylindrical_x_of_u(u: np.ndarray, theta_deg: float, bend_a: float) -> np.ndarray:
    """Forward projection of arc-length u (0=spine, 1=outer edge) under inner cylindrical bend."""
    if theta_deg <= 1e-6:
        return u.astype(np.float64, copy=True)
    theta = np.deg2rad(theta_deg)
    a = float(np.clip(bend_a, 0.05, 0.95))
    r = a / theta
    d_inner = r * (np.sin(theta) - np.sin(theta - np.minimum(u, a) / r))
    d_outer = r * np.sin(theta) + np.maximum(0.0, u - a)
    d = np.where(u <= a, d_inner, d_outer)
    d1 = r * np.sin(theta) + (1.0 - a)
    return d / max(d1, 1e-9)


def _extract_paper_boundaries(
    ana_rgb: np.ndarray,
    pad_x_frac: float,
    pad_y_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """In canonical padded analysis view (spine on left, outer edge on right), trace top/bottom
    paper edges y_top(x_norm), y_bot(x_norm) and outer/spine edges.

    Normalized page coordinates cover [0, 1] x [0, 1] inside the padded image:
      px = (x_norm + pad_x_frac) / (1 + 2 * pad_x_frac) * (W - 1)
      py = (y_norm + pad_y_frac) / (1 + 2 * pad_y_frac) * (H - 1)
    """
    ah, aw = ana_rgb.shape[:2]
    lab = cv2.cvtColor(ana_rgb, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float32)

    # Sample interior paper region (central 40% x 50%) to estimate paper vs desk luminance
    iy0, iy1 = int(round(ah * 0.25)), int(round(ah * 0.75))
    ix0, ix1 = int(round(aw * 0.28)), int(round(aw * 0.72))
    inner_L = L[iy0:iy1, ix0:ix1]
    paper_L_hi = float(np.percentile(inner_L, 80))

    # Sample extreme top/bottom strips (desk) to estimate desk luminance
    top_strip = L[: max(4, int(round(ah * 0.04))), :]
    bot_strip = L[min(ah - 4, int(round(ah * 0.96))) :, :]
    desk_L = float(np.median(np.concatenate([top_strip.ravel(), bot_strip.ravel()])))

    # If there is clear paper-desk contrast, threshold midway (biased slightly toward desk to keep shadowed gutter paper)
    contrast = paper_L_hi - desk_L
    if contrast > 18.0:
        thresh_L = desk_L + 0.34 * contrast
        paper_mask = (L > thresh_L).astype(np.uint8) * 255
    else:
        _, paper_mask = cv2.threshold(L.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Also suppress clearly desk-colored warm-brown dark pixels (low L and brown chroma)
    # Close interior ink/charts so paper is a solid sheet
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, k_close)
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_OPEN, k_open)

    # Keep only the largest connected component overlapping the center
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(paper_mask, connectivity=8)
    if n_lbl > 1:
        cy, cx = ah // 2, aw // 2
        center_lbl = int(labels[cy, cx])
        if center_lbl == 0:
            areas = stats[1:, cv2.CC_STAT_AREA]
            center_lbl = int(np.argmax(areas)) + 1
        paper_mask = (labels == center_lbl).astype(np.uint8) * 255

    # Coordinate conversion helpers
    def px_to_xn(px: np.ndarray) -> np.ndarray:
        return (px / max(aw - 1.0, 1.0)) * (1.0 + 2.0 * pad_x_frac) - pad_x_frac

    def py_to_yn(py: np.ndarray) -> np.ndarray:
        return (py / max(ah - 1.0, 1.0)) * (1.0 + 2.0 * pad_y_frac) - pad_y_frac

    def xn_to_px(xn: float) -> int:
        return int(round(np.clip((xn + pad_x_frac) / (1.0 + 2.0 * pad_x_frac) * (aw - 1), 0, aw - 1)))

    # Scan columns across x_norm in [0.02, 0.98]
    c_start = xn_to_px(0.02)
    c_end = xn_to_px(0.98)
    top_xs: list[float] = []
    top_ys: list[float] = []
    bot_xs: list[float] = []
    bot_ys: list[float] = []

    mid_y = ah // 2
    for c in range(c_start, c_end + 1, 2):
        col = paper_mask[:, c]
        nz = np.flatnonzero(col > 0)
        if nz.size < max(20, int(0.35 * ah)):
            continue
        yt = float(nz[0])
        yb = float(nz[-1])
        if yt < mid_y and yb > mid_y:
            xn = float(px_to_xn(np.array([c], dtype=np.float64))[0])
            yn_t = float(py_to_yn(np.array([yt], dtype=np.float64))[0])
            yn_b = float(py_to_yn(np.array([yb], dtype=np.float64))[0])
            if -0.14 <= yn_t <= 0.25:
                top_xs.append(xn)
                top_ys.append(yn_t)
            if 0.75 <= yn_b <= 1.14:
                bot_xs.append(xn)
                bot_ys.append(yn_b)

    # Also detect exact outer edge x_outer (around x_norm ≈ 1.0) per row
    outer_ys: list[float] = []
    outer_xs: list[float] = []
    y_scan_0 = int(round(ah * 0.16))
    y_scan_1 = int(round(ah * 0.84))
    for r in range(y_scan_0, y_scan_1, 3):
        row = paper_mask[r, :]
        nz = np.flatnonzero(row > 0)
        if nz.size < max(20, int(0.35 * aw)):
            continue
        xr = float(nz[-1])
        xn_r = float(px_to_xn(np.array([xr], dtype=np.float64))[0])
        yn_r = float(py_to_yn(np.array([r], dtype=np.float64))[0])
        if 0.82 <= xn_r <= 1.08:
            outer_ys.append(yn_r)
            outer_xs.append(xn_r)

    return (
        np.asarray(top_xs, dtype=np.float64),
        np.asarray(top_ys, dtype=np.float64),
        np.asarray(bot_xs, dtype=np.float64),
        np.asarray(bot_ys, dtype=np.float64),
    )


def _extract_text_tracks(
    ana_rgb: np.ndarray,
    pad_x_frac: float,
    pad_y_frac: float,
    y_top_fn: np.ndarray,
    y_bot_fn: np.ndarray,
    u_grid: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[float, float, float]]]:
    """Extract horizontal text-line baseline tracks and glyph (x_norm, width, height) tuples.

    Returns:
      tracks: list of (x_norm_array, y_norm_array) per valid text line
      glyph_stats: list of (x_norm, width_px, height_px) for cylindrical stretch estimation
    """
    ah, aw = ana_rgb.shape[:2]
    gray = cv2.cvtColor(ana_rgb, cv2.COLOR_RGB2GRAY)

    # Local background subtraction catches text cleanly even in deep gutter shadow
    bg = cv2.GaussianBlur(gray, (31, 31), 0)
    diff = bg.astype(np.int16) - gray.astype(np.int16)
    ink = (diff > 18).astype(np.uint8) * 255

    # Mask strictly inside paper top/bottom + horizontal margins
    page_w_px = aw / (1.0 + 2.0 * pad_x_frac)
    page_h_px = ah / (1.0 + 2.0 * pad_y_frac)

    def xn_to_px(xn: float) -> float:
        return (xn + pad_x_frac) / (1.0 + 2.0 * pad_x_frac) * (aw - 1.0)

    def yn_to_py(yn: float) -> float:
        return (yn + pad_y_frac) / (1.0 + 2.0 * pad_y_frac) * (ah - 1.0)

    def px_to_xn(px: float) -> float:
        return (px / max(aw - 1.0, 1.0)) * (1.0 + 2.0 * pad_x_frac) - pad_x_frac

    def py_to_yn(py: float) -> float:
        return (py / max(ah - 1.0, 1.0)) * (1.0 + 2.0 * pad_y_frac) - pad_y_frac

    # Zero out ink outside [0.02, 0.98] horizontally and outside paper boundaries vertically
    valid_mask = np.zeros((ah, aw), dtype=np.uint8)
    for c in range(aw):
        xn = px_to_xn(float(c))
        if 0.025 <= xn <= 0.975:
            yt_n = float(np.interp(xn, u_grid, y_top_fn))
            yb_n = float(np.interp(xn, u_grid, y_bot_fn))
            py0 = max(0, int(round(yn_to_py(yt_n + 0.025))))
            py1 = min(ah, int(round(yn_to_py(yb_n - 0.025))))
            if py1 > py0:
                valid_mask[py0:py1, c] = 255
    ink = cv2.bitwise_and(ink, valid_mask)

    n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_gh = max(4, int(round(page_h_px * 0.0055)))
    max_gh = max(24, int(round(page_h_px * 0.036)))
    max_gw = max(24, int(round(page_w_px * 0.055)))

    raw_glyphs: list[tuple[float, float, float, float, float]] = []  # (cx, y_base, gw, gh, y_mid)
    for i in range(1, n_lbl):
        gx, gy, gw, gh, area = stats[i]
        if min_gh <= gh <= max_gh and 2 <= gw <= max_gw and area >= 6:
            aspect = gw / float(gh)
            if 0.12 <= aspect <= 3.0:
                cx = float(centroids[i][0])
                y_base = float(gy + gh)
                y_mid = float(gy + 0.5 * gh)
                raw_glyphs.append((cx, y_base, float(gw), float(gh), y_mid))

    if len(raw_glyphs) < 16:
        return [], []

    med_h = float(np.median([g[3] for g in raw_glyphs]))
    # Keep body-height glyphs for consistent line linking and width statistics
    glyphs = [g for g in raw_glyphs if 0.50 * med_h <= g[3] <= 1.85 * med_h]
    glyphs.sort(key=lambda g: g[0])

    glyph_stats = [(px_to_xn(g[0]), g[2], g[3]) for g in glyphs]

    used = [False] * len(glyphs)
    tracks: list[tuple[np.ndarray, np.ndarray]] = []
    max_dx = max(18.0, 3.8 * med_h)
    max_dy = max(4.0, 0.65 * med_h)

    for i in range(len(glyphs)):
        if used[i]:
            continue
        chain = [glyphs[i]]
        used[i] = True
        while True:
            lx, _, _, lh, ly_mid = chain[-1]
            if len(chain) >= 3:
                dx_p = chain[-1][0] - chain[-3][0]
                dy_p = chain[-1][4] - chain[-3][4]
                slope = float(np.clip(dy_p / max(dx_p, 1.0), -0.40, 0.40))
            else:
                slope = 0.0

            best_j = -1
            best_cost = 1e9
            for j in range(i + 1, len(glyphs)):
                if used[j]:
                    continue
                nx, _, _, nh, ny_mid = glyphs[j]
                dx = nx - lx
                if dx < 0.0:
                    continue
                if dx > max_dx:
                    break
                pred_y = ly_mid + slope * dx
                dy = abs(ny_mid - pred_y)
                if dy <= max_dy and abs(nh - lh) <= 0.75 * med_h:
                    cost = dx + 4.5 * dy
                    if cost < best_cost:
                        best_cost = cost
                        best_j = j
            if best_j < 0:
                break
            used[best_j] = True
            chain.append(glyphs[best_j])

        x_norms = np.array([px_to_xn(g[0]) for g in chain], dtype=np.float64)
        # Use typographic baseline (y_base) with local descender filtering for sub-pixel accuracy
        y_bases = np.array([g[1] for g in chain], dtype=np.float64)
        if len(y_bases) >= 7:
            local_med = np.array([float(np.median(y_bases[max(0, k - 2) : min(len(y_bases), k + 3)])) for k in range(len(y_bases))])
            keep = np.abs(y_bases - local_med) <= max(1.5, 0.16 * med_h)
            if int(np.sum(keep)) >= 10:
                x_norms = x_norms[keep]
                y_bases = y_bases[keep]
        y_norms = np.array([py_to_yn(yb) for yb in y_bases], dtype=np.float64)
        span = float(x_norms[-1] - x_norms[0])
        if len(x_norms) >= 12 and span >= 0.35:
            tracks.append((x_norms, y_norms))

    return tracks, glyph_stats


def _estimate_cylindrical_bend(
    glyph_stats: list[tuple[float, float, float]],
    y_top_grid: np.ndarray,
    y_bot_grid: np.ndarray,
    u_grid: np.ndarray,
) -> tuple[float, float]:
    """Choose smallest cylindrical bend (theta_deg, bend_a) minimizing normalized variation of
    median glyph widths across columns after inverse horizontal stretch, with 0.02 * theta^2 penalty.
    """
    if len(glyph_stats) < 35:
        return 0.0, 0.25

    xs = np.array([g[0] for g in glyph_stats], dtype=np.float64)
    ws = np.array([g[1] for g in glyph_stats], dtype=np.float64)
    hs = np.array([g[2] for g in glyph_stats], dtype=np.float64)

    # Restrict to matched lowercase-like text heights (within 20% of median height)
    med_h = float(np.median(hs))
    keep = np.abs(hs - med_h) <= 0.22 * med_h
    xs, ws = xs[keep], ws[keep]
    if len(xs) < 30:
        return 0.0, 0.25

    # Need enough glyphs in both the inner bend zone (x < 0.35) and outer flat zone (x >= 0.50)
    if int(np.sum(xs < 0.35)) < 8 or int(np.sum(xs >= 0.50)) < 12:
        return 0.0, 0.25

    # Also check vertical boundary curvature near spine — if top and bottom boundaries are nearly straight,
    # avoid hallucinating a large cylindrical bend from noisy glyph widths
    top_straight = np.polyval(np.polyfit(u_grid, y_top_grid, 1), u_grid)
    bot_straight = np.polyval(np.polyfit(u_grid, y_bot_grid, 1), u_grid)
    max_edge_bow = max(
        float(np.max(np.abs(y_top_grid - top_straight))),
        float(np.max(np.abs(y_bot_grid - bot_straight))),
    )
    if max_edge_bow < 0.004:
        return 0.0, 0.25

    n_bins = 8
    edges = np.linspace(0.06, 0.90, n_bins + 1)

    best_obj = float("inf")
    best_theta = 0.0
    best_a = 0.25

    u_dense = np.linspace(0.0, 1.0, 401, dtype=np.float64)

    for theta_deg in range(0, 66, 5):
        a_candidates = (0.25,) if theta_deg == 0 else (0.15, 0.25, 0.35, 0.45)
        theta_rad = np.deg2rad(theta_deg)
        for a in a_candidates:
            x_dense = _cylindrical_x_of_u(u_dense, float(theta_deg), a)
            # Compute local horizontal projection derivative dx/du at each glyph's x position
            dx_du_dense = np.gradient(x_dense, u_dense)
            dx_du_at_glyph = np.interp(xs, x_dense, dx_du_dense)
            # Inverse stretch restores true un-foreshortened physical width: w_true = w_obs / (dx/du)
            w_corr = ws / np.maximum(dx_du_at_glyph, 0.25)

            col_meds: list[float] = []
            for bi in range(n_bins):
                m = (xs >= edges[bi]) & (xs < edges[bi + 1])
                if int(np.sum(m)) >= 4:
                    col_meds.append(float(np.median(w_corr[m])))
            if len(col_meds) < 4:
                continue
            arr = np.asarray(col_meds, dtype=np.float64)
            med_val = float(np.median(arr))
            if med_val <= 1e-6:
                continue
            # Robust normalized variance (IQR/MAD-based squared CV)
            mad = float(np.median(np.abs(arr - med_val))) * 1.4826
            norm_var = (mad / med_val) ** 2
            obj = norm_var + 0.02 * (theta_rad ** 2)
            if obj < best_obj - 1e-7:
                best_obj = obj
                best_theta = float(theta_deg)
                best_a = float(a)

    return best_theta, best_a


def compute_deterministic_mesh(
    raw_rgb: np.ndarray,
    page_quad_crop: np.ndarray,
    *,
    side: str,
    out_w: int,
    out_h: int,
    seam_crop: np.ndarray | None = None,
) -> MeshFitResult:
    """Compute a deterministic backward map M(i, j) via boundary splines + text tracks + cylindrical stretch."""
    q = np.asarray(page_quad_crop, dtype=np.float32).reshape(4, 2)
    is_left = side == "left"

    # Canonical orientation: spine on the left (x_norm = 0), outer edge on the right (x_norm = 1).
    # For left page, reflect horizontally into canonical view and reflect back when composing P.
    if is_left:
        # Canonical TL = page TR (spine top), TR = page TL (outer top), BR = page BL (outer bot), BL = page BR (spine bot)
        q_canon = np.array([q[1], q[0], q[3], q[2]], dtype=np.float32)
    else:
        q_canon = q.copy()

    # Build padded rectified analysis view so curved top/bottom boundaries remain fully visible
    pad_x = 0.05
    pad_y = 0.14
    ana_w = 760
    ana_h = max(320, int(round(ana_w * (out_h / float(out_w)) * ((1.0 + 2.0 * pad_y) / (1.0 + 2.0 * pad_x)))))

    def _norm_to_ana(xn: float, yn: float) -> list[float]:
        return [
            (xn + pad_x) / (1.0 + 2.0 * pad_x) * (ana_w - 1.0),
            (yn + pad_y) / (1.0 + 2.0 * pad_y) * (ana_h - 1.0),
        ]

    dst_quad_ana = np.array(
        [_norm_to_ana(0.0, 0.0), _norm_to_ana(1.0, 0.0), _norm_to_ana(1.0, 1.0), _norm_to_ana(0.0, 1.0)],
        dtype=np.float32,
    )
    H_raw_to_ana = cv2.getPerspectiveTransform(q_canon, dst_quad_ana)
    H_ana_to_raw = cv2.getPerspectiveTransform(dst_quad_ana, q_canon)

    ana_rgb = cv2.warpPerspective(
        raw_rgb,
        H_raw_to_ana,
        (ana_w, ana_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    u_grid = np.linspace(0.0, 1.0, 121, dtype=np.float64)

    # Step 1: Trace actual paper top and bottom curved boundaries in canonical coordinates
    top_xs, top_ys, bot_xs, bot_ys = _extract_paper_boundaries(ana_rgb, pad_x, pad_y)
    if len(top_xs) >= 12:
        y_top_grid = _robust_spline_1d(top_xs, top_ys, u_grid, knot_step=0.1)
    else:
        y_top_grid = np.zeros_like(u_grid)
    if len(bot_xs) >= 12:
        y_bot_grid = _robust_spline_1d(bot_xs, bot_ys, u_grid, knot_step=0.1)
    else:
        y_bot_grid = np.ones_like(u_grid)

    # Guarantee valid positive vertical separation everywhere
    min_sep = 0.45
    bad_sep = (y_bot_grid - y_top_grid) < min_sep
    if np.any(bad_sep):
        y_top_grid = np.where(bad_sep, 0.0, y_top_grid)
        y_bot_grid = np.where(bad_sep, 1.0, y_bot_grid)

    # Step 2: Trace text-line baselines inside paper
    raw_tracks, glyph_stats = _extract_text_tracks(ana_rgb, pad_x, pad_y, y_top_grid, y_bot_grid, u_grid)

    # Step 3: Estimate cylindrical horizontal foreshortening (theta, a)
    theta_deg, bend_a = _estimate_cylindrical_bend(glyph_stats, y_top_grid, y_bot_grid, u_grid)

    # Step 4: Fit smooth spline per track, anchored by target v in the outer half and tapered smoothly to boundary shape
    track_anchors: list[tuple[float, np.ndarray]] = []  # (v_target, y_curve_on_u_grid)
    for tx, ty in raw_tracks:
        # Measure target v in the flat outer half of the track (or outer 40% of its span)
        outer_mask = tx >= max(0.50, float(np.percentile(tx, 55)))
        if int(np.sum(outer_mask)) < 4:
            outer_mask = np.ones_like(tx, dtype=bool)
        yt_at = np.interp(tx[outer_mask], u_grid, y_top_grid)
        yb_at = np.interp(tx[outer_mask], u_grid, y_bot_grid)
        v_samples = (ty[outer_mask] - yt_at) / np.maximum(yb_at - yt_at, 1e-4)
        v_target = float(np.median(v_samples))
        if not (0.04 <= v_target <= 0.96):
            continue

        # Boundary-predicted baseline at v_target
        y_base = (1.0 - v_target) * y_top_grid + v_target * y_bot_grid
        # Fit residual (observed - boundary prediction) inside track span and taper smoothly outside span
        y_base_obs = np.interp(tx, u_grid, y_base)
        resid_obs = ty - y_base_obs

        t_min, t_max = float(np.min(tx)), float(np.max(tx))
        resid_fit = _robust_spline_1d(tx, resid_obs, u_grid, knot_step=0.12)
        # Smooth cosine/exp taper of residual outside [t_min, t_max] so margins follow paper edges cleanly
        taper = np.ones_like(u_grid)
        left_out = u_grid < t_min
        if np.any(left_out):
            dist = (t_min - u_grid[left_out]) / max(0.18, t_min + 1e-6)
            taper[left_out] = np.exp(-2.2 * (dist ** 2))
        right_out = u_grid > t_max
        if np.any(right_out):
            dist = (u_grid[right_out] - t_max) / max(0.18, (1.0 - t_max) + 1e-6)
            taper[right_out] = np.exp(-2.2 * (dist ** 2))

        y_curve = y_base + resid_fit * taper
        track_anchors.append((v_target, y_curve))

    track_anchors.sort(key=lambda item: item[0])
    low_confidence = len(track_anchors) < 3

    # Step 5: Build dense canonical backward map (x_canon(u, v), y_canon(u, v)) on coarse grid (97 x 97),
    # then evaluate smoothly at full output resolution (out_h x out_w).
    # First map horizontal output u_c -> projected x_c(u_c) via cylindrical model.
    nu_eval = 97
    nv_eval = 97
    u_eval = np.linspace(0.0, 1.0, nu_eval, dtype=np.float64)
    v_eval = np.linspace(0.0, 1.0, nv_eval, dtype=np.float64)

    x_proj_u = _cylindrical_x_of_u(u_eval, theta_deg, bend_a)  # (nu_eval,)

    # Optional curved spine seam correction in canonical normalized x (smooth quadratic to prevent edge jogs)
    seam_dx_v = np.zeros(nv_eval, dtype=np.float64)
    if seam_crop is not None and len(seam_crop) >= 4:
        seam_ana = cv2.perspectiveTransform(
            seam_crop.astype(np.float32).reshape(-1, 1, 2), H_raw_to_ana
        ).reshape(-1, 2)
        sx_n = (seam_ana[:, 0] / max(ana_w - 1.0, 1.0)) * (1.0 + 2.0 * pad_x) - pad_x
        sy_n = (seam_ana[:, 1] / max(ana_h - 1.0, 1.0)) * (1.0 + 2.0 * pad_y) - pad_y
        # Robustly fit a smooth quadratic across the central 80% of the seam to avoid top/bottom ink pulls
        inner = (sy_n >= 0.08) & (sy_n <= 0.92)
        if int(np.sum(inner)) >= 6:
            coef_s = np.polyfit(sy_n[inner], sx_n[inner], 2)
            seam_dx_v = np.clip(np.polyval(coef_s, v_eval), -0.035, 0.035)
        else:
            ord_s = np.argsort(sy_n)
            seam_dx_v = np.clip(np.interp(v_eval, sy_n[ord_s], sx_n[ord_s]), -0.035, 0.035)

    # Vertical monotone PCHIP interpolation at each x_proj_u column
    y_top_col = np.interp(x_proj_u, u_grid, y_top_grid)
    y_bot_col = np.interp(x_proj_u, u_grid, y_bot_grid)
    track_cols = [(vt, np.interp(x_proj_u, u_grid, yc)) for vt, yc in track_anchors]

    y_coarse = np.empty((nv_eval, nu_eval), dtype=np.float64)
    for ci in range(nu_eval):
        vs_pt = [0.0]
        ys_pt = [float(y_top_col[ci])]
        for vt, y_arr in track_cols:
            yv = float(y_arr[ci])
            # Skip any crossing or colliding anchor
            if vt > vs_pt[-1] + 0.015 and yv > ys_pt[-1] + 0.008 and yv < float(y_bot_col[ci]) - 0.008:
                vs_pt.append(vt)
                ys_pt.append(yv)
        vs_pt.append(1.0)
        ys_pt.append(float(y_bot_col[ci]))

        if len(vs_pt) >= 3:
            pchip = PchipInterpolator(np.asarray(vs_pt), np.asarray(ys_pt))
            y_coarse[:, ci] = pchip(v_eval)
        else:
            y_coarse[:, ci] = (1.0 - v_eval) * ys_pt[0] + v_eval * ys_pt[-1]

    # Blend spine seam horizontal offset smoothly from spine (u=0) to outer edge (u=1),
    # with tiny 0.008 inset on spine side when split from spread so dark binding crease stays off the finished sheet
    spine_inset = 0.008 if seam_crop is not None else 0.0
    x_coarse = spine_inset + (1.0 - spine_inset) * x_proj_u[None, :] + (1.0 - x_proj_u[None, :]) * seam_dx_v[:, None]

    # If left page, reflect output horizontal axis so output column 0 is outer edge and out_w-1 is spine
    if is_left:
        x_coarse = x_coarse[:, ::-1]
        y_coarse = y_coarse[:, ::-1]

    # Upsample canonical (x_coarse, y_coarse) to full output (out_h, out_w) with align_corners=True
    uu = np.linspace(0.0, float(nu_eval - 1), out_w, dtype=np.float32)
    vv = np.linspace(0.0, float(nv_eval - 1), out_h, dtype=np.float32)
    ug, vg = np.meshgrid(uu, vv)
    x_norm_full = cv2.remap(x_coarse.astype(np.float32), ug, vg, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    y_norm_full = cv2.remap(y_coarse.astype(np.float32), ug, vg, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Convert canonical normalized coords -> padded analysis coords -> raw crop pixel centers via H_ana_to_raw
    ax = (x_norm_full + pad_x) / (1.0 + 2.0 * pad_x) * (ana_w - 1.0)
    ay = (y_norm_full + pad_y) / (1.0 + 2.0 * pad_y) * (ana_h - 1.0)

    H = H_ana_to_raw.astype(np.float64)
    ax64 = ax.astype(np.float64)
    ay64 = ay.astype(np.float64)
    denom = H[2, 0] * ax64 + H[2, 1] * ay64 + H[2, 2]
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    map_x = ((H[0, 0] * ax64 + H[0, 1] * ay64 + H[0, 2]) / denom).astype(np.float32)
    map_y = ((H[1, 0] * ax64 + H[1, 1] * ay64 + H[1, 2]) / denom).astype(np.float32)

    return MeshFitResult(
        map_x=map_x,
        map_y=map_y,
        theta_deg=theta_deg,
        bend_fraction=bend_a,
        track_count=len(track_anchors),
        low_confidence=low_confidence,
    )
