"""Spread localization, quadrilateral estimation, gutter seam tracking, and page cropping."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PageCrop:
    side: str  # "left" | "right" | "single"
    crop_xyxy: list[int]  # [x0, y0, x1, y1] half-open in full frame coordinates
    raw_rgb: np.ndarray  # native crop from full frame
    # Page quad in crop coordinates (TL, TR, BR, BL) float32
    page_quad_crop: np.ndarray
    # Seam polyline (N, 2) in crop coords on the spine side (None if single)
    seam_crop: np.ndarray | None
    flags: list[str] = field(default_factory=list)


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_spread_quad(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Locate the convex outer paper quadrilateral on a 1000 px preview.

    Returns (quad_full_tl_tr_br_bl, uncertain).
    """
    h, w = rgb.shape[:2]
    scale = min(1.0, 1000.0 / float(max(w, 1)))
    pw = max(64, int(round(w * scale)))
    ph = max(64, int(round(h * scale)))
    small = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    a = lab[:, :, 1].astype(np.float32) - 128.0
    b = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a, b)

    # Combine luminance Otsu + adaptive threshold + low-to-moderate chroma paper preference
    blur_L = cv2.GaussianBlur(L, (7, 7), 0)
    otsu_val, otsu_mask = cv2.threshold(blur_L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Also accept slightly shadowed paper near the spine (down to 0.72 * otsu_val) if low chroma
    low_thresh = max(45, int(round(otsu_val * 0.72)))
    paper_mask = ((blur_L >= low_thresh) & (chroma < 42.0)).astype(np.uint8) * 255
    paper_mask = cv2.bitwise_or(paper_mask, otsu_mask)

    # Combine with closed Canny edges to reinforce paper borders
    edges = cv2.Canny(blur_L, 40, 120)
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # Clean up paper mask
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    cleaned = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, k_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_open)
    # Fill internal holes (dark charts/illustrations inside page)
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        cnts, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_area = float(pw * ph)
    best_quad: np.ndarray | None = None
    best_area = 0.0

    for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(cnt)
        area = float(cv2.contourArea(hull))
        if area < 0.35 * frame_area:
            continue
        peri = cv2.arcLength(hull, True)
        quad = None
        for eps_mult in (0.015, 0.02, 0.03, 0.04, 0.06, 0.08):
            approx = cv2.approxPolyDP(hull, eps_mult * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = approx.reshape(4, 2).astype(np.float32)
                break
        if quad is None:
            # Fit minimum-area rotated bounding box around the convex hull, then refine corners
            rect = cv2.minAreaRect(hull)
            quad = cv2.boxPoints(rect).astype(np.float32)
        if area > best_area:
            best_area = area
            best_quad = quad
            break

    if best_quad is None:
        full_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        return full_quad, True

    ordered = _order_quad_tl_tr_br_bl(best_quad) / float(scale)
    ordered[:, 0] = np.clip(ordered[:, 0], 0.0, float(w - 1))
    ordered[:, 1] = np.clip(ordered[:, 1], 0.0, float(h - 1))

    # Sanity check: quad aspect and non-degeneracy
    top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
    bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
    left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
    right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
    if min(top_w, bot_w) < 0.25 * w or min(left_h, right_h) < 0.25 * h:
        full_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        return full_quad, True

    return ordered, False


def _trace_gutter_seam(gray_rect: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Trace spine valley seam in an upright rectified spread grayscale image.

    Returns:
      seam_x: float32 array of length H with x-coordinates for each row
      valley_support: fraction of central 80% rows with valley depth >= 12 and opposing flank gradients
      mean_depth: mean valley depth across central 80% rows
    """
    h, w = gray_rect.shape
    gray_f = cv2.GaussianBlur(gray_rect, (5, 5), 0).astype(np.float32)
    sobel_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3) / 8.0

    y_start = int(round(h * 0.10))
    y_end = int(round(h * 0.90))
    x_min = max(1, int(round(w * 0.35)))
    x_max = min(w - 2, int(round(w * 0.65)))
    xs = np.arange(x_min, x_max + 1, dtype=np.int32)
    n_cols = len(xs)

    half_center = max(1, int(round(w * 0.006)))  # full width 0.012 W
    shoulder_off = max(half_center + 3, int(round(w * 0.04)))
    flank_off = max(2, int(round(w * 0.015)))

    # Prefix sums along x for fast mean computation
    csum_g = np.pad(np.cumsum(gray_f, axis=1), ((0, 0), (1, 0)), mode="constant")
    csum_abs_sx = np.pad(np.cumsum(np.abs(sobel_x), axis=1), ((0, 0), (1, 0)), mode="constant")
    csum_sx = np.pad(np.cumsum(sobel_x, axis=1), ((0, 0), (1, 0)), mode="constant")

    def _band_mean(csum: np.ndarray, a: np.ndarray, b: np.ndarray, rows: slice) -> np.ndarray:
        ac = np.clip(a, 0, w - 1)
        bc = np.clip(b, ac + 1, w)
        return (csum[rows, bc] - csum[rows, ac]) / np.maximum(1, (bc - ac))[None, :]

    rslice = slice(y_start, y_end)
    center_lum = _band_mean(csum_g, xs - half_center, xs + half_center + 1, rslice)
    left_sh = _band_mean(csum_g, xs - shoulder_off - half_center, xs - shoulder_off + half_center + 1, rslice)
    right_sh = _band_mean(csum_g, xs + shoulder_off - half_center, xs + shoulder_off + half_center + 1, rslice)
    shoulder_lum = 0.5 * (left_sh + right_sh)
    valley_depth = shoulder_lum - center_lum

    left_abs_sx = _band_mean(csum_abs_sx, xs - flank_off - half_center, xs - 1, rslice)
    right_abs_sx = _band_mean(csum_abs_sx, xs + 2, xs + flank_off + half_center + 1, rslice)
    flank_grad = 0.5 * (left_abs_sx + right_abs_sx)

    # Signed gradients on left and right flanks (valley has negative dx on left, positive dx on right)
    left_signed = _band_mean(csum_sx, xs - flank_off - half_center, xs - 1, rslice)
    right_signed = _band_mean(csum_sx, xs + 2, xs + flank_off + half_center + 1, rslice)

    scores = valley_depth + 0.25 * flank_grad

    # Dynamic programming seam tracking: max step 2 px, penalty 2.0 per lateral pixel
    n_rows = y_end - y_start
    dp = np.full((n_rows, n_cols), -1e12, dtype=np.float32)
    back = np.zeros((n_rows, n_cols), dtype=np.int16)
    dp[0] = scores[0]

    for r in range(1, n_rows):
        prev = dp[r - 1]
        for step in (-2, -1, 0, 1, 2):
            pen = 2.0 * abs(step)
            if step < 0:
                src = prev[: n_cols + step] - pen
                dst_idx = slice(-step, n_cols)
            elif step > 0:
                src = prev[step:] - pen
                dst_idx = slice(0, n_cols - step)
            else:
                src = prev
                dst_idx = slice(0, n_cols)
            better = src > dp[r, dst_idx]
            dp[r, dst_idx] = np.where(better, src, dp[r, dst_idx])
            back[r, dst_idx] = np.where(better, step, back[r, dst_idx])
        dp[r] += scores[r]

    col_idx = np.zeros(n_rows, dtype=np.int32)
    col_idx[-1] = int(np.argmax(dp[-1]))
    for r in range(n_rows - 1, 0, -1):
        col_idx[r - 1] = col_idx[r] + int(back[r, col_idx[r]])

    # Measure evidence along traced seam
    traced_depth = valley_depth[np.arange(n_rows), col_idx]
    traced_left_s = left_signed[np.arange(n_rows), col_idx]
    traced_right_s = right_signed[np.arange(n_rows), col_idx]
    opposing = (traced_left_s < -0.35) & (traced_right_s > 0.35)
    valid_valley = (traced_depth >= 12.0) & opposing
    valley_support = float(np.mean(valid_valley))
    mean_depth = float(np.mean(traced_depth))

    # Smooth traced x with 31-row median filter
    raw_seam_x = (x_min + col_idx).astype(np.float32)
    win = min(31, n_rows if n_rows % 2 == 1 else max(1, n_rows - 1))
    if win >= 3:
        pad = win // 2
        padded = np.pad(raw_seam_x, (pad, pad), mode="edge")
        smoothed = np.array([np.median(padded[i : i + win]) for i in range(n_rows)], dtype=np.float32)
    else:
        smoothed = raw_seam_x

    # Extrapolate linearly to top 10% and bottom 10% using median slope of outer 15% of traced seam
    full_seam_x = np.empty(h, dtype=np.float32)
    full_seam_x[y_start:y_end] = smoothed
    fit_k = max(5, min(40, n_rows // 6))
    y_top_fit = np.arange(y_start, y_start + fit_k, dtype=np.float32)
    coef_top = np.polyfit(y_top_fit, smoothed[:fit_k], 1) if fit_k >= 2 else [0.0, float(smoothed[0])]
    full_seam_x[:y_start] = np.clip(
        coef_top[0] * np.arange(0, y_start, dtype=np.float32) + coef_top[1],
        0.2 * w,
        0.8 * w,
    )
    y_bot_fit = np.arange(y_end - fit_k, y_end, dtype=np.float32)
    coef_bot = np.polyfit(y_bot_fit, smoothed[-fit_k:], 1) if fit_k >= 2 else [0.0, float(smoothed[-1])]
    full_seam_x[y_end:] = np.clip(
        coef_bot[0] * np.arange(y_end, h, dtype=np.float32) + coef_bot[1],
        0.2 * w,
        0.8 * w,
    )
    return full_seam_x, valley_support, mean_depth


def split_spread(
    rgb: np.ndarray,
    *,
    mode: str = "auto",
    reading_order: str = "ltr",
) -> list[PageCrop]:
    """Locate book spread, optionally split along spine seam, and return ordered PageCrop objects."""
    if mode not in ("auto", "spread", "single"):
        raise ValueError(f"Invalid split mode: {mode}")
    if reading_order not in ("ltr", "rtl"):
        raise ValueError(f"Invalid reading order: {reading_order}")

    h, w = rgb.shape[:2]
    spread_quad, boundary_uncertain = detect_spread_quad(rgb)

    top_w = float(np.linalg.norm(spread_quad[1] - spread_quad[0]))
    bot_w = float(np.linalg.norm(spread_quad[2] - spread_quad[3]))
    left_h = float(np.linalg.norm(spread_quad[3] - spread_quad[0]))
    right_h = float(np.linalg.norm(spread_quad[2] - spread_quad[1]))
    est_w = max(64.0, 0.5 * (top_w + bot_w))
    est_h = max(64.0, 0.5 * (left_h + right_h))
    aspect = est_w / est_h

    # Rectified analysis view at width ~1000
    ana_w = min(1000, max(320, int(round(est_w))))
    ana_h = max(200, int(round(ana_w / max(aspect, 0.3))))
    dst_rect = np.array([[0, 0], [ana_w - 1, 0], [ana_w - 1, ana_h - 1], [0, ana_h - 1]], dtype=np.float32)
    H_to_ana = cv2.getPerspectiveTransform(spread_quad, dst_rect)
    H_to_frame = cv2.getPerspectiveTransform(dst_rect, spread_quad)

    base_flags: list[str] = []
    if boundary_uncertain:
        base_flags.append("boundary-uncertain")

    def _make_single(extra_flags: list[str] | None = None) -> list[PageCrop]:
        pad_x = int(round(w * 0.02))
        pad_y = int(round(h * 0.02))
        x0 = max(0, int(np.floor(np.min(spread_quad[:, 0]))) - pad_x)
        y0 = max(0, int(np.floor(np.min(spread_quad[:, 1]))) - pad_y)
        x1 = min(w, int(np.ceil(np.max(spread_quad[:, 0]))) + pad_x)
        y1 = min(h, int(np.ceil(np.max(spread_quad[:, 1]))) + pad_y)
        raw = rgb[y0:y1, x0:x1].copy()
        q_crop = spread_quad.copy()
        q_crop[:, 0] -= x0
        q_crop[:, 1] -= y0
        flags = list(base_flags) + (extra_flags or [])
        return [
            PageCrop(
                side="single",
                crop_xyxy=[x0, y0, x1, y1],
                raw_rgb=raw,
                page_quad_crop=q_crop,
                seam_crop=None,
                flags=flags,
            )
        ]

    if mode == "single":
        return _make_single()

    ana_rgb = cv2.warpPerspective(rgb, H_to_ana, (ana_w, ana_h), flags=cv2.INTER_LINEAR)
    ana_gray = cv2.cvtColor(ana_rgb, cv2.COLOR_RGB2GRAY)
    seam_x_ana, valley_support, _ = _trace_gutter_seam(ana_gray)

    med_seam_x = float(np.median(seam_x_ana))
    left_aspect = med_seam_x / float(ana_h)
    right_aspect = (ana_w - med_seam_x) / float(ana_h)
    sides_ok = (0.45 <= left_aspect <= 1.05) and (0.45 <= right_aspect <= 1.05)
    evidence_ok = (valley_support >= 0.65) and sides_ok

    if mode == "auto":
        if aspect >= 1.18 and evidence_ok:
            do_split = True
            split_flags: list[str] = []
        else:
            extra = ["ambiguous-wide-spread"] if aspect >= 1.18 else []
            return _make_single(extra)
    else:  # forced "spread"
        do_split = True
        split_flags = []
        if not evidence_ok:
            seam_x_ana = np.full(ana_h, ana_w * 0.5, dtype=np.float32)
            split_flags.append("forced-center-split")

    assert do_split

    # Map seam polyline from analysis view back to full frame coordinates
    ys_ana = np.linspace(0, ana_h - 1, 65, dtype=np.float32)
    xs_ana = np.interp(ys_ana, np.arange(ana_h, dtype=np.float32), seam_x_ana).astype(np.float32)
    seam_pts_ana = np.stack([xs_ana, ys_ana], axis=1).reshape(-1, 1, 2)
    seam_pts_frame = cv2.perspectiveTransform(seam_pts_ana, H_to_frame).reshape(-1, 2)

    seam_top = seam_pts_frame[0]
    seam_bot = seam_pts_frame[-1]

    # Left page quad: TL, seam_top, seam_bot, BL
    left_quad = np.array([spread_quad[0], seam_top, seam_bot, spread_quad[3]], dtype=np.float32)
    # Right page quad: seam_top, TR, BR, seam_bot
    right_quad = np.array([seam_top, spread_quad[1], spread_quad[2], seam_bot], dtype=np.float32)

    overlap_px = max(8, int(round(est_w * 0.015)))
    outer_pad_x = max(12, int(round(est_w * 0.025)))
    outer_pad_y = max(12, int(round(est_h * 0.03)))

    def _build_side(side: str, quad: np.ndarray) -> PageCrop:
        xs_all = np.concatenate([quad[:, 0], seam_pts_frame[:, 0]])
        ys_all = np.concatenate([quad[:, 1], seam_pts_frame[:, 1]])
        if side == "left":
            x0 = max(0, int(np.floor(np.min(quad[:, 0]))) - outer_pad_x)
            x1 = min(w, int(np.ceil(np.max(xs_all))) + overlap_px)
        else:
            x0 = max(0, int(np.floor(np.min(xs_all))) - overlap_px)
            x1 = min(w, int(np.ceil(np.max(quad[:, 0]))) + outer_pad_x)
        y0 = max(0, int(np.floor(np.min(ys_all))) - outer_pad_y)
        y1 = min(h, int(np.ceil(np.max(ys_all))) + outer_pad_y)

        raw = rgb[y0:y1, x0:x1].copy()
        q_crop = quad.copy()
        q_crop[:, 0] -= x0
        q_crop[:, 1] -= y0
        s_crop = seam_pts_frame.copy()
        s_crop[:, 0] -= x0
        s_crop[:, 1] -= y0
        return PageCrop(
            side=side,
            crop_xyxy=[x0, y0, x1, y1],
            raw_rgb=raw,
            page_quad_crop=q_crop,
            seam_crop=s_crop,
            flags=list(base_flags) + list(split_flags),
        )

    left_crop = _build_side("left", left_quad)
    right_crop = _build_side("right", right_quad)

    if reading_order == "rtl":
        return [right_crop, left_crop]
    return [left_crop, right_crop]
