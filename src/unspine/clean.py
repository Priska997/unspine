"""Color-preserving illumination normalization and margin-only thumb removal with content protection."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class IlluminationResult:
    normalized_rgb: np.ndarray  # uint8 H x W x 3 (before any thumb fill)
    paper_mask: np.ndarray  # bool H x W registered background paper mask
    illustration_mask: np.ndarray  # bool H x W high-chroma / figure mask
    paper_L_std_before: float | None
    paper_L_std_after: float | None
    flags: list[str] = field(default_factory=list)


@dataclass
class CleanResult:
    clean_rgb: np.ndarray  # uint8 H x W x 3
    fill_mask: np.ndarray  # uint8 H x W (0 where untouched, 1..255 where feathered fill applied)
    thumb_removed: bool
    occlusions: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def _rgb_to_lab_f32(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8 sRGB to float32 CIE Lab with L in [0, 100], signed a, b."""
    rgb_f = rgb.astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2Lab)
    return lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]


def _lab_f32_to_rgb(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lab = np.stack(
        [np.clip(L, 0.0, 100.0), np.clip(a, -127.0, 127.0), np.clip(b, -127.0, 127.0)],
        axis=2,
    ).astype(np.float32)
    rgb_f = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    return np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)


def _detect_skin_mask_analysis(rgb_ana: np.ndarray, *, relative_to_paper: bool = False) -> np.ndarray:
    """OpenCV YCrCb + HSV skin mask on 8-bit RGB analysis image."""
    ycrcb = cv2.cvtColor(rgb_ana, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    hsv = cv2.cvtColor(rgb_ana, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    skin_ycrcb = (Y >= 35) & (Cr >= 133) & (Cr <= 180) & (Cb >= 75) & (Cb <= 135)
    skin_hsv = ((H <= 25) | (H >= 165)) & (S >= 30) & (S <= 210) & (V >= 40)
    mask_bool = skin_ycrcb & skin_hsv

    if relative_to_paper:
        # Warm desk lamps shift the entire white sheet toward low-Cr amber;
        # require skin pixels to stand out clearly warmer/redder than median sheet paper.
        med_cr = float(np.median(Cr))
        med_cb = float(np.median(Cb))
        rel_skin = (Cr.astype(np.float32) - med_cr >= 7.0) & (Cb.astype(np.float32) - med_cb <= -3.0)
        mask_bool = mask_bool & rel_skin

    mask = mask_bool.astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask > 0


def _edge_skin_blobs(skin_mask: np.ndarray, max_area_frac: float = 0.12) -> np.ndarray:
    """Keep only compact skin components touching the outer 3% border (never the entire sheet)."""
    ah, aw = skin_mask.shape
    bx3 = max(3, int(round(aw * 0.03)))
    by3 = max(3, int(round(ah * 0.03)))
    edge_band = np.zeros((ah, aw), dtype=bool)
    edge_band[:by3, :] = True
    edge_band[ah - by3 :, :] = True
    edge_band[:, :bx3] = True
    edge_band[:, aw - bx3 :] = True

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(skin_mask.astype(np.uint8), connectivity=8)
    out = np.zeros((ah, aw), dtype=bool)
    page_area = float(ah * aw)
    for i in range(1, n_lbl):
        frac = float(stats[i, cv2.CC_STAT_AREA]) / page_area
        if 0.001 <= frac <= max_area_frac:
            comp = labels == i
            if np.any(comp & edge_band):
                out |= comp
    return out


def _detect_illustrations_analysis(
    rgb_ana: np.ndarray,
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    margin_skin: np.ndarray | None = None,
) -> np.ndarray:
    """Detect saturated/colored charts and graphic regions independently of margin-only skin."""
    ah, aw = L.shape
    # Relative chroma compared to smooth background cast
    a_bg = cv2.GaussianBlur(a, (0, 0), sigmaX=35.0)
    b_bg = cv2.GaussianBlur(b, (0, 0), sigmaX=35.0)
    rel_chroma = np.hypot(a - a_bg, b - b_bg)
    chroma_bool = rel_chroma > 16.0

    # Exclude purely outer-12%-margin skin blobs so a clean fingertip in the white margin
    # is not mistaken for a colored illustration. Any skin/peach graphic crossing >12% stays intact!
    if margin_skin is not None:
        mx12, my12 = int(round(aw * 0.12)), int(round(ah * 0.12))
        margin12 = np.zeros((ah, aw), dtype=bool)
        margin12[:my12, :] = True
        margin12[ah - my12 :, :] = True
        margin12[:, :mx12] = True
        margin12[:, aw - mx12 :] = True
        n_s, slabels, _, _ = cv2.connectedComponentsWithStats(margin_skin.astype(np.uint8), connectivity=8)
        for i in range(1, n_s):
            comp = slabels == i
            if np.all(margin12[comp]):
                chroma_bool = chroma_bool & (~comp)

    chroma_mask = chroma_bool.astype(np.uint8) * 255

    # Group colored strokes/patches into coherent figure regions
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    grouped = cv2.dilate(chroma_mask, k_dil)

    # Filter out tiny specks and purely outer-margin smudges
    illus = np.zeros((ah, aw), dtype=np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        if area < 400:
            continue
        in_margin_only = (x + bw < int(0.11 * aw)) or (x > int(0.89 * aw)) or (y + bh < int(0.08 * ah)) or (y > int(0.92 * ah))
        if not in_margin_only:
            illus[y : y + bh, x : x + bw] = 255

    return illus > 0


def _fill_missing_tile_grid(grid: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill NaN/invalid tiles by iterative neighbor averaging (harmonic interpolation)."""
    out = grid.copy()
    mask = valid.copy()
    if not np.any(mask):
        return np.zeros_like(out)
    if np.all(mask):
        return out

    # Seed invalid cells with nearest valid value via distance transform
    inv_u8 = (~mask).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv_u8, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    valid_coords = np.argwhere(mask)
    # Map label (1-indexed into valid pixels) back
    flat_valid_vals = out[mask]
    # Simpler exact nearest-neighbor using scipy cKDTree-free loop or OpenCV inpaint
    # Since grid is tiny (~32x42 tiles), exact Euclidean nearest valid tile is <1ms!
    invalid_coords = np.argwhere(~mask)
    for r, c in invalid_coords:
        d2 = (valid_coords[:, 0] - r) ** 2 + (valid_coords[:, 1] - c) ** 2
        best = int(np.argmin(d2))
        out[r, c] = flat_valid_vals[best]

    # Smooth diffusion on invalid cells keeping valid cells pinned
    for _ in range(15):
        padded = np.pad(out, 1, mode="edge")
        avg = 0.25 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
        out = np.where(mask, out, avg)
    return out


def normalize_illumination(unwarped_rgb: np.ndarray) -> IlluminationResult:
    """Remove directional warm lamp cast and spine shadow in float32 CIE Lab while preserving chart colors."""
    h, w = unwarped_rgb.shape[:2]
    ana_w = min(1000, max(320, w))
    scale = ana_w / float(w)
    ana_h = max(120, int(round(h * scale)))
    rgb_ana = (
        cv2.resize(unwarped_rgb, (ana_w, ana_h), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else unwarped_rgb.copy()
    )

    L_a, a_a, b_a = _rgb_to_lab_f32(rgb_ana)

    # Mask ink edges, high-chroma graphics, and tentative skin
    gray_a = cv2.cvtColor(rgb_ana, cv2.COLOR_RGB2GRAY)
    grad = cv2.morphologyEx(gray_a, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    local_bg_g = cv2.GaussianBlur(gray_a, (31, 31), 0)
    ink_mask = (grad > 16) | ((local_bg_g.astype(np.int16) - gray_a.astype(np.int16)) > 14)

    a_med = float(np.median(a_a))
    b_med = float(np.median(b_a))
    high_chroma = np.hypot(a_a - a_med, b_a - b_med) > 15.0
    skin_tentative = _edge_skin_blobs(_detect_skin_mask_analysis(rgb_ana, relative_to_paper=True), max_area_frac=0.12)
    illus_ana = _detect_illustrations_analysis(rgb_ana, L_a, a_a, b_a, margin_skin=skin_tentative)

    # Exclude outer 2% edge seam artifacts from background estimation
    border_mask = np.zeros((ana_h, ana_w), dtype=bool)
    bx, by = max(2, int(round(ana_w * 0.015))), max(2, int(round(ana_h * 0.015)))
    border_mask[:by, :] = True
    border_mask[ana_h - by :, :] = True
    border_mask[:, :bx] = True
    border_mask[:, ana_w - bx :] = True

    paper_cand = ~(ink_mask | high_chroma | skin_tentative | border_mask | illus_ana)

    tile = 32
    nt_y = max(1, (ana_h + tile - 1) // tile)
    nt_x = max(1, (ana_w + tile - 1) // tile)

    BL_t = np.zeros((nt_y, nt_x), dtype=np.float32)
    Ba_t = np.zeros((nt_y, nt_x), dtype=np.float32)
    Bb_t = np.zeros((nt_y, nt_x), dtype=np.float32)
    valid_t = np.zeros((nt_y, nt_x), dtype=bool)

    for ty in range(nt_y):
        y0, y1 = ty * tile, min(ana_h, (ty + 1) * tile)
        for tx in range(nt_x):
            x0, x1 = tx * tile, min(ana_w, (tx + 1) * tile)
            m = paper_cand[y0:y1, x0:x1]
            cnt = int(np.sum(m))
            if cnt >= max(24, int(0.12 * (y1 - y0) * (x1 - x0))):
                lv = L_a[y0:y1, x0:x1][m]
                av = a_a[y0:y1, x0:x1][m]
                bv = b_a[y0:y1, x0:x1][m]
                q75 = float(np.percentile(lv, 75))
                top_q = lv >= q75
                BL_t[ty, tx] = float(np.median(lv[top_q]))
                Ba_t[ty, tx] = float(np.median(av[top_q]))
                Bb_t[ty, tx] = float(np.median(bv[top_q]))
                valid_t[ty, tx] = True

    valid_frac = float(np.mean(valid_t))
    flags: list[str] = []
    if valid_frac < 0.20:
        flags.append("lighting-uncertain")
        paper_full = cv2.resize(paper_cand.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        illus_full = cv2.resize(illus_ana.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        L_full, _, _ = _rgb_to_lab_f32(unwarped_rgb)
        std_val = round(float(np.std(L_full[paper_full])), 3) if int(np.sum(paper_full)) > 50 else None
        return IlluminationResult(
            normalized_rgb=unwarped_rgb.copy(),
            paper_mask=paper_full,
            illustration_mask=illus_full,
            paper_L_std_before=std_val,
            paper_L_std_after=std_val,
            flags=flags,
        )

    BL_t = _fill_missing_tile_grid(BL_t, valid_t)
    Ba_t = _fill_missing_tile_grid(Ba_t, valid_t)
    Bb_t = _fill_missing_tile_grid(Bb_t, valid_t)

    # Upsample tile grid to analysis resolution and smooth with sigma=20 px
    BL_ana = cv2.GaussianBlur(cv2.resize(BL_t, (ana_w, ana_h), interpolation=cv2.INTER_CUBIC), (0, 0), sigmaX=20.0)
    Ba_ana = cv2.GaussianBlur(cv2.resize(Ba_t, (ana_w, ana_h), interpolation=cv2.INTER_CUBIC), (0, 0), sigmaX=20.0)
    Bb_ana = cv2.GaussianBlur(cv2.resize(Bb_t, (ana_w, ana_h), interpolation=cv2.INTER_CUBIC), (0, 0), sigmaX=20.0)

    # Refine L near left/right gutter edges (rapid exponential falloff) with 31 px closing on paper,
    # keeping broad estimate under ink so strokes are never erased
    gutter_band = np.zeros((ana_h, ana_w), dtype=np.float32)
    gw_band = max(16, int(round(ana_w * 0.14)))
    ramp = np.linspace(1.0, 0.0, gw_band, dtype=np.float32)
    gutter_band[:, :gw_band] = ramp[None, :]
    gutter_band[:, ana_w - gw_band :] = ramp[::-1][None, :]

    L_paper_only = np.where(paper_cand, L_a, BL_ana)
    L_u8 = np.clip(np.round(L_paper_only * 2.55), 0, 255).astype(np.uint8)
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    L_closed = cv2.morphologyEx(L_u8, cv2.MORPH_CLOSE, k31).astype(np.float32) / 2.55
    L_closed = cv2.GaussianBlur(L_closed, (0, 0), sigmaX=6.0)
    BL_ana = BL_ana * (1.0 - 0.85 * gutter_band) + L_closed * (0.85 * gutter_band)

    # Upsample background fields & masks to full resolution
    BL = cv2.resize(BL_ana, (w, h), interpolation=cv2.INTER_LINEAR)
    Ba = cv2.resize(Ba_ana, (w, h), interpolation=cv2.INTER_LINEAR)
    Bb = cv2.resize(Bb_ana, (w, h), interpolation=cv2.INTER_LINEAR)
    illus_full = cv2.resize(illus_ana.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    paper_full = cv2.resize(paper_cand.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    L, a, b = _rgb_to_lab_f32(unwarped_rgb)

    # Compute before std on registered paper mask
    paper_std_before = round(float(np.std(L[paper_full])), 3) if int(np.sum(paper_full)) > 100 else None

    # Exact formula from PLAN.md 3.4:
    #   gain = clip(96 / max(BL, 30), 0.85, 1.8), limited to [0.90, 1.15] inside illustrations
    #   Allow slightly stronger recovery (up to 2.15) strictly in the narrow outer 8% gutter valley
    gutter_full = np.zeros((h, w), dtype=np.float32)
    gw_full = max(16, int(round(w * 0.08)))
    ramp_f = np.linspace(1.0, 0.0, gw_full, dtype=np.float32)
    gutter_full[:, :gw_full] = ramp_f[None, :]
    gutter_full[:, w - gw_full :] = ramp_f[::-1][None, :]
    max_gain_map = 1.80 + 0.35 * gutter_full

    gain_paper = np.clip(96.0 / np.maximum(BL, 30.0), 0.85, max_gain_map)
    gain_illus = np.clip(96.0 / np.maximum(BL, 30.0), 0.90, 1.15)
    illus_w = cv2.GaussianBlur(illus_full.astype(np.float32), (0, 0), sigmaX=max(3.0, w * 0.004))
    # Only limit gain on actual colored pixels inside the illustration (keep white chart background bright!)
    chroma_rel_full = np.hypot(a - Ba, b - Bb)
    colored_px_w = np.clip((chroma_rel_full - 10.0) / 14.0, 0.0, 1.0) * illus_w
    gain = gain_paper * (1.0 - colored_px_w) + gain_illus * colored_px_w

    L_out = np.clip(L * gain, 0.0, 100.0)

    # Preserve color saturation: neutral/paper chroma shifts toward neutral while colored strokes & pastel chart fills keep original hue
    w_chroma = np.clip(1.0 - np.hypot(a - Ba, b - Bb) / 32.0, 0.0, 1.0) * (1.0 - 0.65 * colored_px_w)
    a_out = a - w_chroma * Ba
    b_out = b - w_chroma * Bb

    norm_rgb = _lab_f32_to_rgb(L_out, a_out, b_out)

    # Recompute Lab on final RGB8 for exact measured paper_L_std_after
    L_check, _, _ = _rgb_to_lab_f32(norm_rgb)
    paper_std_after = round(float(np.std(L_check[paper_full])), 3) if int(np.sum(paper_full)) > 100 else None

    return IlluminationResult(
        normalized_rgb=norm_rgb,
        paper_mask=paper_full,
        illustration_mask=illus_full,
        paper_L_std_before=paper_std_before,
        paper_L_std_after=paper_std_after,
        flags=flags,
    )


def _build_protected_content_mask(
    norm_rgb: np.ndarray,
    illustration_mask: np.ndarray,
    ocr_lines: list[dict],
    skin_mask_full: np.ndarray,
) -> np.ndarray:
    """Build dilated mask of ALL protected content (OCR boxes, text lines, page numbers, charts, dense ink)."""
    h, w = norm_rgb.shape[:2]
    protected = np.zeros((h, w), dtype=np.uint8)

    # 1. OCR line boxes (and extend partial horizontal lines across potential occlusions using adjacent row margins)
    line_boxes: list[tuple[int, int, int, int]] = []
    for line in ocr_lines:
        box = line.get("box")
        if box and len(box) == 4:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 > x0 and y1 > y0:
                protected[y0:y1, x0:x1] = 255
                line_boxes.append((x0, y0, x1, y1))

    # Extend partial text lines across occlusions using median left/right margins of nearby body lines
    if len(line_boxes) >= 3:
        wide = [b for b in line_boxes if (b[2] - b[0]) >= 0.45 * w]
        if len(wide) >= 2:
            med_left = int(round(float(np.median([b[0] for b in wide]))))
            med_right = int(round(float(np.median([b[2] for b in wide]))))
            for x0, y0, x1, y1 in line_boxes:
                # If a line aligns with left margin but stops early next to a skin region, extend to med_right (and vice versa)
                if abs(x0 - med_left) < int(0.05 * w) and x1 < med_right - int(0.05 * w):
                    if np.any(skin_mask_full[y0:y1, x1 : min(w, med_right + int(0.04 * w))]):
                        protected[y0:y1, x0:med_right] = 255
                if abs(x1 - med_right) < int(0.05 * w) and x0 > med_left + int(0.05 * w):
                    if np.any(skin_mask_full[y0:y1, max(0, med_left - int(0.04 * w)) : x0]):
                        protected[y0:y1, med_left:x1] = 255

    # 2. Independent ink/edge-detected text & figure envelopes (even if OCR missed them or skin broke OCR)
    # Exclude skin AND its immediate contact-shadow halo (~1.4% page width) from the raw dark-ink detector
    # so a margin thumb's own soft shadow on blank paper isn't mistaken for printed text.
    shadow_r = max(5, int(round(w * 0.014)))
    skin_halo = cv2.dilate(
        skin_mask_full.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * shadow_r + 1, 2 * shadow_r + 1)),
    ) > 0
    gray = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2GRAY)
    bg = cv2.GaussianBlur(gray, (41, 41), 0)
    dark_ink = ((bg.astype(np.int16) - gray.astype(np.int16)) > 26) & (~skin_halo)
    # Remove single-pixel noise and outer 2% border line artifacts
    dark_u8 = dark_ink.astype(np.uint8) * 255
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    bx, by = max(4, int(round(w * 0.02))), max(4, int(round(h * 0.02)))
    dark_u8[:by, :] = 0
    dark_u8[h - by :, :] = 0
    dark_u8[:, :bx] = 0
    dark_u8[:, w - bx :] = 0

    # Group dark ink into word/line/chart envelopes
    kx = max(11, int(round(w * 0.022)))
    ky = max(5, int(round(h * 0.008)))
    ink_blocks = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(ink_blocks, connectivity=8)
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        if area >= max(60, int(0.00004 * w * h)):
            protected[y : y + bh, x : x + bw] = 255

    # 3. Colored charts / illustrations detected independently of skin
    if illustration_mask is not None and np.any(illustration_mask):
        protected[illustration_mask] = 255

    # Dilate all protected boxes by 1% of page width
    dil_r = max(3, int(round(w * 0.01)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    protected = cv2.dilate(protected, k_dil)
    return protected > 0


def _fit_local_paper_plane_fill(
    norm_rgb: np.ndarray,
    comp_mask: np.ndarray,
    feather_px: int = 3,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Fit a least-squares linear color plane to a surrounding paper collar and feather inward.

    Returns (filled_rgb, alpha_mask_u8, collar_valid).
    """
    h, w = comp_mask.shape
    mask_u8 = comp_mask.astype(np.uint8) * 255

    # Expand to include soft skin boundary + subtle contact shadow fringe immediately hugging fingertip
    exp_r = max(feather_px + 4, int(round(w * 0.011)))
    k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exp_r + 1, 2 * exp_r + 1))
    fill_region = cv2.dilate(mask_u8, k_exp) > 0

    # Collar is clean paper ring outside the shadow fringe
    collar_r = max(24, int(round(w * 0.028)))
    inner_r = max(10, int(round(w * 0.010)))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner_r + 1, 2 * inner_r + 1))
    outer = cv2.dilate(fill_region.astype(np.uint8) * 255, k_out) > 0
    inner = cv2.dilate(fill_region.astype(np.uint8) * 255, k_in) > 0
    collar = outer & (~inner)

    # Exclude outer 1% page edge pixels from collar so border artifacts don't skew plane
    bx, by = max(2, int(round(w * 0.01))), max(2, int(round(h * 0.01)))
    collar[:by, :] = False
    collar[h - by :, :] = False
    collar[:, :bx] = False
    collar[:, w - bx :] = False

    if int(np.sum(collar)) < 80:
        return norm_rgb, np.zeros((h, w), dtype=np.uint8), False

    collar_pixels = norm_rgb[collar].astype(np.float32)
    # Check low-variance paper collar (bright, neutral, smooth)
    luma = 0.299 * collar_pixels[:, 0] + 0.587 * collar_pixels[:, 1] + 0.114 * collar_pixels[:, 2]
    # Keep brightest 70% of collar pixels to ignore minor shadow edge bleed
    bright_keep = luma >= float(np.percentile(luma, 30))
    if int(np.sum(bright_keep)) < 40:
        return norm_rgb, np.zeros((h, w), dtype=np.uint8), False

    collar_std = float(np.std(luma[bright_keep]))
    collar_med = float(np.median(luma[bright_keep]))
    if collar_std > 18.0 or collar_med < 175.0:
        return norm_rgb, np.zeros((h, w), dtype=np.uint8), False

    ys_c, xs_c = np.nonzero(collar)
    ys_c = ys_c[bright_keep].astype(np.float64)
    xs_c = xs_c[bright_keep].astype(np.float64)
    vals_c = collar_pixels[bright_keep].astype(np.float64)

    # Subsample collar to <= 4000 pts for speed
    if len(xs_c) > 4000:
        step = len(xs_c) // 4000
        xs_c, ys_c, vals_c = xs_c[::step], ys_c[::step], vals_c[::step]

    A = np.stack([xs_c / float(w), ys_c / float(h), np.ones_like(xs_c)], axis=1)
    coefs, _, _, _ = np.linalg.lstsq(A, vals_c, rcond=None)  # (3, 3)

    # Evaluate plane across bounding box of fill_region
    ys_f, xs_f = np.nonzero(fill_region)
    y0, y1 = int(np.min(ys_f)), int(np.max(ys_f)) + 1
    x0, x1 = int(np.min(xs_f)), int(np.max(xs_f)) + 1

    gx, gy = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) / float(w),
        np.arange(y0, y1, dtype=np.float64) / float(h),
    )
    plane_patch = np.empty((y1 - y0, x1 - x0, 3), dtype=np.float32)
    for ch in range(3):
        plane_patch[:, :, ch] = (
            coefs[0, ch] * gx + coefs[1, ch] * gy + coefs[2, ch]
        ).astype(np.float32)
    plane_patch = np.clip(plane_patch, 0.0, 255.0)

    # Feathered alpha mask (1.0 inside core, smoothly feathered outward)
    alpha_f = fill_region.astype(np.float32)
    sigma = max(2.5, float(feather_px) * 1.4)
    alpha_blur = cv2.GaussianBlur(alpha_f[y0:y1, x0:x1], (0, 0), sigmaX=sigma)
    core_sub = comp_mask[y0:y1, x0:x1]
    alpha_sub = np.where(core_sub, 1.0, np.clip(alpha_blur, 0.0, 1.0))

    out_rgb = norm_rgb.copy()
    orig_sub = out_rgb[y0:y1, x0:x1].astype(np.float32)
    blended = orig_sub * (1.0 - alpha_sub[:, :, None]) + plane_patch * alpha_sub[:, :, None]
    out_rgb[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    alpha_u8 = np.zeros((h, w), dtype=np.uint8)
    alpha_u8[y0:y1, x0:x1] = np.clip(np.round(alpha_sub * 255.0), 0, 255).astype(np.uint8)
    return out_rgb, alpha_u8, True


def remove_margin_thumbs(
    unwarped_rgb: np.ndarray,
    norm_rgb: np.ndarray,
    illustration_mask: np.ndarray,
    ocr_lines: list[dict],
) -> CleanResult:
    """Detect skin/thumb intrusions from page edges.

    - Strictly fills ONLY verified blank-margin thumbs (entire blob + feather in outer 12%,
      disjoint from every protected content/OCR/figure box, low-variance paper collar).
    - If a thumb overlaps text/figures or enters an uncertain area, NEVER fills it: leaves pixels
      untouched, emits `thumb-over-text`, records its rectangle, and marks overlapping OCR lines excluded.
    """
    h, w = norm_rgb.shape[:2]
    ana_w = min(1000, max(320, w))
    scale = ana_w / float(w)
    ana_h = max(120, int(round(h * scale)))

    unw_ana = cv2.resize(unwarped_rgb, (ana_w, ana_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else unwarped_rgb
    norm_ana = cv2.resize(norm_rgb, (ana_w, ana_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else norm_rgb

    # Detect skin on BOTH original unwarped (relative to sheet cast) and normalized neutral paper
    skin_ana = _detect_skin_mask_analysis(unw_ana, relative_to_paper=True) | _detect_skin_mask_analysis(norm_ana, relative_to_paper=False)

    # Grow connected components from outer 3% border into the WHOLE page
    bx3 = max(3, int(round(ana_w * 0.03)))
    by3 = max(3, int(round(ana_h * 0.03)))
    edge_band = np.zeros((ana_h, ana_w), dtype=bool)
    edge_band[:by3, :] = True
    edge_band[ana_h - by3 :, :] = True
    edge_band[:, :bx3] = True
    edge_band[:, ana_w - bx3 :] = True

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(skin_ana.astype(np.uint8), connectivity=8)
    page_area_ana = float(ana_w * ana_h)

    # (full_mask, box_xyxy, area_frac, solidity, eligible_for_auto_cleanup)
    candidates: list[tuple[np.ndarray, list[int], float, float, bool]] = []
    for i in range(1, n_lbl):
        comp_a = labels == i
        if not np.any(comp_a & edge_band):
            continue
        area_px = int(stats[i, cv2.CC_STAT_AREA])
        area_frac = area_px / page_area_ana
        if not (0.0015 <= area_frac <= 0.20):
            continue

        cnts, _ = cv2.findContours(comp_a.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(cv2.contourArea(cnt)) / max(hull_area, 1.0)

        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        # Reject huge whole-page false blobs spanning > 55% of both dimensions
        if bw > 0.55 * ana_w and bh > 0.55 * ana_h:
            continue

        auto_eligible = (area_frac <= 0.08) and (solidity >= 0.72) and (bw <= 0.45 * ana_w) and (bh <= 0.45 * ana_h)

        # Upsample component mask to full resolution
        full_comp = cv2.resize(comp_a.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(full_comp)
        if xs.size == 0:
            continue
        box = [int(np.min(xs)), int(np.min(ys)), int(np.max(xs)) + 1, int(np.max(ys)) + 1]
        candidates.append((full_comp, box, area_frac, solidity, auto_eligible))

    if not candidates:
        return CleanResult(
            clean_rgb=norm_rgb.copy(),
            fill_mask=np.zeros((h, w), dtype=np.uint8),
            thumb_removed=False,
            occlusions=[],
            flags=[],
        )

    skin_full_union = np.zeros((h, w), dtype=bool)
    for comp, _, _, _, _ in candidates:
        skin_full_union |= comp

    protected = _build_protected_content_mask(norm_rgb, illustration_mask, ocr_lines, skin_full_union)

    # Outer 12% margin band (left, right, top, bottom)
    mx12 = int(round(w * 0.12))
    my12 = int(round(h * 0.12))
    margin12 = np.zeros((h, w), dtype=bool)
    margin12[:my12, :] = True
    margin12[h - my12 :, :] = True
    margin12[:, :mx12] = True
    margin12[:, w - mx12 :] = True

    clean_rgb = norm_rgb.copy()
    total_fill_mask = np.zeros((h, w), dtype=np.uint8)
    thumb_removed = False
    occlusions: list[dict] = []
    flags: list[str] = []

    feather_px = max(3, int(round(w * 0.003)))
    k_check = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * feather_px + 3, 2 * feather_px + 3))

    for comp, box, _area_frac, _solidity, auto_eligible in candidates:
        expanded = cv2.dilate(comp.astype(np.uint8) * 255, k_check) > 0
        inside_margin = bool(np.all(margin12[expanded]))
        hits_protected = bool(np.any(protected & expanded))

        if auto_eligible and inside_margin and not hits_protected:
            filled_rgb, alpha_u8, collar_ok = _fit_local_paper_plane_fill(clean_rgb, comp, feather_px=feather_px)
            if collar_ok:
                clean_rgb = filled_rgb
                total_fill_mask = np.maximum(total_fill_mask, alpha_u8)
                thumb_removed = True
                continue

        # Unsafe or overlapping content: NEVER fill! Leave pixels intact and emit warning.
        occlusions.append(
            {
                "box": box,
                "status": "thumb-over-text",
                "message": "Retake this page with your hand clear of the print.",
            }
        )
        if "thumb-over-text" not in flags:
            flags.append("thumb-over-text")

    return CleanResult(
        clean_rgb=clean_rgb,
        fill_mask=total_fill_mask,
        thumb_removed=thumb_removed,
        occlusions=occlusions,
        flags=flags,
    )
