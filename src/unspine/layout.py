"""Document layout analysis: column reading order, paragraph reflow, and clean figure cropping."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def detect_and_crop_figures(
    clean_rgb: np.ndarray,
    illustration_mask: np.ndarray,
    ocr_lines: list[dict],
    figures_dir: Path,
    rel_prefix: str,
) -> list[dict]:
    """Detect figure/chart regions (colored graphics or framed diagrams), crop cleanly, and save PNGs."""
    h, w = clean_rgb.shape[:2]
    gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY)

    # Start from color-detected illustration mask, plus framed/dense vector diagram regions
    fig_mask = np.zeros((h, w), dtype=np.uint8)
    if illustration_mask is not None and illustration_mask.shape == (h, w):
        fig_mask[illustration_mask] = 255

    # Also look for graphic/diagram regions with non-text high-aspect or tall connected shapes (e.g., axes, curves, arcs)
    # Exclude margins (outer 5%)
    bg = cv2.GaussianBlur(gray, (41, 41), 0)
    dark = (bg.astype(np.int16) - gray.astype(np.int16)) > 22
    dark_u8 = dark.astype(np.uint8) * 255
    mx, my = int(round(w * 0.05)), int(round(h * 0.05))
    dark_u8[:my, :] = 0
    dark_u8[h - my :, :] = 0
    dark_u8[:, :mx] = 0
    dark_u8[:, w - mx :] = 0

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(dark_u8, connectivity=8)
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        # Large graphic stroke (diagram frame, plot axis, large curve, circle) much taller than body text/rules
        if bh >= int(0.11 * h) and bw >= int(0.14 * w) and area < int(0.65 * w * h):
            fig_mask[y : y + bh, x : x + bw] = 255

    if not np.any(fig_mask):
        return []

    # Do NOT let figures swallow wide prose lines or equation lines above/below them
    for ln in ocr_lines:
        lbox = ln.get("box")
        txt = str(ln.get("text", "")).strip()
        if not lbox:
            continue
        lw = float(lbox[2] - lbox[0])
        if lw >= 0.45 * w or len(txt.split()) >= 6:
            ly0 = max(0, int(round(lbox[1])) - 4)
            ly1 = min(h, int(round(lbox[3])) + 4)
            fig_mask[ly0:ly1, :] = 0

    # Merge nearby parts of the same chart/diagram (axes + legend + curves), keeping vertical merge modest
    merge_x = max(18, int(round(w * 0.035)))
    merge_y = max(10, int(round(h * 0.015)))
    merged = cv2.morphologyEx(fig_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (merge_x, merge_y)))

    n_f, _, fstats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    boxes: list[list[int]] = []
    min_w = int(round(w * 0.22))
    min_h = int(round(h * 0.14))
    pad = max(8, int(round(w * 0.008)))

    for i in range(1, n_f):
        x, y, bw, bh, _ = fstats[i]
        if bw < min_w or bh < min_h:
            continue
        if bw > int(0.92 * w) and bh > int(0.75 * h):
            continue
        x0 = int(max(0, x - pad))
        y0 = int(max(0, y - pad))
        x1 = int(min(w, x + bw + pad))
        y1 = int(min(h, y + bh + pad))

        # Keep captions and wide prose lines strictly outside figure crop
        for ln in ocr_lines:
            txt = str(ln.get("text", "")).strip()
            lbox = ln.get("box")
            if not lbox:
                continue
            ly0, ly1 = float(lbox[1]), float(lbox[3])
            lw = float(lbox[2] - lbox[0])
            if re.match(r"^(Fig\.?|Figure)\s+\d+", txt, re.IGNORECASE) or lw >= 0.45 * w:
                if ly0 >= y0 + 0.65 * (y1 - y0) and ly0 < y1:
                    y1 = max(y0 + min_h, int(round(ly0 - 4)))
                elif ly1 <= y0 + 0.25 * (y1 - y0) and ly1 > y0:
                    y0 = min(y1 - min_h, int(round(ly1 + 4)))

        boxes.append([x0, y0, x1, y1])

    # Sort figures top-to-bottom, left-to-right
    boxes.sort(key=lambda b: (b[1], b[0]))

    figures: list[dict] = []
    if boxes:
        figures_dir.mkdir(parents=True, exist_ok=True)
    for idx, box in enumerate(boxes, start=1):
        x0, y0, x1, y1 = box
        crop = clean_rgb[y0:y1, x0:x1]
        fname = f"f{idx:02d}.png"
        out_path = figures_dir / fname
        Image.fromarray(crop, mode="RGB").save(out_path, format="PNG")
        figures.append(
            {
                "path": f"{rel_prefix}/{fname}",
                "box": [x0, y0, x1, y1],
            }
        )
    return figures


def _find_column_split(lines_indexed: list[tuple[int, dict]], page_w: int) -> float | None:
    """Detect a clear vertical whitespace gutter >= 5% page width spanning >= 60% of the block height."""
    if len(lines_indexed) < 6:
        return None
    # Check candidate x splits in [0.35, 0.65] of page width
    min_y = min(float(ln["box"][1]) for _, ln in lines_indexed)
    max_y = max(float(ln["box"][3]) for _, ln in lines_indexed)
    block_h = max(1.0, max_y - min_y)

    gutter_w = 0.05 * page_w
    best_x: float | None = None
    best_score = 0.0

    for frac in np.linspace(0.38, 0.62, 25):
        xc = float(frac * page_w)
        left_count = 0
        right_count = 0
        crossing_h = 0.0
        for _, ln in lines_indexed:
            x0, y0, x1, y1 = [float(v) for v in ln["box"]]
            if x1 <= xc - 0.5 * gutter_w:
                left_count += 1
            elif x0 >= xc + 0.5 * gutter_w:
                right_count += 1
            else:
                crossing_h += (y1 - y0)
        clear_frac = max(0.0, 1.0 - crossing_h / block_h)
        if left_count >= 3 and right_count >= 3 and clear_frac >= 0.60:
            # Verify no single wide line cuts right across the middle
            crossing_lines = sum(
                1 for _, ln in lines_indexed if float(ln["box"][0]) < xc - 0.3 * gutter_w and float(ln["box"][2]) > xc + 0.3 * gutter_w
            )
            if crossing_lines == 0:
                score = clear_frac * min(left_count, right_count)
                if score > best_score:
                    best_score = score
                    best_x = xc
    return best_x


def _order_lines_reading_order(
    ocr_lines: list[dict],
    page_w: int,
    reading_order: str,
) -> list[int]:
    """Order line indices respecting column gutters, reading order (ltr/rtl), and top-to-bottom flow."""
    indexed = [(i, ln) for i, ln in enumerate(ocr_lines)]
    if not indexed:
        return []

    split_x = _find_column_split(indexed, page_w)
    if split_x is not None:
        left_col = [(i, ln) for i, ln in indexed if 0.5 * (ln["box"][0] + ln["box"][2]) < split_x]
        right_col = [(i, ln) for i, ln in indexed if 0.5 * (ln["box"][0] + ln["box"][2]) >= split_x]
        left_col.sort(key=lambda item: (item[1]["box"][1], item[1]["box"][0]))
        right_col.sort(key=lambda item: (item[1]["box"][1], item[1]["box"][0]))
        cols = [right_col, left_col] if reading_order == "rtl" else [left_col, right_col]
        return [i for col in cols for i, _ in col]

    # Single column: cluster lines on the same visual row (within 0.45 * median height)
    heights = [max(4.0, float(ln["box"][3] - ln["box"][1])) for _, ln in indexed]
    med_h = float(np.median(heights)) if heights else 20.0
    indexed.sort(key=lambda item: float(item[1]["box"][1]))

    rows: list[list[tuple[int, dict]]] = []
    for item in indexed:
        y_mid = 0.5 * (float(item[1]["box"][1]) + float(item[1]["box"][3]))
        if rows:
            prev_y = float(np.mean([0.5 * (float(x[1]["box"][1]) + float(x[1]["box"][3])) for x in rows[-1]]))
            if abs(y_mid - prev_y) <= 0.48 * med_h:
                rows[-1].append(item)
                continue
        rows.append([item])

    ordered: list[int] = []
    for row in rows:
        row.sort(key=lambda item: float(item[1]["box"][0]), reverse=(reading_order == "rtl"))
        ordered.extend(i for i, _ in row)
    return ordered


def _box_inside_figure(ln: dict, figures: list[dict], page_w: int) -> bool:
    """True when a short OCR label/tick center falls inside a figure box (never hides wide prose lines)."""
    line_box = ln["box"]
    txt = str(ln.get("text", "")).strip()
    if float(line_box[2] - line_box[0]) >= 0.45 * page_w or len(txt.split()) >= 6:
        return False
    cx = 0.5 * (float(line_box[0]) + float(line_box[2]))
    cy = 0.5 * (float(line_box[1]) + float(line_box[3]))
    for fig in figures:
        fx0, fy0, fx1, fy1 = [float(v) for v in fig["box"]]
        if fx0 <= cx <= fx1 and fy0 <= cy <= fy1:
            return True
    return False


def build_page_blocks(
    ocr_lines: list[dict],
    figures: list[dict],
    page_w: int,
    page_h: int,
    reading_order: str = "ltr",
) -> list[dict]:
    """Group OCR lines and figures into ordered structured blocks for clean Markdown export.

    Each block has: {kind: 'heading'|'paragraph'|'equation'|'list'|'caption'|'figure', box, line_indices, figure_path?}
    """
    ordered_indices = _order_lines_reading_order(ocr_lines, page_w, reading_order)

    # Filter out lines that are inside figure interiors (axis labels) or excluded due to occlusion
    text_indices: list[int] = []
    for idx in ordered_indices:
        ln = ocr_lines[idx]
        if ln.get("excluded"):
            continue
        if _box_inside_figure(ln, figures, page_w):
            continue
        text_indices.append(idx)

    heights = [max(4.0, float(ocr_lines[i]["box"][3] - ocr_lines[i]["box"][1])) for i in text_indices]
    med_h = float(np.median(heights)) if heights else 24.0

    # Compute typical vertical line pitch among consecutive close lines
    pitches: list[float] = []
    for a, b in zip(text_indices, text_indices[1:]):
        dy = float(ocr_lines[b]["box"][1]) - float(ocr_lines[a]["box"][1])
        if 0.6 * med_h <= dy <= 3.0 * med_h:
            pitches.append(dy)
    med_pitch = float(np.median(pitches)) if pitches else 1.45 * med_h

    def _classify_single_line(idx: int) -> str:
        ln = ocr_lines[idx]
        txt = str(ln.get("text", "")).strip()
        lh = float(ln["box"][3] - ln["box"][1])
        lw = float(ln["box"][2] - ln["box"][0])
        if re.match(r"^(Fig\.?|Figure)\s+\d+", txt, re.IGNORECASE):
            return "caption"
        if re.match(r"^([-*•]|\d+[.)])\s+", txt):
            return "list"
        # Heading: notably taller font (not just a slightly skewed body line) and short title length
        if lh >= 1.62 * med_h and len(txt) <= 55 and not txt.endswith(","):
            return "heading"
        # Equation: short math/formula line containing math operators or unit intervals
        cx = 0.5 * (float(ln["box"][0]) + float(ln["box"][2]))
        if (
            lw < 0.56 * page_w
            and abs(cx - 0.5 * page_w) < 0.30 * page_w
            and any(sym in txt for sym in ("=", "≈", "≤", "≥", "∑", "∫", "√", "θ", "cos(", "sin(", "²", "->", "lambda ", "fmax"))
            and len(txt) <= 48
            and not txt.endswith(".")
        ):
            return "equation"
        return "paragraph"

    blocks: list[dict] = []
    for idx in text_indices:
        ln = ocr_lines[idx]
        kind = _classify_single_line(idx)
        lbox = [float(v) for v in ln["box"]]

        if (
            kind == "paragraph"
            and blocks
            and blocks[-1]["kind"] in ("paragraph", "caption")
        ):
            prev_idx = blocks[-1]["line_indices"][-1]
            pbox = [float(v) for v in ocr_lines[prev_idx]["box"]]
            gap = lbox[1] - pbox[1]
            same_col = abs(lbox[0] - pbox[0]) <= max(0.08 * page_w, 2.2 * med_h)
            prev_text = str(ocr_lines[prev_idx].get("text", "")).strip()
            # Keep standalone short folio/header lines separate from body paragraphs
            prev_is_header = float(pbox[1]) < 0.085 * page_h and (pbox[2] - pbox[0]) < 0.55 * page_w
            curr_is_footer = float(lbox[1]) > 0.91 * page_h
            max_gap = 1.25 * med_pitch if blocks[-1]["kind"] == "caption" else 1.55 * med_pitch
            # Caption continuation lines are narrower/smaller than body lines (not full-width body prose starting a paragraph)
            caption_ok = True
            if blocks[-1]["kind"] == "caption":
                lh_curr = lbox[3] - lbox[1]
                lh_prev = pbox[3] - pbox[1]
                caption_ok = (lh_curr <= max(lh_prev * 1.12, 0.92 * med_h)) and not prev_text.endswith(".")
            if (
                0.0 <= gap <= max_gap
                and same_col
                and caption_ok
                and not prev_is_header
                and not curr_is_footer
                and not (len(prev_text) < 28 and prev_text.endswith("."))
            ):
                blocks[-1]["line_indices"].append(idx)
                bb = blocks[-1]["box"]
                blocks[-1]["box"] = [
                    min(bb[0], lbox[0]),
                    min(bb[1], lbox[1]),
                    max(bb[2], lbox[2]),
                    max(bb[3], lbox[3]),
                ]
                continue

        blocks.append(
            {
                "kind": kind,
                "box": [round(v, 2) for v in lbox],
                "line_indices": [idx],
                "figure_path": None,
            }
        )

    # Interleave figure blocks by vertical position
    for fig in figures:
        blocks.append(
            {
                "kind": "figure",
                "box": [round(float(v), 2) for v in fig["box"]],
                "line_indices": [],
                "figure_path": fig["path"],
            }
        )

    blocks.sort(key=lambda b: (float(b["box"][1]), float(b["box"][0])))
    return blocks
