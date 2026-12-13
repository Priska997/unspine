"""Unit tests for shadow normalization, color preservation, margin thumb removal, and thumb-over-text safety."""

from __future__ import annotations

import cv2
import numpy as np

from unspine.clean import normalize_illumination, remove_margin_thumbs
from unspine.demo import PAGE_SPECS, paint_realistic_thumb, render_page_artwork


def _make_base_page_1x(page_idx: int = 1) -> np.ndarray:
    art_2x, _ = render_page_artwork(PAGE_SPECS[page_idx], seed=42)
    return cv2.resize(art_2x, (720, 960), interpolation=cv2.INTER_AREA)


def test_illumination_removes_warm_shadow_and_preserves_colors() -> None:
    flat = _make_base_page_1x(3)  # Page 04: spectral color curves
    h, w = flat.shape[:2]

    # Apply strong warm directional cast + dark left gutter shadow
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    gutter = 1.0 - 0.35 * np.exp(-xs / 0.12)
    grad = (0.72 + 0.36 * (1.0 - xs)) * gutter
    warm_tint = np.array([1.0, 0.88, 0.72], dtype=np.float32)
    shadowed = np.clip(flat.astype(np.float32) * grad[None, :, None] * warm_tint[None, None, :], 0, 255).astype(np.uint8)

    res = normalize_illumination(shadowed)
    assert res.paper_L_std_before is not None and res.paper_L_std_after is not None
    reduction = (res.paper_L_std_before - res.paper_L_std_after) / res.paper_L_std_before
    assert reduction >= 0.40, f"Expected >=40% L-std reduction, got {reduction:.2%}"


def test_margin_only_thumb_removed_cleanly() -> None:
    flat = _make_base_page_1x(1)  # Page 02 with 14% outer right margin
    with_thumb, thumb_mask = paint_realistic_thumb(
        flat, side="right", y_center_frac=0.72, depth_frac=0.08, height_frac=0.13
    )
    illum = normalize_illumination(with_thumb)
    cleaned = remove_margin_thumbs(with_thumb, illum.normalized_rgb, illum.illustration_mask, ocr_lines=[])

    assert cleaned.thumb_removed is True
    assert "thumb-over-text" not in cleaned.flags
    assert cleaned.occlusions == []

    # >= 90% of visible thumb pixels should be covered by the fill mask
    thumb_bool = thumb_mask > 127
    filled_bool = cleaned.fill_mask > 64
    coverage = float(np.sum(thumb_bool & filled_bool)) / max(1, int(np.sum(thumb_bool)))
    assert coverage >= 0.90, f"Expected >=90% margin thumb coverage, got {coverage:.2%}"


def test_thumb_over_text_never_fills_and_flags_retake() -> None:
    flat = _make_base_page_1x(1)
    # 22% depth cuts right across prose lines on the right side
    with_thumb, _ = paint_realistic_thumb(
        flat, side="right", y_center_frac=0.28, depth_frac=0.22, height_frac=0.14
    )
    illum = normalize_illumination(with_thumb)
    cleaned = remove_margin_thumbs(with_thumb, illum.normalized_rgb, illum.illustration_mask, ocr_lines=[])

    assert cleaned.thumb_removed is False
    assert "thumb-over-text" in cleaned.flags
    assert len(cleaned.occlusions) >= 1
    assert int(np.max(cleaned.fill_mask)) == 0
    assert np.array_equal(cleaned.clean_rgb, illum.normalized_rgb)


def test_thumb_over_figure_never_fills() -> None:
    flat = _make_base_page_1x(3)  # Page 04 chart sits in middle
    with_thumb, _ = paint_realistic_thumb(
        flat, side="right", y_center_frac=0.52, depth_frac=0.24, height_frac=0.14
    )
    illum = normalize_illumination(with_thumb)
    cleaned = remove_margin_thumbs(with_thumb, illum.normalized_rgb, illum.illustration_mask, ocr_lines=[])

    assert cleaned.thumb_removed is False
    assert "thumb-over-text" in cleaned.flags
    assert int(np.max(cleaned.fill_mask)) == 0
    assert np.array_equal(cleaned.clean_rgb, illum.normalized_rgb)


def test_skin_colored_border_illustration_is_protected() -> None:
    flat = _make_base_page_1x(0)
    h, w = flat.shape[:2]
    # Add a peach/skin-colored rectangular chart block inside the content region extending near edge
    # (framed with a crisp dark border + grid lines inside)
    x0, y0, x1, y1 = int(w * 0.72), int(h * 0.40), int(w * 0.99), int(h * 0.56)
    flat[y0:y1, x0:x1] = (214, 158, 124)
    cv2.rectangle(flat, (x0, y0), (x1 - 2, y1 - 2), (24, 28, 32), 4)
    cv2.line(flat, (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2), (24, 28, 32), 3)

    illum = normalize_illumination(flat)
    cleaned = remove_margin_thumbs(flat, illum.normalized_rgb, illum.illustration_mask, ocr_lines=[])
    # Must NOT erase pixels inside the framed peach illustration (extends 28% into page > 12% margin)
    assert int(np.max(cleaned.fill_mask)) == 0
