"""Unit tests for spread detection, gutter seam splitting, single mode, and RTL ordering."""

from __future__ import annotations

import numpy as np

from unspine.spread import split_spread


def _make_synthetic_spread(
    *,
    w: int = 1200,
    h: int = 800,
    with_gutter: bool = True,
) -> np.ndarray:
    img = np.full((h, w, 3), (42, 30, 22), dtype=np.uint8)
    # Book region spanning 100..1100 x 80..720 (aspect = 1000/640 = 1.56 >= 1.18)
    bx0, by0, bx1, by1 = 100, 80, 1100, 720
    img[by0:by1, bx0:bx1] = (242, 238, 230)

    # Distinguish left page (red marker) vs right page (blue marker) to verify RTL never mirrors pixels
    img[200:260, 220:320] = (210, 50, 40)   # left marker
    img[200:260, 880:980] = (40, 90, 210)   # right marker

    if with_gutter:
        cx = (bx0 + bx1) // 2
        xs = np.arange(bx0, bx1, dtype=np.float32)
        dist = np.abs(xs - cx)
        gutter_factor = 1.0 - 0.45 * np.exp(-dist / 16.0)
        sheet = img[by0:by1, bx0:bx1].astype(np.float32) * gutter_factor[None, :, None]
        img[by0:by1, bx0:bx1] = np.clip(np.round(sheet), 0, 255).astype(np.uint8)
    return img


def test_auto_splits_spread_ltr_and_rtl_without_mirroring() -> None:
    spread = _make_synthetic_spread(with_gutter=True)

    ltr = split_spread(spread, mode="auto", reading_order="ltr")
    assert len(ltr) == 2
    assert [c.side for c in ltr] == ["left", "right"]
    assert ltr[0].seam_crop is not None
    # Left crop should contain the red marker (high R - B), right crop should contain the blue marker
    assert float(np.max(ltr[0].raw_rgb[:, :, 0].astype(int) - ltr[0].raw_rgb[:, :, 2].astype(int))) > 120
    assert float(np.max(ltr[1].raw_rgb[:, :, 2].astype(int) - ltr[1].raw_rgb[:, :, 0].astype(int))) > 120

    rtl = split_spread(spread, mode="auto", reading_order="rtl")
    assert [c.side for c in rtl] == ["right", "left"]
    # Pixels are NOT mirrored: RTL first page is identical to LTR right page
    assert np.array_equal(rtl[0].raw_rgb, ltr[1].raw_rgb)
    assert np.array_equal(rtl[1].raw_rgb, ltr[0].raw_rgb)


def test_single_mode_bypasses_split() -> None:
    spread = _make_synthetic_spread(with_gutter=True)
    res = split_spread(spread, mode="single", reading_order="ltr")
    assert len(res) == 1
    assert res[0].side == "single"
    assert res[0].seam_crop is None


def test_auto_keeps_single_when_narrow_or_no_gutter() -> None:
    flat_wide = _make_synthetic_spread(with_gutter=False)
    res = split_spread(flat_wide, mode="auto")
    assert len(res) == 1
    assert "ambiguous-wide-spread" in res[0].flags

    forced = split_spread(flat_wide, mode="spread")
    assert len(forced) == 2
    assert "forced-center-split" in forced[0].flags
