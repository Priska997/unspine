"""Unit tests for geometric backward maps, UVDoc grid convention, byte-identical replay, and mesh straightening."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from unspine.geometry import (
    apply_backward_map,
    build_homography_map,
    load_map_npz,
    render_mesh_overlay,
    save_map_npz,
    validate_and_clamp_map,
)
from unspine.uvdoc import interpolate_uvdoc_grid


def test_uvdoc_identity_and_asymmetric_grid_convention() -> None:
    gh, gw = 45, 31
    gx = np.linspace(-1.0, 1.0, gw, dtype=np.float32)
    gy = np.linspace(-1.0, 1.0, gh, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    coarse = np.stack([xx, yy], axis=0)[None, ...]  # [1, 2, 45, 31]

    raw_h, raw_w = 500, 400
    out_h, out_w = 320, 240
    mx, my = interpolate_uvdoc_grid(coarse, raw_h, raw_w, out_h, out_w)

    assert mx.shape == (out_h, out_w)
    assert my.shape == (out_h, out_w)
    # Exact corner alignment (align_corners=True)
    assert np.isclose(mx[0, 0], 0.0, atol=1e-4)
    assert np.isclose(my[0, 0], 0.0, atol=1e-4)
    assert np.isclose(mx[0, -1], raw_w - 1.0, atol=1e-4)
    assert np.isclose(my[-1, 0], raw_h - 1.0, atol=1e-4)
    assert np.isclose(mx[-1, -1], raw_w - 1.0, atol=1e-4)
    assert np.isclose(my[-1, -1], raw_h - 1.0, atol=1e-4)

    # Asymmetric grid test catches x/y swaps!
    asym = coarse.copy()
    asym[0, 0, :, :] = np.clip(xx * 0.5 + 0.25, -1.0, 1.0)
    asym[0, 1, :, :] = np.clip(yy * 0.8 - 0.1, -1.0, 1.0)
    ax, ay = interpolate_uvdoc_grid(asym, raw_h, raw_w, out_h, out_w)
    # Top-left should map to x = (0.5*(-1)+0.25 + 1)/2 * 399 = 0.375 * 399
    assert np.isclose(ax[0, 0], 0.375 * (raw_w - 1), atol=1e-3)
    # Top-left y = (0.8*(-1)-0.1 + 1)/2 * 499 = 0.05 * 499
    assert np.isclose(ay[0, 0], 0.05 * (raw_h - 1), atol=1e-3)


def test_map_validation_rejects_folds_and_nans() -> None:
    quad = np.array([[20, 20], [380, 20], [380, 480], [20, 480]], dtype=np.float32)
    mx, my = build_homography_map(quad, 200, 260)

    ok, reason, _, _, _ = validate_and_clamp_map(mx, my, 500, 400)
    assert ok is True and reason is None

    # Swapping columns flips Jacobian sign -> inverted cells MUST be rejected
    ok_flip, reason_flip, _, _, _ = validate_and_clamp_map(mx[:, ::-1].copy(), my, 500, 400)
    assert ok_flip is False and reason_flip is not None and "inverted" in reason_flip

    # Nonfinite entry MUST be rejected
    bad = mx.copy()
    bad[10, 10] = np.nan
    ok_nan, reason_nan, _, _, _ = validate_and_clamp_map(bad, my, 500, 400)
    assert ok_nan is False and reason_nan == "nonfinite-map"


def test_byte_identical_replay_and_mesh_overlay_dimensions(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 255, size=(420, 340, 3), dtype=np.uint8)
    quad = np.array([[15, 25], [320, 18], [325, 405], [12, 398]], dtype=np.float32)
    mx, my = build_homography_map(quad, 240, 320)

    unwarped = apply_backward_map(raw, mx, my)
    map_path = tmp_path / "map.npz"
    save_map_npz(map_path, mx, my)
    rx, ry = load_map_npz(map_path)
    replayed = apply_backward_map(raw, rx, ry)
    assert np.array_equal(unwarped, replayed)

    overlay = render_mesh_overlay(raw, mx, my, planar_map_x=mx + 8.0, planar_map_y=my)
    assert overlay.shape == raw.shape
    assert overlay.dtype == np.uint8
    assert not np.array_equal(overlay, raw)
