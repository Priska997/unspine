"""Unit tests for optical-flow stillness detection, sharpness ranking, and adjacent pHash/edge dedup."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unspine.frames import (
    compute_laplacian_sharpness,
    extract_stable_frames,
    is_adjacent_duplicate,
)
from unspine.manifest import get_font_path


def _make_book_frame(
    text: str,
    *,
    width: int = 960,
    height: int = 540,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    img = Image.new("RGB", (width, height), (50, 36, 28))
    draw = ImageDraw.Draw(img)
    # Contrasting ivory book spread on walnut desk
    draw.rectangle([120, 40, width - 120, height - 40], fill=(246, 242, 234), outline=(180, 174, 162), width=3)
    draw.line([(width // 2, 40), (width // 2, height - 40)], fill=(150, 142, 132), width=6)
    font = ImageFont.truetype(str(get_font_path("DejaVuSerif-Bold.ttf")), 30)
    body = ImageFont.truetype(str(get_font_path("DejaVuSans.ttf")), 20)
    draw.text((160, 80), text, fill=(24, 28, 32), font=font)
    for row in range(6):
        y = 140 + row * 48
        draw.text((160, y), f"{text} line {row + 1} optical flow test", fill=(32, 36, 40), font=body)
        draw.text((width // 2 + 40, y), f"Right side {text} sample {row + 1}", fill=(32, 36, 40), font=body)
    arr = np.asarray(img, dtype=np.uint8)
    if shift_x != 0.0 or shift_y != 0.0:
        M = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
        arr = cv2.warpAffine(arr, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
    if blur_sigma > 0.0:
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=blur_sigma)
    return arr


def _write_mp4(path: Path, frames_rgb: list[np.ndarray], fps: float = 10.0) -> None:
    h, w = frames_rgb[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened()
    try:
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def test_pauses_jitter_sharp_moving_leaf_and_final_pause(tmp_path: Path) -> None:
    page_a = _make_book_frame("Chapter Alpha")
    page_b = _make_book_frame("Chapter Beta")
    frames: list[np.ndarray] = []

    # Hold 1: 6 frames (600 ms) of page A with subtle camera jitter (±1.5 px) and blur on first frame
    for i in range(6):
        blur = 2.0 if i == 0 else 0.0
        frames.append(_make_book_frame("Chapter Alpha", shift_x=0.4 * (i % 3), shift_y=0.3 * (i % 2), blur_sigma=blur))

    # Moving transition (4 frames): includes a sharp moving leaf shifting 25 px/frame -> must NOT be selected
    for k in range(1, 5):
        frames.append(_make_book_frame("Mid Turn", shift_x=35.0 * k, shift_y=12.0 * k, blur_sigma=0.0))

    # Repeat hold of page A (5 frames) -> should merge as adjacent duplicate!
    for i in range(5):
        frames.append(page_a.copy())

    # Another moving transition (3 frames)
    for k in range(1, 4):
        frames.append(_make_book_frame("Turning", shift_x=-40.0 * k, shift_y=10.0 * k))

    # Final pause at EOF: 5 frames of page B -> must be flushed cleanly at EOF
    for i in range(5):
        frames.append(page_b.copy())

    vid = tmp_path / "clip.mp4"
    _write_mp4(vid, frames, fps=10.0)
    _, selected = extract_stable_frames(vid)

    assert len(selected) == 2
    assert selected[0].sharpness >= 0.90 * compute_laplacian_sharpness(page_a)
    assert selected[1].timestamp_ms >= 1400


def test_adjacent_dedup_distinguishes_same_template_text_change() -> None:
    same_1 = _make_book_frame("Page 01 Same")
    same_2 = _make_book_frame("Page 01 Same", shift_x=1.5, shift_y=-1.0)
    diff_text = _make_book_frame("Page 99 Different Content")

    assert is_adjacent_duplicate(same_1, same_2) is True
    assert is_adjacent_duplicate(same_1, diff_text) is False
