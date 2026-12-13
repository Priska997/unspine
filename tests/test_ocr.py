"""Unit tests for Vision coordinate conversion, UTF-16 NSRange handling, and macOS Vision OCR."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from unspine.manifest import get_font_path
from unspine.ocr import (
    mark_occluded_ocr_lines,
    python_span_to_utf16_nsrange,
    recognize,
    vision_box_to_pixel_xyxy,
)


def test_vision_coordinate_flip_exact_example() -> None:
    # Exact example from PLAN.md 3.5: (0.1, 0.7, 0.2, 0.1) on 1000x2000 -> [100, 400, 300, 600]
    box = vision_box_to_pixel_xyxy(0.1, 0.7, 0.2, 0.1, 1000, 2000)
    assert np.allclose(box, [100.0, 400.0, 300.0, 600.0], atol=1e-5)

    # Top-edge word (y=0.9, h=0.05) -> top of image y0=100, y1=200
    top_box = vision_box_to_pixel_xyxy(0.05, 0.90, 0.25, 0.05, 1000, 2000)
    assert np.allclose(top_box, [50.0, 100.0, 300.0, 200.0], atol=1e-5)

    # Bottom-edge word (y=0.02, h=0.05) -> bottom of image y0=1860, y1=1960
    bot_box = vision_box_to_pixel_xyxy(0.05, 0.02, 0.25, 0.05, 1000, 2000)
    assert np.allclose(bot_box, [50.0, 1860.0, 300.0, 1960.0], atol=1e-5)


def test_utf16_nsrange_for_non_bmp_characters() -> None:
    # Mathematical italic small theta U+1D703 takes 2 UTF-16 code units!
    text = "cos 𝜃 equals 0.5"
    idx_theta = text.index("𝜃")
    idx_equals = text.index("equals")

    assert python_span_to_utf16_nsrange(text, idx_theta, idx_theta + 1) == (4, 2)
    # "equals" starts at Python index 6, which is UTF-16 offset 7!
    assert python_span_to_utf16_nsrange(text, idx_equals, idx_equals + 6) == (7, 6)


def test_ocr_none_engine() -> None:
    blank = np.full((200, 200, 3), 245, dtype=np.uint8)
    res = recognize(blank, engine="none", languages=["en-US"])
    assert res.engine == "none"
    assert res.lines == []


def test_mark_occluded_lines_excludes_covered_words() -> None:
    lines = [
        {"text": "clean line", "box": [50, 50, 300, 80], "words": [{"text": "clean", "box": [50, 50, 150, 80]}, {"text": "line", "box": [160, 50, 300, 80]}]},
        {"text": "covered word", "box": [50, 200, 300, 230], "words": [{"text": "covered", "box": [50, 200, 180, 230]}, {"text": "word", "box": [190, 200, 300, 230]}]},
    ]
    occlusions = [{"box": [150, 190, 350, 250], "status": "thumb-over-text"}]
    retained = mark_occluded_ocr_lines(lines, occlusions)
    assert retained == 2
    assert lines[0]["excluded"] is False
    assert lines[1]["excluded"] is True


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision is macOS-only")
def test_apple_vision_recognizes_top_and_bottom_words() -> None:
    img = Image.new("RGB", (900, 600), (248, 244, 234))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(get_font_path("DejaVuSerif-Bold.ttf")), 46)
    draw.text((70, 40), "TOPEDGE radiant intensity", fill=(20, 24, 28), font=font)
    draw.text((70, 500), "BOTTOMEDGE visible spectrum", fill=(20, 24, 28), font=font)

    res = recognize(np.asarray(img), engine="vision", languages=["en-US"])
    assert res.engine == "vision"
    assert len(res.lines) >= 2
    joined = " ".join(ln.text for ln in res.lines).lower()
    assert "radiant intensity" in joined
    assert "visible spectrum" in joined

    # Verify top line sits near y~40..100 and bottom line near y~500..560 (proving no y-flip bug)
    top_ln = min(res.lines, key=lambda ln: ln.box[1])
    bot_ln = max(res.lines, key=lambda ln: ln.box[1])
    assert top_ln.box[1] < 130.0
    assert bot_ln.box[1] > 440.0
    assert len(top_ln.words) >= 2
