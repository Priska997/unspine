"""Unit tests for searchable PDF alignment, invisible text rendering, Markdown escaping, and zero-CV re-export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from unspine.export import export_books_atomic, reexport_job
from unspine.manifest import SCHEMA_VERSION, get_font_path, save_manifest


def _create_mini_job(job_dir: Path, *, with_warning: bool = False) -> dict:
    job_dir.mkdir(parents=True, exist_ok=True)
    pdir = job_dir / "pages" / "p0001"
    pdir.mkdir(parents=True, exist_ok=True)

    w, h = 800, 1000
    img = Image.new("RGB", (w, h), (248, 244, 234))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(get_font_path("DejaVuSans.ttf")), 36)
    draw.text((80, 120), "Sampling frequency exceeds Nyquist", fill=(20, 24, 28), font=font)
    clean_path = pdir / "clean.png"
    img.save(clean_path, format="PNG")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "revision": 0,
        "title": 'Notes: "Light" & Optics',
        "source": {"filename": "clip.mp4", "sha256": "0" * 64, "width": 1920, "height": 1080, "fps": 30.0, "duration_ms": 1000},
        "settings": {"mode": "single", "reading_order": "ltr", "languages": ["en-US"], "dpi": 150},
        "warnings": [],
        "pages": [
            {
                "id": "p0001",
                "spread_id": "s0001",
                "side": "single",
                "timestamp_ms": 500,
                "crop_xyxy": [0, 0, w, h],
                "raw_size": [w, h],
                "size": [w, h],
                "paths": {"clean": "pages/p0001/clean.png"},
                "geometry": {"engine": "mesh", "model_sha256": None, "clamped_count": 0, "fallback_reason": None},
                "metrics": {
                    "sharpness": 500.0,
                    "curvature_before": 0.01,
                    "curvature_after": 0.001,
                    "paper_L_std_before": 5.0,
                    "paper_L_std_after": 1.0,
                    "thumb_removed": False,
                    "ocr_word_count": 4,
                },
                "flags": ["thumb-over-text"] if with_warning else [],
                "occlusions": [{"box": [600, 500, 790, 620], "status": "thumb-over-text"}] if with_warning else [],
                "review": {"order": 0, "deleted": False},
                "ocr": {
                    "engine": "vision",
                    "revision": "test",
                    "languages": ["en-US"],
                    "lines": [
                        {
                            "text": "Sampling frequency exceeds Nyquist",
                            "box": [80.0, 120.0, 680.0, 164.0],
                            "confidence": 0.99,
                            "words": [
                                {"text": "Sampling", "box": [80.0, 120.0, 230.0, 164.0]},
                                {"text": "frequency", "box": [240.0, 120.0, 410.0, 164.0]},
                                {"text": "exceeds", "box": [420.0, 120.0, 550.0, 164.0]},
                                {"text": "Nyquist", "box": [560.0, 120.0, 680.0, 164.0]},
                            ],
                            "excluded": False,
                        }
                    ],
                },
                "blocks": [
                    {"kind": "paragraph", "box": [80.0, 120.0, 680.0, 164.0], "line_indices": [0], "figure_path": None}
                ],
                "figures": [],
            }
        ],
        "exports": {"revision": -1, "pdf": None, "markdown": None},
    }
    save_manifest(job_dir, manifest)
    return manifest


def test_searchable_pdf_alignment_invisible_render_and_markdown(tmp_path: Path) -> None:
    manifest = _create_mini_job(tmp_path, with_warning=True)
    updated = export_books_atomic(tmp_path, manifest)

    pdf_path = tmp_path / "book.pdf"
    md_path = tmp_path / "book.md"
    assert pdf_path.is_file()
    assert md_path.is_file()
    assert updated["exports"]["revision"] == 0

    # Verify pypdf extracts the searchable phrase cleanly
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 1
    extracted = reader.pages[0].extract_text() or ""
    assert "Sampling" in extracted and "Nyquist" in extracted

    # Verify PDFium renders visually identical image (invisible render mode 3 adds zero ink!)
    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[0]
    rendered = np.asarray(page.render(scale=150.0 / 72.0).to_pil().convert("RGB"))
    orig = np.asarray(Image.open(tmp_path / "pages/p0001/clean.png").convert("RGB"))
    assert abs(rendered.shape[0] - orig.shape[0]) <= 1
    assert abs(rendered.shape[1] - orig.shape[1]) <= 1
    ch = min(rendered.shape[0], orig.shape[0])
    cw = min(rendered.shape[1], orig.shape[1])
    mean_diff = float(np.mean(np.abs(rendered[:ch, :cw].astype(np.float32) - orig[:ch, :cw].astype(np.float32))))
    assert mean_diff < 1.5, f"Invisible text leaked visually into rendered PDF (diff={mean_diff})"

    # Verify PDFium text bounding boxes align within 0.3 line heights of OCR boxes
    textpage = page.get_textpage()
    n_chars = textpage.count_chars()
    assert n_chars > 10
    # Check bounding box center of first word ("Sampling" -> chars 0..7)
    # PDFium rect is (left, bottom, right, top) in PDF points; page height in pts is 1000 * (72/150) = 480
    scale = 72.0 / 150.0
    page_h_pt = 1000.0 * scale
    box_pt = textpage.get_charbox(0)  # (l, b, r, t)
    pdf_y_mid_px = (page_h_pt - 0.5 * (box_pt[1] + box_pt[3])) / scale
    ocr_y_mid_px = 0.5 * (120.0 + 164.0)
    line_h = 44.0
    assert abs(pdf_y_mid_px - ocr_y_mid_px) <= 0.35 * line_h

    # Verify Markdown structure, YAML quoting, anchor, and thumb-over-text warning callout
    md = md_path.read_text(encoding="utf-8")
    assert '<a id="p0001"></a>' in md
    assert "[thumb-over-text]" in md
    assert 'title: "Notes: \\"Light\\" & Optics"' in md


def test_reexport_never_invokes_cv_or_ocr(tmp_path: Path, monkeypatch) -> None:
    _create_mini_job(tmp_path)

    # Force CV and OCR entry points to raise if accidentally called during reexport
    import unspine.clean as clean_mod
    import unspine.frames as frames_mod
    import unspine.mesh as mesh_mod
    import unspine.ocr as ocr_mod

    def _boom(*_a, **_k):
        raise AssertionError("CV/OCR must NEVER run during cached reexport!")

    monkeypatch.setattr(frames_mod, "extract_stable_frames", _boom)
    monkeypatch.setattr(mesh_mod, "compute_deterministic_mesh", _boom)
    monkeypatch.setattr(clean_mod, "normalize_illumination", _boom)
    monkeypatch.setattr(ocr_mod, "recognize", _boom)

    updated = reexport_job(tmp_path, title="Updated Title")
    assert updated["title"] == "Updated Title"
    assert (tmp_path / "book.pdf").is_file()
    assert "Updated Title" in (tmp_path / "book.md").read_text(encoding="utf-8")
