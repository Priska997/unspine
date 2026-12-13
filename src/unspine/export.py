"""Searchable PDF (ReportLab), LLM/Obsidian Markdown export, compare tiles, and zero-CV cached re-export."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas

from .manifest import (
    RevisionConflictError,
    active_ordered_pages,
    atomic_write_text,
    get_font_path,
    load_manifest,
    safe_resolve_under,
    save_manifest,
)

_REGISTERED_FONTS: set[str] = set()


def _ensure_pdf_font() -> tuple[str, float, float]:
    """Register bundled DejaVuSans TrueType font once and return (font_name, ascent, descent)."""
    font_name = "UnspineDejaVuSans"
    if font_name not in _REGISTERED_FONTS:
        font_path = get_font_path("DejaVuSans.ttf")
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
        _REGISTERED_FONTS.add(font_name)
    font = pdfmetrics.getFont(font_name)
    ascent = float(font.face.ascent)
    descent = float(font.face.descent)  # negative in 1000-em units
    return font_name, ascent, descent


def _font_has_glyph(font_name: str, ch: str) -> bool:
    font = pdfmetrics.getFont(font_name)
    try:
        cmap = font.face.charToGlyph
        return ord(ch) in cmap
    except Exception:
        return True


def _filter_pdf_glyphs(font_name: str, text: str) -> tuple[str, int]:
    """Filter characters missing from the PDF TrueType font, returning (safe_text, missing_count)."""
    missing = 0
    chars: list[str] = []
    for ch in text:
        if ch.isspace() or _font_has_glyph(font_name, ch):
            chars.append(ch)
        else:
            missing += 1
    return "".join(chars), missing


def _yaml_quote(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _escape_markdown_text(text: str) -> str:
    """Escape literal HTML/Markdown angle brackets or leading markers from OCR prose without mangling math/punctuation."""
    escaped = text.replace("<", "&lt;").replace(">", "&gt;")
    # Escape leading ATX heading/blockquote/code-fence characters if OCR emitted them inside body prose
    escaped = re.sub(r"^([#>~`])", r"\\\1", escaped)
    return escaped


def render_searchable_pdf(
    job_dir: Path,
    manifest: dict[str, Any],
    dest_pdf: Path,
    *,
    dpi: int | None = None,
) -> dict[str, Any]:
    """Write a full-resolution searchable PDF with aligned invisible Unicode text (render mode 3)."""
    pages = active_ordered_pages(manifest)
    if not pages:
        raise ValueError("Cannot export PDF with zero active (non-deleted) pages.")

    eff_dpi = int(dpi or (manifest.get("settings") or {}).get("dpi") or 300)
    scale = 72.0 / float(eff_dpi)
    font_name, ascent, descent = _ensure_pdf_font()
    em_height = max(1.0, ascent - descent)

    title = str(manifest.get("title") or "Unspine Book")
    dest_pdf.parent.mkdir(parents=True, exist_ok=True)

    c = pdf_canvas.Canvas(str(dest_pdf))
    c.setTitle(title)
    c.setCreator("Unspine 0.1.0")

    missing_glyph_total = 0

    for page in pages:
        clean_rel = (page.get("paths") or {}).get("clean")
        if not clean_rel:
            raise FileNotFoundError(f"Page {page.get('id')} missing clean image path")
        clean_path = safe_resolve_under(job_dir, clean_rel)

        with Image.open(clean_path) as im:
            img_w, img_h = im.size

        page_w_pt = img_w * scale
        page_h_pt = img_h * scale
        c.setPageSize((page_w_pt, page_h_pt))
        # Draw full-resolution clean image without downsampling
        c.drawImage(
            ImageReader(str(clean_path)),
            0.0,
            0.0,
            width=page_w_pt,
            height=page_h_pt,
            preserveAspectRatio=False,
            mask=None,
        )

        ocr = page.get("ocr") or {}
        ocr_lines = ocr.get("lines") or []
        for ln in ocr_lines:
            if ln.get("excluded"):
                continue
            words = ln.get("words") or []
            tokens = words if words else [{"text": ln.get("text", ""), "box": ln.get("box")}]

            for idx_tok, tok in enumerate(tokens):
                raw_txt = str(tok.get("text") or "").strip()
                box = tok.get("box")
                if not raw_txt or not box or len(box) != 4:
                    continue
                x0, y0, x1, y1 = [float(v) for v in box]
                if x1 <= x0 or y1 <= y0:
                    continue

                # Append a trailing space between words on the same line so PDF text extractors separate words cleanly
                draw_txt = raw_txt + (" " if idx_tok < len(tokens) - 1 else "")
                safe_txt, miss = _filter_pdf_glyphs(font_name, draw_txt)
                missing_glyph_total += miss
                if not safe_txt.strip():
                    continue

                font_size = max(1.0, 1000.0 * scale * (y1 - y0) / em_height)
                # Natural width of the visible token (without trailing space inflating horizontal scaling)
                vis_txt = safe_txt.rstrip(" ")
                nat_w = float(pdfmetrics.stringWidth(vis_txt, font_name, font_size))
                if nat_w <= 1e-4:
                    continue

                target_w_pt = scale * (x1 - x0)
                h_scale = max(25.0, min(350.0, 100.0 * target_w_pt / nat_w))
                baseline_y = scale * (img_h - y1) - descent * font_size / 1000.0
                pos_x = scale * x0

                t_obj = c.beginText()
                t_obj.setTextRenderMode(3)  # Invisible, selectable & searchable
                t_obj.setFont(font_name, font_size)
                t_obj.setHorizScale(h_scale)
                t_obj.setTextOrigin(pos_x, baseline_y)
                t_obj.textOut(safe_txt)
                c.drawText(t_obj)

        c.showPage()

    c.save()
    return {
        "page_count": len(pages),
        "missing_glyphs": missing_glyph_total,
    }


def render_book_markdown(
    manifest: dict[str, Any],
    *,
    title_override: str | None = None,
) -> str:
    """Render LLM/Obsidian-ready UTF-8 Markdown from manifest OCR & layout blocks."""
    pages = active_ordered_pages(manifest)
    title = str(title_override or manifest.get("title") or "Unspine Book")
    source_name = str((manifest.get("source") or {}).get("filename") or "unknown")
    settings = manifest.get("settings") or {}
    reading_order = str(settings.get("reading_order") or "ltr")

    # Determine dominant OCR engine across active pages
    engines = [str((p.get("ocr") or {}).get("engine") or "none") for p in pages]
    ocr_engine = next((e for e in engines if e != "none"), "none")

    out: list[str] = [
        "---",
        f"title: {_yaml_quote(title)}",
        f"source: {_yaml_quote(source_name)}",
        f"pages: {len(pages)}",
        f"reading_order: {reading_order}",
        f"ocr: {ocr_engine}",
        "---",
        "",
        f"# {_escape_markdown_text(title)}",
        "",
    ]

    if ocr_engine == "none":
        out.append(
            "> [!note] OCR was disabled or unavailable during processing. "
            "Install `pyobjc-framework-Vision` (macOS) or `unspine[ocr-fallback]` + Tesseract 5 for text extraction."
        )
        out.append("")

    for disp_idx, page in enumerate(pages, start=1):
        pid = str(page["id"])
        out.append(f'<a id="{pid}"></a>')
        out.append(f"## Page {disp_idx}")
        out.append("")

        flags = list(page.get("flags") or [])
        occlusions = list(page.get("occlusions") or [])
        if "thumb-over-text" in flags or occlusions:
            out.append(
                "> [!warning] [thumb-over-text] Retake this page with your hand clear of the print."
            )
            out.append("")

        ocr = page.get("ocr") or {}
        ocr_lines = ocr.get("lines") or []
        blocks = page.get("blocks") or []

        if ocr.get("engine") == "none":
            clean_rel = (page.get("paths") or {}).get("clean")
            if clean_rel:
                out.append(f"![Page {disp_idx}]({clean_rel})")
                out.append("")
            continue

        if not blocks and not ocr_lines:
            out.append("*[No recognized text on this page]*")
            out.append("")
            continue

        fig_counter = 0
        emitted_any = False

        if blocks:
            for blk in blocks:
                kind = blk.get("kind")
                if kind == "figure" and blk.get("figure_path"):
                    fig_counter += 1
                    out.append(f"![Figure {fig_counter}]({blk['figure_path']})")
                    out.append("")
                    emitted_any = True
                    continue

                line_idxs = blk.get("line_indices") or []
                texts: list[str] = []
                for li in line_idxs:
                    if 0 <= li < len(ocr_lines) and not ocr_lines[li].get("excluded"):
                        t = str(ocr_lines[li].get("text") or "").strip()
                        if t:
                            texts.append(t)
                if not texts:
                    continue

                emitted_any = True
                if kind == "heading":
                    joined = " ".join(texts)
                    out.append(f"### {_escape_markdown_text(joined)}")
                    out.append("")
                elif kind == "equation":
                    joined = " ".join(texts)
                    out.append(f"`{joined}`")
                    out.append("")
                elif kind == "list":
                    for t in texts:
                        out.append(_escape_markdown_text(t))
                    out.append("")
                elif kind == "caption":
                    joined = " ".join(texts)
                    out.append(f"*{_escape_markdown_text(joined)}*")
                    out.append("")
                else:
                    # Reflow paragraph lines preserving uncertain hyphens and punctuation
                    joined = " ".join(texts)
                    out.append(_escape_markdown_text(joined))
                    out.append("")
        else:
            for ln in ocr_lines:
                if ln.get("excluded"):
                    continue
                t = str(ln.get("text") or "").strip()
                if t:
                    out.append(_escape_markdown_text(t))
                    emitted_any = True
            if emitted_any:
                out.append("")

        if not emitted_any:
            out.append("*[No retained text on this page]*")
            out.append("")

    return "\n".join(out).rstrip() + "\n"


def export_compare_tiles(job_dir: Path, manifest: dict[str, Any]) -> None:
    """Write compare/<id>/{before,mesh,after}.png from saved page files for trailer/review use."""
    import numpy as np

    from .geometry import letterbox_contain

    for page in manifest.get("pages") or []:
        pid = str(page["id"])
        paths = page.get("paths") or {}
        raw_rel = paths.get("raw")
        mesh_rel = paths.get("mesh_overlay")
        clean_rel = paths.get("clean")
        if not (raw_rel and mesh_rel and clean_rel):
            continue

        raw_img = np.asarray(Image.open(safe_resolve_under(job_dir, raw_rel)).convert("RGB"))
        mesh_img = np.asarray(Image.open(safe_resolve_under(job_dir, mesh_rel)).convert("RGB"))
        clean_path = safe_resolve_under(job_dir, clean_rel)
        with Image.open(clean_path) as cim:
            target_w, target_h = cim.size

        comp_dir = job_dir / "compare" / pid
        comp_dir.mkdir(parents=True, exist_ok=True)

        before = letterbox_contain(raw_img, target_w, target_h, bg_rgb=(16, 19, 22))
        mesh = letterbox_contain(mesh_img, target_w, target_h, bg_rgb=(16, 19, 22))

        Image.fromarray(before, mode="RGB").save(comp_dir / "before.png", format="PNG")
        Image.fromarray(mesh, mode="RGB").save(comp_dir / "mesh.png", format="PNG")
        shutil.copyfile(clean_path, comp_dir / "after.png")


def export_books_atomic(
    job_dir: Path,
    manifest: dict[str, Any],
    *,
    title: str | None = None,
    dpi: int | None = None,
) -> dict[str, Any]:
    """Stage book.pdf and book.md, validate both, atomically swap onto destination, and publish export revision.

    Never imports or initializes CV or OCR modules.
    """
    active = active_ordered_pages(manifest)
    if not active:
        raise ValueError("Cannot export: all pages are deleted.")

    updated = json.loads(json.dumps(manifest))
    if title is not None:
        updated["title"] = str(title)
    if dpi is not None:
        updated.setdefault("settings", {})["dpi"] = int(dpi)

    eff_dpi = int((updated.get("settings") or {}).get("dpi") or 300)
    eff_title = str(updated.get("title") or "Unspine Book")

    pdf_dest = job_dir / "book.pdf"
    md_dest = job_dir / "book.md"

    fd_pdf, tmp_pdf_s = tempfile.mkstemp(dir=str(job_dir), prefix=".book.pdf.", suffix=".tmp")
    os.close(fd_pdf)
    tmp_pdf = Path(tmp_pdf_s)

    fd_md, tmp_md_s = tempfile.mkstemp(dir=str(job_dir), prefix=".book.md.", suffix=".tmp")
    os.close(fd_md)
    tmp_md = Path(tmp_md_s)

    bak_pdf = job_dir / ".book.pdf.bak"
    bak_md = job_dir / ".book.md.bak"

    try:
        pdf_meta = render_searchable_pdf(job_dir, updated, tmp_pdf, dpi=eff_dpi)
        if not tmp_pdf.is_file() or tmp_pdf.stat().st_size < 100:
            raise RuntimeError("Staged PDF failed sanity check.")

        md_text = render_book_markdown(updated, title_override=eff_title)
        atomic_write_text(tmp_md, md_text)

        if pdf_meta["missing_glyphs"] > 0:
            warn_msg = f"pdf-missing-glyphs:{pdf_meta['missing_glyphs']}"
            warnings = updated.setdefault("warnings", [])
            if warn_msg not in warnings:
                warnings.append(warn_msg)

        # Backup existing files on same filesystem for rollback safety
        had_pdf = pdf_dest.is_file()
        had_md = md_dest.is_file()
        if had_pdf:
            shutil.copy2(pdf_dest, bak_pdf)
        if had_md:
            shutil.copy2(md_dest, bak_md)

        try:
            os.replace(tmp_pdf, pdf_dest)
            os.replace(tmp_md, md_dest)
        except BaseException:
            if had_pdf and bak_pdf.is_file():
                os.replace(bak_pdf, pdf_dest)
            if had_md and bak_md.is_file():
                os.replace(bak_md, md_dest)
            raise
        finally:
            bak_pdf.unlink(missing_ok=True)
            bak_md.unlink(missing_ok=True)

        updated["exports"] = {
            "revision": int(updated.get("revision", 0)),
            "pdf": "book.pdf",
            "markdown": "book.md",
        }
        save_manifest(job_dir, updated)
        return updated
    except BaseException:
        tmp_pdf.unlink(missing_ok=True)
        tmp_md.unlink(missing_ok=True)
        raise


def reexport_job(
    job_dir: Path,
    *,
    expected_revision: int | None = None,
    title: str | None = None,
    dpi: int | None = None,
) -> dict[str, Any]:
    """Re-export book.pdf and book.md solely from manifest.json and saved page assets (zero CV/OCR)."""
    manifest = load_manifest(job_dir)
    current_rev = int(manifest.get("revision", 0))
    if expected_revision is not None and expected_revision != current_rev:
        raise RevisionConflictError(
            f"Stale revision for re-export: expected {expected_revision}, current is {current_rev}"
        )
    return export_books_atomic(job_dir, manifest, title=title, dpi=dpi)
