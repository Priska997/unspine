---
name: unspine
description: Turn a local phone video of flipping book pages into a flat, shadow-free, searchable PDF and LLM-ready Markdown using Unspine (100% offline, geometric unwarping, zero generative AI).
---

# Unspine Agent Skill

Use this skill whenever the user wants to scan, digitize, dewarp, or extract text/Markdown/PDF from a phone video of book pages or printed documents.

## Core Principles

1. **Zero hallucination / zero invented text**: Unspine flattens curved pages purely via geometric backward-mapping coordinates (`cv2.remap`). Never rewrite, guess, or "fill in" missing words on occluded pages.
2. **100% offline**: Unspine never downloads models, never calls remote APIs, and runs entirely on the local machine.
3. **Retake on occlusion**: If `manifest.json` flags any page with `thumb-over-text`, explicitly tell the user which page ID/number needs a retake with their hand clear of the print.

## Workflow

### 1. Run the CLI on the user's video

```bash
uv run unspine process "/path/to/video.mp4" \
  -o "/path/to/output.unspine" \
  --mode auto \
  --reading-order ltr \
  --title "Book Title"
```

Useful flags:
- `--mode auto|spread|single`: Use `single` for one-page-per-frame videos, `spread` to force two-page splitting, or `auto` (default).
- `--reading-order ltr|rtl`: Use `rtl` for right-to-left books (Japanese, Arabic, manga). Never mirrors pixels—only acquisition order.
- `--lang TAG`: Repeat per language, e.g. `--lang en-US --lang zh-Hans`.
- `--engine auto|uvdoc|mesh`: `auto` uses a verified local UVDoc ONNX model if present, otherwise falls back to the deterministic OpenCV/SciPy spline mesh engine (`mesh`).
- `--ocr auto|vision|tesseract|none`: macOS uses Apple Vision (`VNRecognizeTextRequest`) automatically with zero downloads. Non-macOS uses `pytesseract` if installed (`unspine[ocr-fallback]` + Tesseract 5).
- `--compare`: Also generate aligned `compare/pXXXX/{before,mesh,after}.png` images.

### 2. Inspect `manifest.json` before reporting back

Read `<output_dir>/manifest.json` and check:
- Top-level `warnings[]` (e.g. `ocr-unavailable`, `geometry-fallback:...`).
- Per-page `flags[]` and `occlusions[]`:
  - **`thumb-over-text`**: A finger or hand overlapped printed text or a figure. Unspine intentionally left those pixels untouched and excluded overlapping OCR lines from export. Report the exact page number(s) and ask the user to retake those pages with their hand clear of the print.
  - **`low-sharpness`**: Laplacian sharpness fell below threshold; suggest reviewing that page in `unspine ui`.
  - **`boundary-uncertain`**: Weak book/desk contrast; suggest filming on a darker contrasting desk.
- Per-page `metrics`: `curvature_before` → `curvature_after`, `paper_L_std_before` → `paper_L_std_after`, `thumb_removed`, `ocr_word_count`.

### 3. Return concrete local paths

Always report:
- Searchable PDF: `<output_dir>/book.pdf`
- LLM / Obsidian Markdown: `<output_dir>/book.md`
- Job manifest & UV proof overlays: `<output_dir>/manifest.json`, `<output_dir>/pages/<id>/mesh_overlay.png`

### 4. Interactive visual review or fast re-export (optional)

If the user wants to visually compare before/after, toggle the UV backward-mapping grid proof, delete bad frames, or reorder pages:

```bash
uv run unspine ui "/path/to/output.unspine"
```

After review edits (or to update title/DPI without re-running CV or OCR):

```bash
uv run unspine reexport "/path/to/output.unspine" --title "Corrected Title"
```

## Exit Codes

- `0`: Success (including runs with per-page warnings that need review).
- `2`: Invalid arguments or non-empty destination directory (Unspine refuses to overwrite existing jobs).
- `3`: Video decode error or no stable holds detected (advise holding each spread still for >= 0.5 s).
- `4`: Explicitly requested local resource (`--engine uvdoc` or `--ocr vision|tesseract`) is unavailable.
- `5`: Processing or export failure.
