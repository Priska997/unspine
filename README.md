# Unspine

**Turn a video of flipping book pages into a searchable PDF and illustrated Markdown.** Unspine picks a sharp frame between turns, separates the pages and straightens curved text on your computer.

English | [简体中文](README.zh-CN.md) · [Quickstart](#quickstart) · [MIT license](LICENSE)

[Download the six-page sample for v0.1.0 (ZIP, 20.5 MiB)](https://github.com/Priska997/unspine/releases/download/v0.1.0/Unspine-Field-Notes-on-Light.zip). Extract the whole folder. Search for `visible spectrum` in `book.pdf` on page 4, then open `book.md` in a Markdown viewer and find the same color chart. Keep `pages/` next to `book.md` so all six figures load.

The [video](demo/launch.mp4) and sample use *Field Notes on Light*, a synthetic book rendered as a 15-second 4K clip.

![Unspine straightens the synthetic pages and exports PDF and Markdown](demo/launch.gif)

## Quickstart

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. This checkout uses Python 3.12 (supported versions 3.11–3.13). The first `uv run` installs Python if needed and downloads the project dependencies.

**Generating the demo** requires [FFmpeg](https://ffmpeg.org/download.html) with the `libx264` encoder on your PATH. On macOS with Homebrew, run `brew install ffmpeg`. Processing an existing video uses OpenCV and does not need the FFmpeg command.

macOS uses Apple Vision for OCR. On Linux or Windows, install Tesseract 5 with English language data (`eng`) and put `tesseract` on your PATH. Use `uv run --extra ocr-fallback unspine` in place of `uv run unspine` below. Without an OCR engine the PDF contains page images only.

### Generate the sample and open the review screen

```bash
git clone https://github.com/Priska997/unspine.git
cd unspine
uv run unspine demo --engine mesh
uv run unspine ui
```

Wait for the demo to finish. Click **Open Demo** at [127.0.0.1:8765](http://127.0.0.1:8765/) to review a private copy. Drag the divider on page 4 and press **M** to inspect the mesh. Press **R** to center the divider.

The demo writes the video to `demo/input/book.mp4` and the books to `demo/output/`. Run only `uv run unspine ui` next time. The generator refuses to overwrite an existing output directory with files in it. The downloadable ZIP contains the books and figures. The interactive review also needs the locally generated frames and maps.

### Process your own video

Film from above against a contrasting desk. Keep all four corners in view, hold the book still for at least half a second after each turn and keep fingers clear of the print.

```bash
uv run unspine process book.mp4 -o my-book --title "Field Notes"
uv run unspine ui my-book
```

Use a new or empty output directory. In the review screen you can check OCR text, reorder pages, remove a page or undo a removal. **Re-export** updates the books from the saved pages without repeating OCR. For illustrated Markdown, copy `my-book/book.md` together with `my-book/pages/`. The Markdown download button saves only the text file.

You can also change the title or print resolution from the command line.

```bash
uv run unspine reexport my-book --title "Revised edition" --dpi 300
```

| Option for `process` | When to use it |
| --- | --- |
| `--mode auto\|spread\|single` | Detect spreads automatically, force a split or keep one page per frame. |
| `--reading-order rtl` | Read the right page first without mirroring it. The default is `ltr`. |
| `--engine auto\|uvdoc\|mesh` | Use `mesh` to reproduce the demo. For UVDoc, supply a trusted local ONNX model with `--model PATH`. No weights ship with this release. |
| `--ocr auto\|vision\|tesseract\|none` | Select the OCR engine or disable it. Repeat `--lang` for multiple languages, e.g. `--lang en-US --lang zh-Hans`. |
| `--compare` | Save aligned before, mesh and after images under `compare/`. |

See [SKILL.md](SKILL.md) for the Codex and Claude Code workflow.

## How pages are straightened

Unspine tracks motion to find pauses, picks a sharp frame and traces the gutter. It saves the source coordinates for each flattened page in `pages/<id>/map.npz`. OpenCV applies that map to the original crop with `cv2.remap`. Lighting correction and margin cleanup happen afterward.

![Page 4 of the synthetic book before straightening, with the sampling grid and after cleanup](docs/proof-p0004.jpg)

On page 2, the simulated thumb sits in the blank outer margin. Unspine estimates the surrounding paper color to fill that area. When it detects a finger over print or a figure, it flags `thumb-over-text` and excludes overlapping OCR lines. Retake that page with the print visible.

![Synthetic page 2 before and after margin cleanup](docs/thumb-p0002.jpg)

OCR can misread equations and captions. Compare the caption on page 1 of the sample with the page image before quoting it. Glare, tight bindings and motion blur can also affect results.

## Development and tests

Run the fast tests and lint checks from the repository root.

```bash
uv run --extra dev pytest -m "not e2e"
uv run --extra dev ruff check src tests scripts
```

The full suite checks six PDF search phrases and replays the saved geometry maps. A fresh clone has no generated files, so pytest skips that check until you generate the demo. On macOS with Vision and FFmpeg, run the following from a fresh checkout. Skip the first command if you already generated the demo above.

```bash
uv run unspine demo --engine mesh
uv run --extra dev pytest -rs
```

For the per-page report, run `uv run --extra dev python scripts/verify_demo.py`. The [design notes](PLAN.md) list targets for synthetic and real footage separately. The included demo checks the synthetic case.

## License

Unspine uses the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY.md) for bundled DejaVu fonts and the optional UVDoc converter.
