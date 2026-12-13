"""Command-line interface for Unspine (process, ui, reexport, demo)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import click
from rich.console import Console

from . import __version__
from .export import reexport_job
from .pipeline import MissingResourceError, NoStableFramesError, ProcessOptions, process_video


def _parse_page_size(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", raw)
    if not m:
        raise click.BadParameter("Expected WxH integers, e.g. 1440x1920")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 128 or h < 128 or w > 8192 or h > 8192:
        raise click.BadParameter("Page dimensions must be between 128 and 8192 pixels")
    return w, h


def _make_stderr_console() -> Console:
    is_tty = bool(sys.stderr.isatty())
    return Console(stderr=True, force_terminal=is_tty, highlight=is_tty)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="unspine")
def main() -> None:
    """Turn a phone video of flipping book pages into a flat, searchable PDF & Markdown."""


@main.command("process")
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", "output_dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Output job directory (default: ./<stem>.unspine/).")
@click.option("--mode", type=click.Choice(["auto", "spread", "single"], case_sensitive=False), default="auto", show_default=True)
@click.option("--reading-order", type=click.Choice(["ltr", "rtl"], case_sensitive=False), default="ltr", show_default=True)
@click.option("--engine", type=click.Choice(["auto", "uvdoc", "mesh"], case_sensitive=False), default="auto", show_default=True)
@click.option("--model", "model_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="Local verified UVDoc ONNX model path.")
@click.option("--ocr", type=click.Choice(["auto", "vision", "tesseract", "none"], case_sensitive=False), default="auto", show_default=True)
@click.option("--lang", "languages", multiple=True, default=("en-US",), show_default=True, help="BCP-47 OCR language tag (repeat per language).")
@click.option("--dpi", type=int, default=300, show_default=True, help="Target PDF DPI.")
@click.option("--page-size", default=None, help="Optional fixed output size WxH (e.g. 1440x1920).")
@click.option("--title", default=None, help="Book title for PDF metadata and Markdown frontmatter.")
@click.option("--compare", is_flag=True, default=False, help="Also export aligned before/mesh/after PNGs under compare/.")
def cmd_process(
    video: Path,
    output_dir: Path | None,
    mode: str,
    reading_order: str,
    engine: str,
    model_path: Path | None,
    ocr: str,
    languages: tuple[str, ...],
    dpi: int,
    page_size: str | None,
    title: str | None,
    compare: bool,
) -> None:
    """Process a page-flipping video into flattened pages, searchable PDF, and Markdown."""
    err = _make_stderr_console()
    is_tty = bool(sys.stderr.isatty())
    dest = output_dir if output_dir is not None else Path.cwd() / f"{video.stem}.unspine"

    if dpi < 72 or dpi > 1200:
        err.print("[red]Error:[/red] --dpi must be between 72 and 1200")
        sys.exit(2)

    parsed_size = _parse_page_size(page_size)

    if dest.exists() and any(dest.iterdir()):
        err.print(f"[red]Error:[/red] Destination directory already exists and is non-empty: {dest}")
        sys.exit(2)

    opts = ProcessOptions(
        mode=mode.lower(),
        reading_order=reading_order.lower(),
        engine=engine.lower(),
        model_path=model_path,
        ocr=ocr.lower(),
        languages=list(languages),
        dpi=dpi,
        page_size=parsed_size,
        title=title,
        compare=compare,
    )

    last_reported_sec = -1

    def _on_event(ev: dict) -> None:
        nonlocal last_reported_sec
        stage = ev.get("stage")
        if stage == "frames":
            ts = ev.get("timestamp_ms")
            if ts is not None:
                sec = int(ts // 1000)
                if sec != last_reported_sec:
                    last_reported_sec = sec
                    dur = ev.get("duration_ms") or 0
                    acc = ev.get("accepted_pauses") or 0
                    line = f"[frames] t={ts / 1000.0:.1f}s/{dur / 1000.0:.1f}s  pauses={acc}"
                    if is_tty:
                        err.print(f"[cyan]{line}[/cyan]")
                    else:
                        print(line, file=sys.stderr, flush=True)
        elif stage == "page_done":
            pid = ev.get("page_id")
            eng = ev.get("engine")
            wc = ev.get("ocr_word_count")
            flags = ev.get("flags") or []
            wc_str = str(wc) if wc is not None else "n/a"
            fl_str = f"  warnings={','.join(flags)}" if flags else ""
            line = f"[page] {pid}  engine={eng}  words={wc_str}{fl_str}"
            if is_tty:
                style = "yellow" if flags else "green"
                err.print(f"[{style}]{line}[/{style}]")
            else:
                print(line, file=sys.stderr, flush=True)
        elif stage == "export":
            line = "[export] writing book.pdf and book.md"
            if is_tty:
                err.print(f"[bold cyan]{line}[/bold cyan]")
            else:
                print(line, file=sys.stderr, flush=True)

    try:
        manifest = process_video(video, dest, opts, on_event=_on_event)
    except KeyboardInterrupt:
        err.print("Cancelled.")
        sys.exit(130)
    except (FileExistsError, ValueError, click.BadParameter) as exc:
        err.print(f"Error: {exc}")
        sys.exit(2)
    except (NoStableFramesError, FileNotFoundError) as exc:
        err.print(f"Error: {exc}")
        sys.exit(3)
    except MissingResourceError as exc:
        err.print(f"Error: {exc}")
        sys.exit(4)
    except RuntimeError as exc:
        if "Could not open video" in str(exc) or "Could not decode" in str(exc):
            err.print(f"Error: {exc}")
            sys.exit(3)
        err.print(f"Error: {exc}")
        sys.exit(5)
    except Exception as exc:
        err.print(f"Error: {exc}")
        sys.exit(5)

    # Print machine-readable output paths on stdout
    click.echo(f"manifest: {(dest / 'manifest.json').resolve()}")
    click.echo(f"pdf: {(dest / manifest['exports']['pdf']).resolve()}")
    click.echo(f"markdown: {(dest / manifest['exports']['markdown']).resolve()}")


@main.command("reexport")
@click.argument("job_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--title", default=None, help="Override book title.")
@click.option("--dpi", type=int, default=None, help="Override PDF DPI.")
def cmd_reexport(job_dir: Path, title: str | None, dpi: int | None) -> None:
    """Re-export book.pdf and book.md from an existing job manifest without re-running CV or OCR."""
    err = _make_stderr_console()
    if dpi is not None and (dpi < 72 or dpi > 1200):
        err.print("Error: --dpi must be between 72 and 1200")
        sys.exit(2)
    try:
        manifest = reexport_job(job_dir, title=title, dpi=dpi)
    except KeyboardInterrupt:
        sys.exit(130)
    except (FileNotFoundError, ValueError) as exc:
        err.print(f"Error: {exc}")
        sys.exit(2)
    except Exception as exc:
        err.print(f"Error: {exc}")
        sys.exit(5)

    click.echo(f"manifest: {(job_dir / 'manifest.json').resolve()}")
    click.echo(f"pdf: {(job_dir / manifest['exports']['pdf']).resolve()}")
    click.echo(f"markdown: {(job_dir / manifest['exports']['markdown']).resolve()}")


@main.command("ui")
@click.argument("job_dir", required=False, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--port", type=int, default=8765, show_default=True)
@click.option("--demo-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("demo/output"), show_default=True)
@click.option("--no-browser", is_flag=True, default=False, help="Do not automatically open the browser.")
def cmd_ui(job_dir: Path | None, port: int, demo_dir: Path, no_browser: bool) -> None:
    """Launch the local 127.0.0.1 review, compare, and re-export web interface."""
    import threading
    import time
    import webbrowser

    import uvicorn

    from .web import create_app

    err = _make_stderr_console()
    app = create_app(initial_job_dir=job_dir, demo_dir=demo_dir)
    url = f"http://127.0.0.1:{port}/"
    err.print(f"Unspine review UI listening at {url}")

    if not no_browser:
        def _open_later() -> None:
            time.sleep(0.6)
            webbrowser.open(url)

        threading.Thread(target=_open_later, daemon=True).start()

    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    except KeyboardInterrupt:
        sys.exit(130)


@main.command("demo")
@click.option("--dir", "demo_root", type=click.Path(file_okay=False, path_type=Path), default=Path("demo"), show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--video-only", is_flag=True, default=False, help="Generate demo/input/book.mp4 and demo/reference/ without running process.")
@click.option("--engine", type=click.Choice(["auto", "uvdoc", "mesh"], case_sensitive=False), default="auto", show_default=True)
@click.option("--ocr", type=click.Choice(["auto", "vision", "tesseract", "none"], case_sensitive=False), default="auto", show_default=True)
def cmd_demo(demo_root: Path, seed: int, video_only: bool, engine: str, ocr: str) -> None:
    """Generate the reproducible synthetic phone-video demo and optionally process it end-to-end."""
    from .demo import generate_demo_video

    err = _make_stderr_console()
    input_video = demo_root / "input" / "book.mp4"
    output_dir = demo_root / "output"

    if not video_only and output_dir.exists() and any(output_dir.iterdir()):
        err.print(f"Error: Demo output directory already exists and is non-empty: {output_dir}")
        sys.exit(2)
    if video_only and input_video.exists():
        err.print(f"Error: Demo video already exists: {input_video}")
        sys.exit(2)

    try:
        err.print(f"[demo] rendering synthetic 4K book-flipping footage to {input_video} (seed={seed})...")
        generate_demo_video(demo_root, seed=seed)
        click.echo(f"video: {input_video.resolve()}")
        if video_only:
            return

        err.print(f"[demo] running public unspine pipeline -> {output_dir}...")
        opts = ProcessOptions(
            mode="auto",
            reading_order="ltr",
            engine=engine.lower(),
            ocr=ocr.lower(),
            languages=["en-US"],
            dpi=300,
            page_size=(1440, 1920),
            title="Field Notes on Light",
            compare=True,
        )
        manifest = process_video(input_video, output_dir, opts)
        click.echo(f"manifest: {(output_dir / 'manifest.json').resolve()}")
        click.echo(f"pdf: {(output_dir / manifest['exports']['pdf']).resolve()}")
        click.echo(f"markdown: {(output_dir / manifest['exports']['markdown']).resolve()}")
    except KeyboardInterrupt:
        sys.exit(130)
    except (FileExistsError, ValueError) as exc:
        err.print(f"Error: {exc}")
        sys.exit(2)
    except MissingResourceError as exc:
        err.print(f"Error: {exc}")
        sys.exit(4)
    except Exception as exc:
        err.print(f"Error: {exc}")
        sys.exit(5)


if __name__ == "__main__":
    main()
