"""End-to-end Unspine processing pipeline: frames -> spread -> geometry -> clean -> OCR -> export."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .clean import normalize_illumination, remove_margin_thumbs
from .export import export_books_atomic, export_compare_tiles
from .frames import extract_stable_frames
from .geometry import (
    GeometryResult,
    apply_backward_map,
    build_homography_map,
    estimate_output_size,
    measure_textline_curvature,
    render_mesh_overlay,
    save_map_npz,
    validate_and_clamp_map,
)
from .layout import build_page_blocks, detect_and_crop_figures
from .manifest import SCHEMA_VERSION, save_manifest, sha256_file
from .mesh import compute_deterministic_mesh
from .ocr import mark_occluded_ocr_lines, recognize, resolve_ocr_engine
from .spread import PageCrop, split_spread
from .uvdoc import UVDocSession, load_uvdoc_session


@dataclass
class ProcessOptions:
    mode: str = "auto"  # auto | spread | single
    reading_order: str = "ltr"  # ltr | rtl
    engine: str = "auto"  # auto | uvdoc | mesh
    model_path: Path | None = None
    ocr: str = "auto"  # auto | vision | tesseract | none
    languages: list[str] | None = None
    dpi: int = 300
    page_size: tuple[int, int] | None = None  # (W, H)
    title: str | None = None
    compare: bool = False


class NoStableFramesError(RuntimeError):
    """Raised when no stable book pauses could be extracted from a video."""


class MissingResourceError(RuntimeError):
    """Raised when an explicitly requested model or OCR engine is unavailable."""


def _save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


def _save_gray_png(path: Path, gray: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gray, mode="L").save(path, format="PNG")


def _save_thumb_jpg(path: Path, rgb: np.ndarray, size: tuple[int, int] = (240, 320)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(rgb, mode="RGB")
    im = im.resize(size, Image.Resampling.LANCZOS)
    im.save(path, format="JPEG", quality=88, subsampling=0)


def _run_geometry(
    crop: PageCrop,
    *,
    engine: str,
    uvdoc_session: UVDocSession | None,
    uvdoc_unavailable_reason: str | None,
    requested_size: tuple[int, int] | None,
) -> GeometryResult:
    raw = crop.raw_rgb
    raw_h, raw_w = raw.shape[:2]
    out_w, out_h = estimate_output_size(crop.page_quad_crop, requested_size=requested_size)

    planar_x, planar_y = build_homography_map(crop.page_quad_crop, out_w, out_h)
    planar_ok, _, planar_cx, planar_cy, planar_clamped = validate_and_clamp_map(
        planar_x, planar_y, raw_h, raw_w, max_oob_fraction=1.0
    )
    planar_unwarped = apply_backward_map(raw, planar_cx, planar_cy)
    curv_before = measure_textline_curvature(planar_unwarped)

    fallback_reasons: list[str] = []
    flags: list[str] = []

    def _try_candidate(
        cand_engine: str,
        mx: np.ndarray,
        my: np.ndarray,
        model_sha: str | None = None,
        extra_flags: list[str] | None = None,
    ) -> GeometryResult | None:
        ok, reason, cx, cy, clamped = validate_and_clamp_map(mx, my, raw_h, raw_w)
        if not ok:
            fallback_reasons.append(f"{cand_engine}:{reason}")
            return None
        unwarped = apply_backward_map(raw, cx, cy)
        curv_after = measure_textline_curvature(unwarped)
        # Reject map that worsens measured curvature by > 10% (unless curvature was already tiny <= 0.0025)
        if (
            curv_before is not None
            and curv_after is not None
            and curv_before > 0.0025
            and curv_after > curv_before * 1.10
        ):
            fallback_reasons.append(f"{cand_engine}:curvature-regression({curv_before:.4f}->{curv_after:.4f})")
            return None

        overlay = render_mesh_overlay(
            raw,
            cx,
            cy,
            planar_map_x=planar_cx,
            planar_map_y=planar_cy,
        )
        return GeometryResult(
            engine=cand_engine,
            map_x=cx,
            map_y=cy,
            unwarped_rgb=unwarped,
            mesh_overlay_rgb=overlay,
            curvature_before=curv_before,
            curvature_after=curv_after,
            clamped_count=clamped,
            model_sha256=model_sha,
            fallback_reason="; ".join(fallback_reasons) if fallback_reasons else None,
            flags=list(flags) + (extra_flags or []),
        )

    # 1. UVDoc path when requested or auto with verified model
    if engine in ("auto", "uvdoc"):
        if uvdoc_session is not None:
            try:
                ux, uy = uvdoc_session.predict_map(raw, out_w, out_h)
                res = _try_candidate("uvdoc", ux, uy, model_sha=uvdoc_session.sha256)
                if res is not None:
                    return res
            except Exception as exc:
                fallback_reasons.append(f"uvdoc:runtime-error:{type(exc).__name__}")
        else:
            if engine == "uvdoc":
                raise MissingResourceError(
                    f"UVDoc engine requested but unavailable ({uvdoc_unavailable_reason}). "
                    "Pass --model PATH to a verified grid.onnx or use --engine mesh."
                )
            if uvdoc_unavailable_reason:
                fallback_reasons.append(uvdoc_unavailable_reason)

    # 2. Deterministic OpenCV/SciPy spline mesh path
    if engine in ("auto", "mesh", "uvdoc"):
        mesh_fit = compute_deterministic_mesh(
            raw,
            crop.page_quad_crop,
            side=crop.side,
            out_w=out_w,
            out_h=out_h,
            seam_crop=crop.seam_crop,
        )
        extra = ["mesh-low-confidence"] if mesh_fit.low_confidence else []
        res = _try_candidate("mesh", mesh_fit.map_x, mesh_fit.map_y, extra_flags=extra)
        if res is not None:
            return res

    # 3. Safe planar homography fallback (guaranteed non-folding)
    overlay = render_mesh_overlay(raw, planar_cx, planar_cy)
    return GeometryResult(
        engine="homography",
        map_x=planar_cx,
        map_y=planar_cy,
        unwarped_rgb=planar_unwarped,
        mesh_overlay_rgb=overlay,
        curvature_before=curv_before,
        curvature_after=curv_before,
        clamped_count=planar_clamped,
        model_sha256=None,
        fallback_reason="; ".join(fallback_reasons) if fallback_reasons else "homography-fallback",
        flags=list(flags) + ["homography-fallback"],
    )


def process_video(
    video_path: Path,
    output_dir: Path,
    options: ProcessOptions | None = None,
    *,
    allow_overwrite: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the full Unspine pipeline from video to manifest.json, book.pdf, and book.md."""
    opts = options or ProcessOptions()
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if output_dir.exists() and any(output_dir.iterdir()) and not allow_overwrite:
        raise FileExistsError(f"Output directory already exists and is non-empty: {output_dir}")

    # Validate explicit resources BEFORE heavy work
    uvdoc_session: UVDocSession | None = None
    uvdoc_reason: str | None = None
    if opts.engine == "uvdoc":
        uvdoc_session, uvdoc_reason = load_uvdoc_session(opts.model_path)
        if uvdoc_session is None:
            raise MissingResourceError(
                f"UVDoc engine explicitly requested but model unavailable ({uvdoc_reason})."
            )
    elif opts.engine == "auto":
        uvdoc_session, uvdoc_reason = load_uvdoc_session(opts.model_path)
    elif opts.engine == "mesh":
        uvdoc_session = None
        uvdoc_reason = None
    else:
        raise ValueError(f"Invalid geometry engine: {opts.engine}")

    try:
        resolved_ocr, ocr_guidance = resolve_ocr_engine(opts.ocr)
    except RuntimeError as exc:
        raise MissingResourceError(str(exc)) from exc

    def _emit(stage: str, **payload: Any) -> None:
        if on_event is not None:
            on_event({"stage": stage, **payload})

    # Stage 1: Smart video frame extraction
    _emit("frames", message="Scanning video for stable pauses...")

    def _frame_cb(ts_ms: int, total_ms: int, accepted: int) -> None:
        _emit("frames", timestamp_ms=ts_ms, duration_ms=total_ms, accepted_pauses=accepted)

    video_info, selected_frames = extract_stable_frames(video_path, on_progress=_frame_cb)
    if not selected_frames:
        raise NoStableFramesError(
            "No stable page holds detected in video. Hold each spread still for at least 0.5 seconds."
        )

    # Create output directory cleanly (track if we created it so we can clean on cancel/error)
    created_root = not output_dir.exists()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        video_sha = sha256_file(video_path)
        job_warnings: list[str] = []
        if ocr_guidance:
            job_warnings.append("ocr-unavailable")
        if opts.engine == "auto" and uvdoc_session is None and uvdoc_reason:
            job_warnings.append(f"geometry-fallback:{uvdoc_reason}")

        pages_records: list[dict[str, Any]] = []
        page_counter = 0
        langs = list(opts.languages) if opts.languages else ["en-US"]

        for s_idx, frame in enumerate(selected_frames, start=1):
            spread_id = frame.spread_id
            frame_rel = f"frames/{spread_id}.png"
            _save_rgb_png(output_dir / frame_rel, frame.rgb)

            crops = split_spread(frame.rgb, mode=opts.mode, reading_order=opts.reading_order)
            for crop in crops:
                page_counter += 1
                pid = f"p{page_counter:04d}"
                page_dir = output_dir / "pages" / pid
                page_dir.mkdir(parents=True, exist_ok=True)

                _emit(
                    "page",
                    page_id=pid,
                    page_index=page_counter,
                    spread_index=s_idx,
                    total_spreads=len(selected_frames),
                    timestamp_ms=frame.timestamp_ms,
                )

                # Stage 3: Pure Geometric Unwarping
                geom = _run_geometry(
                    crop,
                    engine=opts.engine,
                    uvdoc_session=uvdoc_session,
                    uvdoc_unavailable_reason=uvdoc_reason,
                    requested_size=opts.page_size,
                )

                # Save raw crop, UV proof mesh, backward map, and geometry-only unwarped image
                raw_rel = f"pages/{pid}/raw.png"
                mesh_rel = f"pages/{pid}/mesh_overlay.png"
                map_rel = f"pages/{pid}/map.npz"
                unwarped_rel = f"pages/{pid}/unwarped.png"

                _save_rgb_png(output_dir / raw_rel, crop.raw_rgb)
                _save_rgb_png(output_dir / mesh_rel, geom.mesh_overlay_rgb)
                save_map_npz(output_dir / map_rel, geom.map_x, geom.map_y)
                _save_rgb_png(output_dir / unwarped_rel, geom.unwarped_rgb)

                # Stage 4a: Illumination normalization (before any thumb fill)
                illum = normalize_illumination(geom.unwarped_rgb)

                # Stage 5: Run OCR ONCE on unfilled normalized page so protected boxes & word coords stay locked
                ocr_res = recognize(illum.normalized_rgb, engine=resolved_ocr, languages=langs)
                ocr_dict = ocr_res.to_dict()

                # Stage 4b: Margin-only thumb cleanup with protected-content checks
                cleaned = remove_margin_thumbs(
                    geom.unwarped_rgb,
                    illum.normalized_rgb,
                    illum.illustration_mask,
                    ocr_dict["lines"],
                )

                retained_word_count = (
                    mark_occluded_ocr_lines(ocr_dict["lines"], cleaned.occlusions)
                    if ocr_res.engine != "none"
                    else None
                )

                clean_rel = f"pages/{pid}/clean.png"
                fill_rel = f"pages/{pid}/fill_mask.png"
                thumb_rel = f"pages/{pid}/thumb.jpg"

                _save_rgb_png(output_dir / clean_rel, cleaned.clean_rgb)
                _save_gray_png(output_dir / fill_rel, cleaned.fill_mask)
                _save_thumb_jpg(output_dir / thumb_rel, cleaned.clean_rgb)

                # Stage 6a: Figure crops & reading-order layout blocks
                figures = detect_and_crop_figures(
                    cleaned.clean_rgb,
                    illum.illustration_mask,
                    ocr_dict["lines"],
                    page_dir / "figures",
                    f"pages/{pid}/figures",
                )
                out_h, out_w = cleaned.clean_rgb.shape[:2]
                blocks = build_page_blocks(
                    ocr_dict["lines"],
                    figures,
                    out_w,
                    out_h,
                    reading_order=opts.reading_order,
                )

                page_flags: list[str] = []
                for fl in frame.flags + crop.flags + geom.flags + illum.flags + ocr_res.flags + cleaned.flags:
                    if fl not in page_flags:
                        page_flags.append(fl)

                raw_h, raw_w = crop.raw_rgb.shape[:2]
                pages_records.append(
                    {
                        "id": pid,
                        "spread_id": spread_id,
                        "side": crop.side,
                        "timestamp_ms": int(frame.timestamp_ms),
                        "crop_xyxy": [int(v) for v in crop.crop_xyxy],
                        "raw_size": [int(raw_w), int(raw_h)],
                        "size": [int(out_w), int(out_h)],
                        "paths": {
                            "frame": frame_rel,
                            "raw": raw_rel,
                            "mesh_overlay": mesh_rel,
                            "map": map_rel,
                            "unwarped": unwarped_rel,
                            "clean": clean_rel,
                            "fill_mask": fill_rel,
                            "thumb": thumb_rel,
                        },
                        "geometry": {
                            "engine": geom.engine,
                            "model_sha256": geom.model_sha256,
                            "clamped_count": int(geom.clamped_count),
                            "fallback_reason": geom.fallback_reason,
                        },
                        "metrics": {
                            "sharpness": frame.sharpness,
                            "curvature_before": geom.curvature_before,
                            "curvature_after": geom.curvature_after,
                            "paper_L_std_before": illum.paper_L_std_before,
                            "paper_L_std_after": illum.paper_L_std_after,
                            "thumb_removed": bool(cleaned.thumb_removed),
                            "ocr_word_count": retained_word_count,
                        },
                        "flags": page_flags,
                        "occlusions": cleaned.occlusions,
                        "review": {"order": page_counter - 1, "deleted": False},
                        "ocr": ocr_dict,
                        "blocks": blocks,
                        "figures": figures,
                    }
                )

                _emit(
                    "page_done",
                    page_id=pid,
                    engine=geom.engine,
                    ocr_word_count=retained_word_count,
                    flags=page_flags,
                )

        title = opts.title or video_path.stem.replace("_", " ").replace("-", " ").title()
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "revision": 0,
            "title": title,
            "source": {
                "filename": video_info.filename,
                "sha256": video_sha,
                "width": int(video_info.width),
                "height": int(video_info.height),
                "fps": round(float(video_info.fps), 3),
                "duration_ms": int(video_info.duration_ms),
            },
            "settings": {
                "mode": opts.mode,
                "reading_order": opts.reading_order,
                "languages": langs,
                "dpi": int(opts.dpi),
            },
            "warnings": job_warnings,
            "pages": pages_records,
            "exports": {"revision": -1, "pdf": None, "markdown": None},
        }

        save_manifest(output_dir, manifest)

        _emit("export", message="Generating searchable PDF and Markdown...")
        manifest = export_books_atomic(output_dir, manifest, title=title, dpi=opts.dpi)

        if opts.compare:
            _emit("compare", message="Writing comparison images...")
            export_compare_tiles(output_dir, manifest)

        _emit("done", manifest=manifest)
        return manifest

    except BaseException:
        if created_root and output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
        raise
