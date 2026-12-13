"""Loopback-only FastAPI backend for Unspine local review, compare, and zero-CV re-export."""

from __future__ import annotations

import mimetypes
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import __version__
from .export import reexport_job
from .manifest import (
    RevisionConflictError,
    active_ordered_pages,
    apply_review_update,
    collect_allowlisted_files,
    load_manifest,
    safe_resolve_under,
    save_manifest,
)
from .pipeline import ProcessOptions, process_video

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"
_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}


class ReviewUpdateRequest(BaseModel):
    revision: int
    order: list[str]
    deleted: list[str]


class ReexportRequest(BaseModel):
    revision: int
    title: str | None = None
    dpi: int | None = None


@dataclass
class JobState:
    job_id: str
    job_dir: Path
    shared_asset_root: Path | None = None  # immutable read-only source for private demo review copies
    status: str = "ready"  # "queued" | "processing" | "ready" | "error"
    stage: str = "done"
    progress: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _check_loopback_request(request: Request) -> None:
    host_header = request.headers.get("host", "")
    hostname = host_header.split(":")[0].strip("[]").lower() if host_header else ""
    if hostname and hostname not in _ALLOWED_HOSTS:
        raise HTTPException(status_code=403, detail="Only loopback Host headers are allowed.")

    if request.method in ("POST", "PATCH", "PUT", "DELETE"):
        origin = request.headers.get("origin")
        if origin:
            parsed = urlparse(origin)
            orig_host = (parsed.hostname or "").lower()
            if orig_host not in _ALLOWED_HOSTS:
                raise HTTPException(status_code=403, detail="Cross-origin write requests are forbidden.")


def create_app(
    *,
    initial_job_dir: Path | None = None,
    demo_dir: Path | None = None,
    work_root: Path | None = None,
) -> FastAPI:
    """Create the single-worker loopback FastAPI app for local review and re-export."""
    app = FastAPI(title="Unspine Review", version=__version__, docs_url=None, redoc_url=None)

    session_root = Path(work_root) if work_root is not None else Path(tempfile.mkdtemp(prefix="unspine-ui-"))
    session_root.mkdir(parents=True, exist_ok=True)

    resolved_demo = Path(demo_dir).resolve() if demo_dir is not None else (Path.cwd() / "demo" / "output").resolve()

    jobs: dict[str, JobState] = {}
    global_lock = threading.Lock()
    active_job_id: list[str | None] = [None]
    initial_id: list[str | None] = [None]

    if initial_job_dir is not None:
        jdir = Path(initial_job_dir).resolve()
        if not (jdir / "manifest.json").is_file():
            raise FileNotFoundError(f"No manifest.json found in {jdir}")
        jid = "initial"
        jobs[jid] = JobState(job_id=jid, job_dir=jdir, status="ready", stage="done")
        initial_id[0] = jid

    @app.middleware("http")
    async def loopback_guard(request: Request, call_next):
        try:
            _check_loopback_request(request)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        if not _INDEX_HTML_PATH.is_file():
            raise HTTPException(status_code=500, detail="Packaged index.html is missing.")
        return HTMLResponse(content=_INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        demo_ready = (resolved_demo / "manifest.json").is_file()
        return {
            "version": __version__,
            "initial_job_id": initial_id[0],
            "demo_available": demo_ready,
            "busy": active_job_id[0] is not None,
        }

    @app.post("/api/demo")
    def open_demo() -> dict[str, Any]:
        if not (resolved_demo / "manifest.json").is_file():
            raise HTTPException(
                status_code=404,
                detail="Built-in demo output is not present. Run `uv run unspine demo` first.",
            )
        jid = f"demo-{uuid.uuid4().hex[:10]}"
        copy_dir = session_root / jid
        copy_dir.mkdir(parents=True, exist_ok=True)

        # Private copy of mutable files ONLY (manifest, book.pdf, book.md);
        # page/frame/figure images are read immutably from resolved_demo so trailer inputs NEVER mutate.
        manifest = load_manifest(resolved_demo)
        save_manifest(copy_dir, manifest)
        for fname in ("book.pdf", "book.md"):
            src = resolved_demo / fname
            if src.is_file():
                shutil.copy2(src, copy_dir / fname)

        state = JobState(
            job_id=jid,
            job_dir=copy_dir,
            shared_asset_root=resolved_demo,
            status="ready",
            stage="done",
            warnings=list(manifest.get("warnings") or []),
        )
        with global_lock:
            jobs[jid] = state

        return {
            "job_id": jid,
            "status": "ready",
            "output_dir": str(copy_dir),
            "manifest": manifest,
        }

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        file: UploadFile = File(...),
        mode: str = Form("auto"),
        reading_order: str = Form("ltr"),
        engine: str = Form("auto"),
        ocr: str = Form("auto"),
        title: str = Form(""),
    ) -> JSONResponse:
        if mode not in ("auto", "spread", "single"):
            raise HTTPException(status_code=422, detail=f"Invalid mode: {mode}")
        if reading_order not in ("ltr", "rtl"):
            raise HTTPException(status_code=422, detail=f"Invalid reading_order: {reading_order}")
        if engine not in ("auto", "uvdoc", "mesh"):
            raise HTTPException(status_code=422, detail=f"Invalid engine: {engine}")
        if ocr not in ("auto", "vision", "tesseract", "none"):
            raise HTTPException(status_code=422, detail=f"Invalid ocr: {ocr}")

        with global_lock:
            if active_job_id[0] is not None:
                raise HTTPException(
                    status_code=409,
                    detail=f"Another video job ({active_job_id[0]}) is currently processing.",
                )
            jid = f"job-{uuid.uuid4().hex[:10]}"
            active_job_id[0] = jid

        orig_name = Path(file.filename or "upload.mp4").name
        suffix = Path(orig_name).suffix.lower() or ".mp4"
        if suffix not in (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"):
            with global_lock:
                active_job_id[0] = None
            raise HTTPException(status_code=422, detail=f"Unsupported video extension: {suffix}")

        tmp_upload_dir = session_root / f".upload-{jid}"
        tmp_upload_dir.mkdir(parents=True, exist_ok=True)
        upload_path = tmp_upload_dir / orig_name

        # Stream multipart upload to disk in 1 MB chunks
        total_bytes = 0
        try:
            with upload_path.open("wb") as out_f:
                while True:
                    chunk = await file.read(1 << 20)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    out_f.write(chunk)
        except Exception as exc:
            shutil.rmtree(tmp_upload_dir, ignore_errors=True)
            with global_lock:
                active_job_id[0] = None
            raise HTTPException(status_code=400, detail=f"Failed to receive upload: {exc}") from exc

        if total_bytes < 128:
            shutil.rmtree(tmp_upload_dir, ignore_errors=True)
            with global_lock:
                active_job_id[0] = None
            raise HTTPException(status_code=422, detail="Uploaded file is empty or too small to be a video.")

        out_dir = session_root / jid
        state = JobState(
            job_id=jid,
            job_dir=out_dir,
            status="processing",
            stage="frames",
            progress={"message": "Queued for frame extraction..."},
        )
        with global_lock:
            jobs[jid] = state

        opts = ProcessOptions(
            mode=mode,
            reading_order=reading_order,
            engine=engine,
            ocr=ocr,
            title=title.strip() or None,
        )

        def _worker() -> None:
            try:
                def _on_event(ev: dict[str, Any]) -> None:
                    with state.lock:
                        state.stage = str(ev.get("stage", state.stage))
                        state.progress = {k: v for k, v in ev.items() if k != "manifest"}

                manifest = process_video(upload_path, out_dir, opts, on_event=_on_event)
                with state.lock:
                    state.status = "ready"
                    state.stage = "done"
                    state.warnings = list(manifest.get("warnings") or [])
            except Exception as exc:
                with state.lock:
                    state.status = "error"
                    state.stage = "error"
                    state.error = str(exc)
            finally:
                shutil.rmtree(tmp_upload_dir, ignore_errors=True)
                with global_lock:
                    if active_job_id[0] == jid:
                        active_job_id[0] = None

        threading.Thread(target=_worker, daemon=True).start()

        return JSONResponse(
            status_code=202,
            content={
                "job_id": jid,
                "status": "processing",
                "output_dir": str(out_dir),
            },
        )

    def _get_job_or_404(job_id: str) -> JobState:
        with global_lock:
            state = jobs.get(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Unknown job ID: {job_id}")
        return state

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        state = _get_job_or_404(job_id)
        with state.lock:
            payload: dict[str, Any] = {
                "job_id": state.job_id,
                "status": state.status,
                "stage": state.stage,
                "progress": dict(state.progress),
                "warnings": list(state.warnings),
                "error": state.error,
                "output_dir": str(state.job_dir),
                "manifest": None,
            }
            if state.status == "ready":
                payload["manifest"] = load_manifest(state.job_dir)
        return payload

    @app.get("/api/jobs/{job_id}/files/{rel_path:path}")
    def get_job_file(job_id: str, rel_path: str) -> FileResponse:
        state = _get_job_or_404(job_id)
        with state.lock:
            if state.status != "ready":
                raise HTTPException(status_code=409, detail="Job is not ready yet.")
            manifest = load_manifest(state.job_dir)

        allowed = collect_allowlisted_files(manifest)
        if rel_path not in allowed:
            raise HTTPException(status_code=404, detail="File not allowlisted in manifest.")

        # Block downloading stale derived book exports until re-export
        exports = manifest.get("exports") or {}
        if rel_path in (exports.get("pdf"), exports.get("markdown")):
            if int(exports.get("revision", -1)) != int(manifest.get("revision", 0)):
                raise HTTPException(
                    status_code=409,
                    detail="Exports are stale after review edits. Re-export before downloading.",
                )

        # Look up in job_dir first; fall back to immutable shared_asset_root ONLY for non-export read-only assets
        try:
            target = safe_resolve_under(state.job_dir, rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not target.is_file() and state.shared_asset_root is not None:
            if rel_path not in ("manifest.json", "book.pdf", "book.md"):
                try:
                    shared_target = safe_resolve_under(state.shared_asset_root, rel_path)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                if shared_target.is_file():
                    target = shared_target

        if not target.is_file():
            raise HTTPException(status_code=404, detail="Asset file missing on disk.")

        media_type, _ = mimetypes.guess_type(str(target))
        headers = {"Cache-Control": "no-store"}
        if rel_path in ("book.pdf", "book.md"):
            headers["Content-Disposition"] = f'attachment; filename="{target.name}"'
        return FileResponse(str(target), media_type=media_type or "application/octet-stream", headers=headers)

    @app.patch("/api/jobs/{job_id}/review")
    def patch_review(job_id: str, body: ReviewUpdateRequest) -> dict[str, Any]:
        state = _get_job_or_404(job_id)
        with state.lock:
            if state.status != "ready":
                raise HTTPException(status_code=409, detail="Job is not ready for review edits.")
            manifest = load_manifest(state.job_dir)
            try:
                updated = apply_review_update(
                    manifest,
                    expected_revision=body.revision,
                    order_ids=body.order,
                    deleted_ids=body.deleted,
                )
            except RevisionConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            save_manifest(state.job_dir, updated)
        return {"job_id": job_id, "manifest": updated}

    @app.post("/api/jobs/{job_id}/reexport")
    def post_reexport(job_id: str, body: ReexportRequest) -> dict[str, Any]:
        state = _get_job_or_404(job_id)
        with state.lock:
            if state.status != "ready":
                raise HTTPException(status_code=409, detail="Job is not ready for re-export.")
            manifest = load_manifest(state.job_dir)
            if not active_ordered_pages(manifest):
                raise HTTPException(status_code=422, detail="Cannot re-export with zero active pages.")

            # If this is a private demo review copy, ensure clean images resolve for ReportLab via read-only link
            # without mutating shared_asset_root
            if state.shared_asset_root is not None:
                pages_link = state.job_dir / "pages"
                if not pages_link.exists():
                    src_pages = state.shared_asset_root / "pages"
                    if src_pages.is_dir():
                        # Copy only clean image paths? Even safer & avoids symlink escape check in safe_resolve_under:
                        # Copy clean.png files lazily on first reexport inside private job_dir (zero mutation to demo/output!).
                        for page in manifest.get("pages") or []:
                            clean_rel = (page.get("paths") or {}).get("clean")
                            if clean_rel:
                                dst_clean = state.job_dir / clean_rel
                                if not dst_clean.is_file():
                                    src_clean = safe_resolve_under(state.shared_asset_root, clean_rel)
                                    dst_clean.parent.mkdir(parents=True, exist_ok=True)
                                    shutil.copy2(src_clean, dst_clean)

            try:
                updated = reexport_job(
                    state.job_dir,
                    expected_revision=body.revision,
                    title=body.title,
                    dpi=body.dpi,
                )
            except RevisionConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "manifest": updated,
            "downloads": {
                "pdf": f"/api/jobs/{job_id}/files/{updated['exports']['pdf']}",
                "markdown": f"/api/jobs/{job_id}/files/{updated['exports']['markdown']}",
            },
        }

    return app
