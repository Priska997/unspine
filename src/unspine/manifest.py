"""Manifest schema, atomic persistence, path safety, and packaged asset helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
UVDOC_DIR = ASSETS_DIR / "uvdoc"


def get_font_path(filename: str) -> Path:
    path = FONTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Bundled font missing: {path}")
    return path


def get_bundled_uvdoc_model() -> tuple[Path | None, dict[str, Any] | None]:
    model_path = UVDOC_DIR / "grid.onnx"
    prov_path = UVDOC_DIR / "provenance.json"
    if not model_path.is_file():
        return None, None
    prov: dict[str, Any] | None = None
    if prov_path.is_file():
        try:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
        except Exception:
            prov = None
    return model_path, prov


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n"
    atomic_write_text(path, encoded)


def load_manifest(job_dir: Path) -> dict[str, Any]:
    manifest_path = job_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported or invalid manifest in {manifest_path}")
    return data


def save_manifest(job_dir: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = job_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def safe_resolve_under(root: Path, rel_path: str) -> Path:
    """Resolve a POSIX relative path strictly beneath root, rejecting traversal and escaping symlinks."""
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"Invalid relative path: {rel_path!r}")
    parts = Path(rel_path).parts
    if any(p in ("..", "") for p in parts):
        raise ValueError(f"Path traversal rejected: {rel_path!r}")
    root_real = root.resolve()
    candidate = (root_real / rel_path).resolve()
    try:
        candidate.relative_to(root_real)
    except ValueError as exc:
        raise ValueError(f"Path escapes root: {rel_path!r}") from exc
    return candidate


def collect_allowlisted_files(manifest: dict[str, Any]) -> set[str]:
    """Return every relative POSIX file path explicitly listed in a manifest."""
    allowed: set[str] = {"manifest.json"}
    exports = manifest.get("exports") or {}
    for key in ("pdf", "markdown"):
        val = exports.get(key)
        if isinstance(val, str) and val:
            allowed.add(val)
    for page in manifest.get("pages") or []:
        paths = page.get("paths") or {}
        for val in paths.values():
            if isinstance(val, str) and val:
                allowed.add(val)
        for fig in page.get("figures") or []:
            fp = fig.get("path")
            if isinstance(fp, str) and fp:
                allowed.add(fp)
    return allowed


def active_ordered_pages(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return non-deleted pages sorted by review.order."""
    pages = list(manifest.get("pages") or [])
    pages.sort(key=lambda p: int((p.get("review") or {}).get("order", 0)))
    return [p for p in pages if not bool((p.get("review") or {}).get("deleted", False))]


def apply_review_update(
    manifest: dict[str, Any],
    *,
    expected_revision: int,
    order_ids: list[str],
    deleted_ids: list[str],
) -> dict[str, Any]:
    """Validate and apply an atomic review revision update.

    Raises:
        KeyError: stale revision (HTTP 409 semantics via custom exception below)
        ValueError: invalid/missing/duplicate/foreign page IDs (HTTP 422 semantics)
    """
    current_rev = int(manifest.get("revision", 0))
    if expected_revision != current_rev:
        raise RevisionConflictError(
            f"Stale revision: expected {expected_revision}, current is {current_rev}"
        )

    pages = list(manifest.get("pages") or [])
    by_id = {str(p["id"]): p for p in pages}
    expected_ids = set(by_id.keys())

    if len(order_ids) != len(set(order_ids)):
        raise ValueError("Duplicate page IDs in order list")
    if set(order_ids) != expected_ids:
        missing = expected_ids - set(order_ids)
        foreign = set(order_ids) - expected_ids
        raise ValueError(f"Order ID mismatch (missing={sorted(missing)}, foreign={sorted(foreign)})")

    deleted_set = set(deleted_ids)
    foreign_del = deleted_set - expected_ids
    if foreign_del:
        raise ValueError(f"Foreign page IDs in deleted list: {sorted(foreign_del)}")

    new_pages: list[dict[str, Any]] = []
    for idx, pid in enumerate(order_ids):
        page_copy = json.loads(json.dumps(by_id[pid]))
        page_copy["review"] = {"order": idx, "deleted": pid in deleted_set}
        new_pages.append(page_copy)

    updated = json.loads(json.dumps(manifest))
    updated["pages"] = new_pages
    updated["revision"] = current_rev + 1
    return updated


class RevisionConflictError(RuntimeError):
    """Raised when a review or reexport request uses a stale manifest revision."""
