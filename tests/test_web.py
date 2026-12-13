"""API and transaction tests for the 127.0.0.1 FastAPI review server."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from unspine.export import export_books_atomic
from unspine.manifest import SCHEMA_VERSION, save_manifest, sha256_file
from unspine.web import create_app


def _make_demo_dir(demo_dir: Path) -> dict:
    demo_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    for idx in (1, 2, 3):
        pid = f"p{idx:04d}"
        pdir = demo_dir / "pages" / pid
        pdir.mkdir(parents=True, exist_ok=True)
        for fname in ("raw.png", "mesh_overlay.png", "clean.png"):
            Image.new("RGB", (320, 420), (240 - idx * 10, 236, 228)).save(pdir / fname, format="PNG")
        Image.new("RGB", (120, 160), (240, 236, 228)).save(pdir / "thumb.jpg", format="JPEG")
        pages.append(
            {
                "id": pid,
                "spread_id": "s0001",
                "side": "left" if idx % 2 == 1 else "right",
                "timestamp_ms": idx * 1000,
                "crop_xyxy": [0, 0, 320, 420],
                "raw_size": [320, 420],
                "size": [320, 420],
                "paths": {
                    "raw": f"pages/{pid}/raw.png",
                    "mesh_overlay": f"pages/{pid}/mesh_overlay.png",
                    "clean": f"pages/{pid}/clean.png",
                    "thumb": f"pages/{pid}/thumb.jpg",
                },
                "geometry": {"engine": "mesh", "model_sha256": None, "clamped_count": 0, "fallback_reason": None},
                "metrics": {"sharpness": 300.0, "curvature_before": 0.01, "curvature_after": 0.002, "paper_L_std_before": 4.0, "paper_L_std_after": 1.0, "thumb_removed": False, "ocr_word_count": 2},
                "flags": [],
                "occlusions": [],
                "review": {"order": idx - 1, "deleted": False},
                "ocr": {
                    "engine": "vision",
                    "revision": "test",
                    "languages": ["en-US"],
                    "lines": [{"text": f"Demo page {idx}", "box": [20, 20, 200, 50], "confidence": 0.99, "words": [], "excluded": False}],
                },
                "blocks": [{"kind": "paragraph", "box": [20, 20, 200, 50], "line_indices": [0], "figure_path": None}],
                "figures": [],
            }
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "revision": 0,
        "title": "Demo Review Fixture",
        "source": {"filename": "book.mp4", "sha256": "a" * 64, "width": 1920, "height": 1080, "fps": 30.0, "duration_ms": 3000},
        "settings": {"mode": "auto", "reading_order": "ltr", "languages": ["en-US"], "dpi": 150},
        "warnings": [],
        "pages": pages,
        "exports": {"revision": -1, "pdf": None, "markdown": None},
    }
    save_manifest(demo_dir, manifest)
    return export_books_atomic(demo_dir, manifest)


def test_review_lifecycle_stale_protection_and_immutable_demo(tmp_path: Path, monkeypatch) -> None:
    demo_dir = tmp_path / "demo_out"
    _make_demo_dir(demo_dir)
    orig_manifest_hash = sha256_file(demo_dir / "manifest.json")
    orig_pdf_hash = sha256_file(demo_dir / "book.pdf")

    app = create_app(demo_dir=demo_dir, work_root=tmp_path / "sessions")
    client = TestClient(app)

    # Landing HTML serves cleanly
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "UN<span>SPINE</span>" in r_home.text

    # Open private demo copy
    r_demo = client.post("/api/demo")
    assert r_demo.status_code == 200
    jid = r_demo.json()["job_id"]
    assert r_demo.json()["manifest"]["revision"] == 0

    # Asset serving works & rejects path traversal
    assert client.get(f"/api/jobs/{jid}/files/pages/p0001/clean.png").status_code == 200
    assert client.get(f"/api/jobs/{jid}/files/../manifest.json").status_code in (400, 404)
    assert client.get(f"/api/jobs/{jid}/files/secret.txt").status_code == 404

    # Reorder & delete p0002 -> revision becomes 1
    r_patch = client.patch(
        f"/api/jobs/{jid}/review",
        json={"revision": 0, "order": ["p0003", "p0001", "p0002"], "deleted": ["p0002"]},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["manifest"]["revision"] == 1

    # Stale revision write -> 409
    r_stale = client.patch(
        f"/api/jobs/{jid}/review",
        json={"revision": 0, "order": ["p0001", "p0002", "p0003"], "deleted": []},
    )
    assert r_stale.status_code == 409

    # Foreign/duplicate IDs -> 422
    r_bad = client.patch(
        f"/api/jobs/{jid}/review",
        json={"revision": 1, "order": ["p0001", "p0001", "p0003"], "deleted": []},
    )
    assert r_bad.status_code == 422

    # Stale export download blocked with 409 until re-export!
    assert client.get(f"/api/jobs/{jid}/files/book.pdf").status_code == 409
    assert client.get(f"/api/jobs/{jid}/files/book.md").status_code == 409

    # Re-export must NEVER invoke CV/OCR
    import unspine.ocr as ocr_mod

    monkeypatch.setattr(ocr_mod, "recognize", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no OCR")))
    r_reexp = client.post(f"/api/jobs/{jid}/reexport", json={"revision": 1})
    assert r_reexp.status_code == 200
    assert r_reexp.json()["manifest"]["exports"]["revision"] == 1

    # Now fresh downloads succeed and reflect the new order (p0003 before p0001, p0002 omitted)
    r_md = client.get(f"/api/jobs/{jid}/files/book.md")
    assert r_md.status_code == 200
    md_text = r_md.text
    assert md_text.index('id="p0003"') < md_text.index('id="p0001"')
    assert 'id="p0002"' not in md_text

    # Original demo_dir remains 100% untouched!
    assert sha256_file(demo_dir / "manifest.json") == orig_manifest_hash
    assert sha256_file(demo_dir / "book.pdf") == orig_pdf_hash
