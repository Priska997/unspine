"""End-to-end acceptance tests against the frozen 4K synthetic demo run."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from unspine.demo import generate_demo_video

ROOT = Path(__file__).resolve().parent.parent
DEMO_ROOT = ROOT / "demo"


def _load_verify_demo():
    spec = importlib.util.spec_from_file_location("verify_demo", ROOT / "scripts" / "verify_demo.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_rejects_rgb_only_encoder_before_rendering(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "unspine.demo.subprocess.check_output",
        lambda cmd: b" V....D libx264rgb           libx264 RGB (codec h264)\n",
    )
    with pytest.raises(RuntimeError, match="libx264"):
        generate_demo_video(tmp_path)
    assert not (tmp_path / "reference").exists()


@pytest.mark.e2e
def test_frozen_demo_meets_acceptance_targets() -> None:
    if not (DEMO_ROOT / "output" / "manifest.json").is_file():
        pytest.skip("Run `uv run unspine demo --dir demo --seed 42 --engine mesh` first.")

    verifier = _load_verify_demo()
    report = verifier.verify_demo(DEMO_ROOT)
    summary = report["summary"]

    assert summary["error_count"] == 0, f"Demo verification errors: {summary['errors']}"
    assert summary["aggregate_prose_word_accuracy"] >= 0.95, f"Low OCR accuracy: {summary}"
    assert summary["median_paper_L_std_reduction"] is not None and summary["median_paper_L_std_reduction"] >= 0.40
    assert summary["median_curvature_after"] is not None and summary["median_curvature_after"] <= 0.005

    # Verify page 04 color preservation (CIE76 ΔE <= 12)
    p4_de = report["pages"]["p0004"].get("chart_delta_e") or []
    assert len(p4_de) == 3
    assert sorted(p4_de)[1] <= 12.0, f"High chart color ΔE: {p4_de}"
