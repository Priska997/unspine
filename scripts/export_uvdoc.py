#!/usr/bin/env python3
"""Maintainer-only helper to convert a trusted UVDoc PyTorch checkpoint -> 2D-head CPU ONNX + provenance.json.

Run this in an isolated environment that has `torch`, `onnx`, and `onnxruntime` installed.
Unspine runtime never downloads models or imports PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export UVDoc 2D-head checkpoint to opset-17 ONNX.")
    parser.add_argument("--uvdoc-repo", type=Path, required=True, help="Local clone of github.com/tanguymagne/UVDoc")
    parser.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path (default: <uvdoc-repo>/model/best_model.pkl)")
    parser.add_argument("--out", type=Path, default=Path("src/unspine/assets/uvdoc/grid.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import onnxruntime as ort
    import torch

    repo_dir = args.uvdoc_repo.resolve()
    ckpt_path = (args.ckpt or (repo_dir / "model" / "best_model.pkl")).resolve()
    sys.path.insert(0, str(repo_dir))
    from utils import load_model  # type: ignore

    class _UVDoc2DOnly(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            grid2d, _ = self.inner(x)
            return grid2d

    base_model = load_model(str(ckpt_path)).eval().cpu()
    wrapped = _UVDoc2DOnly(base_model).eval().cpu()

    dummy = torch.rand(1, 3, 712, 488, dtype=torch.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        (dummy,),
        str(args.out),
        opset_version=args.opset,
        input_names=["image"],
        output_names=["grid2d"],
        do_constant_folding=True,
    )

    # Parity check against PyTorch on an asymmetric test tensor
    rng = np.random.default_rng(123)
    test_np = rng.random((1, 3, 712, 488), dtype=np.float32)
    test_np[:, :, :200, :150] *= 0.25  # asymmetric luminance quadrant
    with torch.no_grad():
        pt_out = wrapped(torch.from_numpy(test_np)).numpy()

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["grid2d"], {"image": test_np})[0]
    max_err = float(np.max(np.abs(pt_out - ort_out)))
    if max_err > 1e-4:
        raise RuntimeError(f"ONNX parity check failed: max_err={max_err:.6e} > 1e-4")

    prov = {
        "upstream_repo": "https://github.com/tanguymagne/UVDoc",
        "upstream_code_license": "MIT",
        "license_cleared": False,  # Conversion cannot establish redistribution rights.
        "opset": args.opset,
        "input_shape": [1, 3, 712, 488],
        "output_shape": list(ort_out.shape),
        "ckpt_sha256": sha256_file(ckpt_path),
        "onnx_sha256": sha256_file(args.out),
        "max_parity_error": max_err,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
    }
    prov_path = args.out.parent / "provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {args.out} (max_err={max_err:.2e}, sha256={prov['onnx_sha256']})")


if __name__ == "__main__":
    main()
