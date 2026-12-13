"""UVDoc local ONNX geometric backward-mapping grid adapter (zero runtime downloads)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .manifest import get_bundled_uvdoc_model, sha256_file

UVDOC_INPUT_SIZE = (488, 712)  # (width, height)
UVDOC_GRID_SHAPE = (45, 31)  # (Gh, Gw)


def interpolate_uvdoc_grid(
    coarse_grid: np.ndarray,
    raw_h: int,
    raw_w: int,
    out_h: int,
    out_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert UVDoc normalized coarse grid [2, 45, 31] or [1, 2, 45, 31] into dense pixel-center backward maps.

    Follows PyTorch align_corners=True convention exactly:
    - For output center (i, j), sample coarse grid bilinearly at (30 * i / (W - 1), 44 * j / (H - 1)).
    - Map normalized (gx, gy) in [-1, 1] to raw pixel centers ((gx + 1) * (Wr - 1) / 2, (gy + 1) * (Hr - 1) / 2).
    """
    arr = np.asarray(coarse_grid, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {arr.shape}")
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[0] != 2:
        raise ValueError(f"Expected grid shape [2, Gh, Gw], got {arr.shape}")

    gh, gw = arr.shape[1], arr.shape[2]
    grid_x = arr[0]  # (Gh, Gw)
    grid_y = arr[1]  # (Gh, Gw)

    # Endpoint-preserving align_corners=True bilinear interpolation
    u_coords = np.linspace(0.0, float(gw - 1), out_w, dtype=np.float32)
    v_coords = np.linspace(0.0, float(gh - 1), out_h, dtype=np.float32)
    uu, vv = np.meshgrid(u_coords, v_coords)

    gx = cv2.remap(grid_x, uu, vv, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gy = cv2.remap(grid_y, uu, vv, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    map_x = ((gx + 1.0) * 0.5 * float(raw_w - 1)).astype(np.float32)
    map_y = ((gy + 1.0) * 0.5 * float(raw_h - 1)).astype(np.float32)
    return map_x, map_y


class UVDocSession:
    """Reusable CPU ONNX Runtime session for a verified local UVDoc 2D-head model."""

    def __init__(self, model_path: Path, expected_sha256: str | None = None) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"UVDoc ONNX model not found: {model_path}")
        self.model_path = model_path
        self.sha256 = sha256_file(model_path)
        if expected_sha256 and self.sha256.lower() != expected_sha256.lower():
            raise ValueError(
                f"UVDoc SHA-256 mismatch for {model_path}: expected {expected_sha256}, got {self.sha256}"
            )
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def predict_map(
        self,
        raw_rgb: np.ndarray,
        out_w: int,
        out_h: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        raw_h, raw_w = raw_rgb.shape[:2]
        resized = cv2.resize(raw_rgb, UVDOC_INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        tensor = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        outputs = self._session.run([self._output_name], {self._input_name: tensor})
        coarse = np.asarray(outputs[0], dtype=np.float32)
        return interpolate_uvdoc_grid(coarse, raw_h, raw_w, out_h, out_w)


def load_uvdoc_session(explicit_path: Path | None = None) -> tuple[UVDocSession | None, str | None]:
    """Load an explicit or bundled local UVDoc ONNX model without any network access.

    Returns (session, error_reason).
    """
    expected_sha: str | None = None
    if explicit_path is not None:
        model_path: Path | None = explicit_path
    else:
        model_path, prov = get_bundled_uvdoc_model()
        if prov and isinstance(prov, dict):
            expected_sha = prov.get("onnx_sha256") or prov.get("sha256")
            if prov.get("license_cleared") is False:
                return None, "uvdoc-license-uncleared"

    if model_path is None or not model_path.is_file():
        return None, "uvdoc-model-unavailable"

    try:
        sess = UVDocSession(model_path, expected_sha256=expected_sha)
        return sess, None
    except Exception as exc:
        return None, f"uvdoc-init-failed:{type(exc).__name__}"


def uvdoc_provenance_summary(session: UVDocSession | None) -> dict[str, Any]:
    if session is None:
        return {"available": False, "sha256": None, "path": None}
    return {"available": True, "sha256": session.sha256, "path": str(session.model_path)}
