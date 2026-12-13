# Third-Party Notices

Unspine bundles or supports the following third-party open-source components:

## DejaVu Fonts (bundled under `src/unspine/assets/fonts/`)
- Files: `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, `DejaVuSerif.ttf`, `DejaVuSerif-Bold.ttf`, `DejaVuSansMono.ttf`
- Version: 2.37
- License: Bitstream Vera / Arev / Public Domain (see `src/unspine/assets/fonts/LICENSE`)
- Purpose: Offline TrueType embedding for searchable PDF invisible text layers and deterministic demo page rendering.

## UVDoc (optional local ONNX geometric unwarping model)
- Upstream: https://github.com/tanguymagne/UVDoc
- License: MIT License (Copyright (c) 2023 Tanguy MAGNE)
- Note: Unspine never downloads model weights at runtime. Users or maintainers who convert the MIT PyTorch checkpoint to ONNX via `scripts/export_uvdoc.py` can supply it locally with `--model` or place it under `src/unspine/assets/uvdoc/grid.onnx` with a matching `provenance.json` SHA-256.
