# Third-Party Notices

Unspine bundles or supports the following third-party open-source components:

## DejaVu Fonts (bundled under `src/unspine/assets/fonts/`)
- Files: `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, `DejaVuSerif.ttf`, `DejaVuSerif-Bold.ttf`, `DejaVuSansMono.ttf`
- Version: 2.37
- License: Bitstream Vera / Arev / Public Domain (see `src/unspine/assets/fonts/LICENSE`)
- Purpose: Offline TrueType embedding for searchable PDF invisible text layers and deterministic demo page rendering.

## UVDoc (optional local ONNX geometric unwarping model)
- Upstream: https://github.com/tanguymagne/UVDoc
- [Upstream code license](https://github.com/tanguymagne/UVDoc/blob/main/LICENSE) is MIT (Copyright (c) 2023 Tanguy MAGNE).
- This release includes no UVDoc weights. Unspine does not download them. Check the terms for your specific checkpoint before using or redistributing it.
- Only convert trusted code and checkpoints with `scripts/export_uvdoc.py`. Pass the converted file with `--model` for local use. The converter checks numerical parity and records file hashes. It leaves redistribution clearance unset pending a separate license review.
