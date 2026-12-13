"""Offline OCR adapters: macOS native Apple Vision (PyObjC) and optional Tesseract fallback."""

from __future__ import annotations

import io
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

_BCP47_TO_TESS = {
    "en": "eng",
    "en-us": "eng",
    "en-gb": "eng",
    "zh": "chi_sim",
    "zh-hans": "chi_sim",
    "zh-cn": "chi_sim",
    "zh-hant": "chi_tra",
    "zh-tw": "chi_tra",
    "ja": "jpn",
    "ja-jp": "jpn",
    "ko": "kor",
    "ko-kr": "kor",
    "fr": "fra",
    "fr-fr": "fra",
    "de": "deu",
    "de-de": "deu",
    "es": "spa",
    "es-es": "spa",
    "it": "ita",
    "pt": "por",
    "ru": "rus",
}


@dataclass
class OcrWord:
    text: str
    box: list[float]  # [x0, y0, x1, y1] top-left pixel coordinates


@dataclass
class OcrLine:
    text: str
    box: list[float]  # [x0, y0, x1, y1]
    confidence: float
    words: list[OcrWord] = field(default_factory=list)
    excluded: bool = False

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "box": [round(float(v), 2) for v in self.box],
            "confidence": round(float(self.confidence), 4),
            "words": [
                {"text": w.text, "box": [round(float(v), 2) for v in w.box]}
                for w in self.words
            ],
            "excluded": bool(self.excluded),
        }


@dataclass
class OcrResult:
    engine: str  # "vision" | "tesseract" | "none"
    revision: str | None
    languages: list[str]
    lines: list[OcrLine]
    flags: list[str] = field(default_factory=list)
    guidance: str | None = None

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "revision": self.revision,
            "languages": list(self.languages),
            "lines": [ln.to_dict() for ln in self.lines],
        }


def vision_box_to_pixel_xyxy(
    x: float,
    y: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
) -> list[float]:
    """Convert Apple Vision bottom-left normalized rect (x, y, w, h) to top-left pixel [x0, y0, x1, y1]."""
    x0 = max(0.0, min(float(img_w), float(x) * img_w))
    y0 = max(0.0, min(float(img_h), (1.0 - float(y) - float(h)) * img_h))
    x1 = max(x0, min(float(img_w), (float(x) + float(w)) * img_w))
    y1 = max(y0, min(float(img_h), (1.0 - float(y)) * img_h))
    return [x0, y0, x1, y1]


def python_span_to_utf16_nsrange(text: str, start: int, end: int) -> tuple[int, int]:
    """Convert Python code-point slice [start:end] into UTF-16 (location, length) for Foundation NSRange."""
    loc = len(text[:start].encode("utf-16-le")) // 2
    length = len(text[start:end].encode("utf-16-le")) // 2
    return loc, length


def _vision_available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import Vision  # noqa: F401
        from Foundation import NSAutoreleasePool, NSData  # noqa: F401

        return True
    except Exception:
        return False


def _tesseract_available() -> tuple[bool, str | None]:
    try:
        import pytesseract

        ver = str(pytesseract.get_tesseract_version())
        return True, ver
    except Exception:
        return False, None


def resolve_ocr_engine(requested: str) -> tuple[str, str | None]:
    """Resolve requested OCR engine ('auto'|'vision'|'tesseract'|'none').

    Raises RuntimeError if an explicitly requested engine is unavailable.
    Returns (resolved_engine, optional_flag_or_guidance).
    """
    req = requested.lower()
    if req == "none":
        return "none", None
    if req == "vision":
        if not _vision_available():
            raise RuntimeError(
                "Apple Vision OCR was explicitly requested but is unavailable on this platform/environment."
            )
        return "vision", None
    if req == "tesseract":
        ok, _ = _tesseract_available()
        if not ok:
            raise RuntimeError(
                "Tesseract OCR was explicitly requested but pytesseract / tesseract binary is unavailable. "
                "Install `unspine[ocr-fallback]` and system Tesseract 5."
            )
        return "tesseract", None
    if req == "auto":
        if _vision_available():
            return "vision", None
        ok, _ = _tesseract_available()
        if ok:
            return "tesseract", None
        return (
            "none",
            "No local OCR engine found. On macOS, install pyobjc-framework-Vision; "
            "on Linux/Windows, install `unspine[ocr-fallback]` and Tesseract 5.",
        )
    raise ValueError(f"Unknown OCR engine: {requested!r}")


def _recognize_vision(rgb: np.ndarray, languages: list[str]) -> OcrResult:
    import Vision
    from Foundation import NSAutoreleasePool, NSData, NSRange

    img_h, img_w = rgb.shape[:2]
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    pool = NSAutoreleasePool.alloc().init()
    try:
        nsdata = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(nsdata, {})
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)

        supported_raw, _ = request.supportedRecognitionLanguagesAndReturnError_(None)
        supported = [str(x) for x in (supported_raw or [])]
        supported_lower = {s.lower(): s for s in supported}

        chosen: list[str] = []
        for lang in languages or ["en-US"]:
            key = lang.lower()
            if key in supported_lower:
                tag = supported_lower[key]
                if tag not in chosen:
                    chosen.append(tag)
            else:
                # Match language prefix e.g. "en" -> "en-US"
                prefix = key.split("-")[0]
                for sl, orig in supported_lower.items():
                    if sl.startswith(prefix + "-") or sl == prefix:
                        if orig not in chosen:
                            chosen.append(orig)
                        break
        if not chosen and "en-US" in supported:
            chosen = ["en-US"]
        if chosen:
            request.setRecognitionLanguages_(chosen)

        ok, err = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Apple Vision OCR failed: {err}")

        revision = f"VNRecognizeTextRequest-rev{int(request.revision())}"
        lines: list[OcrLine] = []

        for obs in request.results() or []:
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            cand = cands[0]
            text = str(cand.string()).strip()
            if not text:
                continue
            conf = float(cand.confidence())
            bb = obs.boundingBox()
            line_box = vision_box_to_pixel_xyxy(
                bb.origin.x, bb.origin.y, bb.size.width, bb.size.height, img_w, img_h
            )

            # Extract exact per-word bounding boxes using UTF-16 NSRange
            words: list[OcrWord] = []
            for m in re.finditer(r"\S+", text):
                tok = m.group(0)
                loc, length = python_span_to_utf16_nsrange(text, m.start(), m.end())
                try:
                    rect_obs, werr = cand.boundingBoxForRange_error_(NSRange(loc, length), None)
                    if rect_obs is not None and werr is None:
                        wbb = rect_obs.boundingBox()
                        wbox = vision_box_to_pixel_xyxy(
                            wbb.origin.x, wbb.origin.y, wbb.size.width, wbb.size.height, img_w, img_h
                        )
                        words.append(OcrWord(text=tok, box=wbox))
                except Exception:
                    words = []
                    break

            lines.append(OcrLine(text=text, box=line_box, confidence=conf, words=words))

        # Sort top-to-bottom, left-to-right initially
        lines.sort(key=lambda ln: (ln.box[1], ln.box[0]))
        return OcrResult(
            engine="vision",
            revision=revision,
            languages=chosen or list(languages or ["en-US"]),
            lines=lines,
        )
    finally:
        del pool


def _recognize_tesseract(rgb: np.ndarray, languages: list[str]) -> OcrResult:
    import pytesseract

    ver = str(pytesseract.get_tesseract_version())
    installed = set(pytesseract.get_languages(config=""))
    tess_langs: list[str] = []
    for tag in languages or ["en-US"]:
        mapped = _BCP47_TO_TESS.get(tag.lower(), _BCP47_TO_TESS.get(tag.lower().split("-")[0], "eng"))
        if mapped in installed and mapped not in tess_langs:
            tess_langs.append(mapped)
    if not tess_langs:
        tess_langs = ["eng"] if "eng" in installed else sorted(installed)[:1]
    if not tess_langs:
        raise RuntimeError("No Tesseract traineddata packs installed.")

    lang_arg = "+".join(tess_langs)
    pil_img = Image.fromarray(rgb, mode="RGB")
    data = pytesseract.image_to_data(
        pil_img,
        lang=lang_arg,
        config="--psm 3",
        output_type=pytesseract.Output.DICT,
    )

    grouped: dict[tuple[int, int, int], list[tuple[str, list[float], float]]] = {}
    n = len(data.get("text", []))
    for i in range(n):
        tok = str(data["text"][i]).strip()
        if not tok:
            continue
        conf_raw = float(data["conf"][i])
        if conf_raw < 0:
            continue
        x = float(data["left"][i])
        y = float(data["top"][i])
        w = float(data["width"][i])
        h = float(data["height"][i])
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        grouped.setdefault(key, []).append((tok, [x, y, x + w, y + h], max(0.0, min(1.0, conf_raw / 100.0))))

    lines: list[OcrLine] = []
    for key in sorted(grouped.keys()):
        items = grouped[key]
        text = " ".join(it[0] for it in items)
        x0 = min(it[1][0] for it in items)
        y0 = min(it[1][1] for it in items)
        x1 = max(it[1][2] for it in items)
        y1 = max(it[1][3] for it in items)
        conf = float(np.mean([it[2] for it in items]))
        words = [OcrWord(text=it[0], box=it[1]) for it in items]
        lines.append(OcrLine(text=text, box=[x0, y0, x1, y1], confidence=conf, words=words))

    lines.sort(key=lambda ln: (ln.box[1], ln.box[0]))
    return OcrResult(
        engine="tesseract",
        revision=f"tesseract-{ver}",
        languages=tess_langs,
        lines=lines,
    )


def recognize(
    rgb: np.ndarray,
    *,
    engine: str = "auto",
    languages: list[str] | None = None,
) -> OcrResult:
    """Run offline OCR on an upright RGB8 page image."""
    langs = list(languages) if languages else ["en-US"]
    resolved, guidance = resolve_ocr_engine(engine)
    if resolved == "none":
        flags = ["ocr-unavailable"] if engine == "auto" else []
        return OcrResult(
            engine="none",
            revision=None,
            languages=langs,
            lines=[],
            flags=flags,
            guidance=guidance,
        )
    if resolved == "vision":
        return _recognize_vision(rgb, langs)
    if resolved == "tesseract":
        return _recognize_tesseract(rgb, langs)
    raise ValueError(f"Unsupported OCR engine: {resolved}")


def mark_occluded_ocr_lines(ocr_lines: list[dict], occlusions: list[dict], pad_px: float = 4.0) -> int:
    """Mark OCR lines overlapping any unsafe occlusion rectangle as excluded.

    Returns count of retained (non-excluded) words across the page.
    """
    occ_boxes = [o["box"] for o in occlusions if o.get("box") and len(o["box"]) == 4]

    def _overlaps(a: list[float], b: list[float]) -> bool:
        return not (
            a[2] + pad_px <= b[0]
            or b[2] + pad_px <= a[0]
            or a[3] + pad_px <= b[1]
            or b[3] + pad_px <= a[1]
        )

    retained_words = 0
    for ln in ocr_lines:
        lbox = ln.get("box")
        is_occ = bool(lbox and any(_overlaps(lbox, ob) for ob in occ_boxes))
        ln["excluded"] = is_occ
        if not is_occ:
            words = ln.get("words") or []
            if words:
                retained_words += len(words)
            else:
                retained_words += len(str(ln.get("text", "")).split())
    return retained_words
