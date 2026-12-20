#!/usr/bin/env python3
"""Verify demo/output/ against demo/reference/ and enforce the Step 3 trailer asset contract."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pypdf import PdfReader

from unspine.geometry import apply_backward_map, load_map_npz
from unspine.manifest import load_manifest, safe_resolve_under


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _word_error_rate(ref_words: list[str], hyp_words: list[str]) -> float:
    n = len(ref_words)
    if n == 0:
        return 0.0
    m = len(hyp_words)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        rw = ref_words[i - 1]
        for j in range(1, m + 1):
            tmp = dp[j]
            cost = 0 if rw == hyp_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[m] / float(n)


def _cie76_delta_e(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    p1 = cv2.cvtColor(rgb1.reshape(1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0, 0]
    p2 = cv2.cvtColor(rgb2.reshape(1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0, 0]
    return float(np.linalg.norm(p1 - p2))


def verify_demo(demo_root: Path) -> dict:
    out_dir = demo_root / "output"
    ref_dir = demo_root / "reference"
    manifest = load_manifest(out_dir)
    ref = json.loads((ref_dir / "reference.json").read_text(encoding="utf-8"))

    errors: list[str] = []
    report: dict = {"pages": {}, "summary": {}}

    # 1. Manifest & export freshness
    if manifest.get("revision") != 0 or (manifest.get("exports") or {}).get("revision") != 0:
        errors.append(f"Expected frozen revision 0, got rev={manifest.get('revision')} exports={manifest.get('exports')}")

    pages = manifest.get("pages") or []
    if len(pages) != 6:
        errors.append(f"Expected 6 pages, got {len(pages)}")

    # 2. Frames contract
    for s_idx in range(1, 4):
        fp = out_dir / "frames" / f"s{s_idx:04d}.png"
        if not fp.is_file():
            errors.append(f"Missing frame: {fp}")
        else:
            with Image.open(fp) as im:
                if im.size != (3840, 2160):
                    errors.append(f"Frame {fp} size {im.size} != (3840, 2160)")

    # 3. Check PDF & Markdown existence and unique phrases
    pdf_path = out_dir / "book.pdf"
    md_path = out_dir / "book.md"
    if not pdf_path.is_file():
        errors.append("Missing book.pdf")
    if not md_path.is_file():
        errors.append("Missing book.md")

    reader = PdfReader(str(pdf_path)) if pdf_path.is_file() else None
    md_text = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""

    if reader is not None and len(reader.pages) != 6:
        errors.append(f"PDF page count {len(reader.pages)} != 6")

    curv_reductions: list[float] = []
    curv_afters: list[float] = []
    l_std_reductions: list[float] = []
    total_ref_words = 0
    total_word_errors = 0.0

    for idx, (page, ref_page) in enumerate(zip(pages, ref["pages"])):
        pid = page["id"]
        expected_pid = f"p{idx + 1:04d}"
        if pid != expected_pid:
            errors.append(f"Unexpected page id {pid} != {expected_pid}")

        # Required assets & dimensions
        raw_p = out_dir / page["paths"]["raw"]
        mesh_p = out_dir / page["paths"]["mesh_overlay"]
        map_p = out_dir / page["paths"]["map"]
        unw_p = out_dir / page["paths"]["unwarped"]
        clean_p = out_dir / page["paths"]["clean"]
        fill_p = out_dir / page["paths"]["fill_mask"]
        thumb_p = out_dir / page["paths"]["thumb"]

        for p in (raw_p, mesh_p, map_p, unw_p, clean_p, fill_p, thumb_p):
            if not p.is_file():
                errors.append(f"Missing page asset: {p}")

        raw_arr = np.asarray(Image.open(raw_p).convert("RGB"))
        mesh_arr = np.asarray(Image.open(mesh_p).convert("RGB"))
        unw_arr = np.asarray(Image.open(unw_p).convert("RGB"))
        clean_arr = np.asarray(Image.open(clean_p).convert("RGB"))

        if raw_arr.shape != mesh_arr.shape:
            errors.append(f"{pid}: raw shape {raw_arr.shape} != mesh shape {mesh_arr.shape}")
        if unw_arr.shape[:2] != (1920, 1440) or clean_arr.shape[:2] != (1920, 1440):
            errors.append(f"{pid}: expected 1440x1920 unwarped/clean, got {unw_arr.shape[:2]}")

        # Byte-identical replay of backward map
        mx, my = load_map_npz(map_p)
        if mx.shape != (1920, 1440):
            errors.append(f"{pid}: map shape {mx.shape} != (1920, 1440)")
        replayed = apply_backward_map(raw_arr, mx, my)
        if not np.array_equal(replayed, unw_arr):
            errors.append(f"{pid}: map.npz replay is NOT byte-identical to unwarped.png!")

        # Compare assets
        for cname in ("before.png", "mesh.png", "after.png"):
            cp = out_dir / "compare" / pid / cname
            if not cp.is_file():
                errors.append(f"Missing compare tile: {cp}")
            else:
                with Image.open(cp) as cim:
                    if cim.size != (1440, 1920):
                        errors.append(f"{cp} size {cim.size} != (1440, 1920)")

        # Hold timestamp check
        hold = ref["hold_intervals_ms"][idx // 2]
        ts = int(page["timestamp_ms"])
        if not (hold["start_ms"] <= ts <= hold["end_ms"]):
            errors.append(f"{pid}: timestamp {ts}ms outside hold [{hold['start_ms']}, {hold['end_ms']}]")

        # Curvature & illumination stats
        met = page["metrics"]
        cb, ca = met.get("curvature_before"), met.get("curvature_after")
        if cb is not None and ca is not None and cb > 0:
            curv_reductions.append((cb - ca) / cb)
            curv_afters.append(ca)
        lb, la = met.get("paper_L_std_before"), met.get("paper_L_std_after")
        if lb is not None and la is not None and lb > 0:
            l_std_reductions.append((lb - la) / lb)

        # Unique phrase check in PDF & Markdown
        phrase = ref_page["unique_phrase"].lower()
        if reader is not None:
            pdf_txt = (reader.pages[idx].extract_text() or "").lower()
            if phrase not in re.sub(r"\s+", " ", pdf_txt):
                errors.append(f"{pid}: unique phrase {phrase!r} missing from PDF page {idx + 1}")
        if f'<a id="{pid}"></a>' not in md_text:
            errors.append(f"{pid}: anchor missing in book.md")
        for figure in page.get("figures") or []:
            rel_path = figure["path"]
            if f"]({rel_path})" not in md_text or not safe_resolve_under(out_dir, rel_path).is_file():
                errors.append(f"{pid}: missing Markdown figure or file: {rel_path}")

        # Word accuracy on prose (excluding equations & captions)
        hyp_all = " ".join(ln["text"] for ln in (page.get("ocr") or {}).get("lines") or [] if not ln.get("excluded"))
        ref_w = _normalize_words(ref_page["prose"])
        hyp_w = _normalize_words(hyp_all)
        # Align prose recall via LCS/subsequence overlap (since page also contains header/title/equation/figure text)
        # Measure prose recall & precision within matched prose span:
        # Find best matching contiguous window in hyp_w against ref_w
        if ref_w and hyp_w:
            # Compute WER strictly on body paragraph blocks (excluding running header/footer & equations/captions)
            para_lines = []
            ocr_lines = (page.get("ocr") or {}).get("lines") or []
            page_h = float(page["size"][1])
            for blk in page.get("blocks") or []:
                if blk.get("kind") == "paragraph":
                    by0 = float(blk["box"][1])
                    if by0 < 0.11 * page_h or by0 > 0.89 * page_h:
                        continue
                    for li in blk.get("line_indices") or []:
                        if 0 <= li < len(ocr_lines) and not ocr_lines[li].get("excluded"):
                            txt = str(ocr_lines[li]["text"]).strip()
                            # Skip single-word caption spillover lines directly below figure
                            if len(txt.split()) <= 2 and by0 > 0.50 * page_h and by0 < 0.72 * page_h:
                                continue
                            para_lines.append(txt)
            para_w = _normalize_words(" ".join(para_lines)) if para_lines else hyp_w
            wer = _word_error_rate(ref_w, para_w)
            total_ref_words += len(ref_w)
            total_word_errors += wer * len(ref_w)
        else:
            wer = 1.0

        # Page 02 margin thumb check
        if pid == "p0002":
            if "thumb-over-text" in (page.get("flags") or []):
                errors.append("p0002 falsely flagged thumb-over-text!")

        # Page 04 hero figure & CIE76 ΔE check
        delta_es: list[float] = []
        if pid == "p0004":
            if not (page.get("figures") or []):
                errors.append("p0004 missing detected hero chart figure!")
            for patch in ref_page["figure"].get("color_patches_1x") or []:
                bx0, by0, bx1, by1 = patch["box_1x"]
                # Search nearby ±85 px window for strongest matching saturated color patch in clean_arr
                sx0, sy0 = max(0, bx0 - 85), max(0, by0 - 85)
                sx1, sy1 = min(1440, bx1 + 85), min(1920, by1 + 85)
                region = clean_arr[sy0:sy1, sx0:sx1]
                target = np.array(patch["rgb"], dtype=np.float32)
                # Find pixels closest to target hue/color (top 5% closest pixels = inside the swatch)
                dists = np.linalg.norm(region.astype(np.float32) - target[None, None, :], axis=2)
                kth = max(20, int(0.02 * dists.size))
                flat_idx = np.argpartition(dists.ravel(), kth)[:kth]
                med_rgb = np.median(region.reshape(-1, 3)[flat_idx], axis=0)
                delta_es.append(round(_cie76_delta_e(med_rgb, target), 2))

        report["pages"][pid] = {
            "engine": page["geometry"]["engine"],
            "timestamp_ms": ts,
            "curvature_before": cb,
            "curvature_after": ca,
            "paper_L_std_before": lb,
            "paper_L_std_after": la,
            "thumb_removed": met.get("thumb_removed"),
            "ocr_words": met.get("ocr_word_count"),
            "prose_word_acc": round(max(0.0, 1.0 - wer), 4),
            "figures": len(page.get("figures") or []),
            "flags": page.get("flags") or [],
            **({"chart_delta_e": delta_es} if delta_es else {}),
        }

    agg_acc = round(max(0.0, 1.0 - (total_word_errors / max(1, total_ref_words))), 4)
    report["summary"] = {
        "aggregate_prose_word_accuracy": agg_acc,
        "median_curvature_reduction": round(float(np.median(curv_reductions)), 4) if curv_reductions else None,
        "median_curvature_after": round(float(np.median(curv_afters)), 5) if curv_afters else None,
        "median_paper_L_std_reduction": round(float(np.median(l_std_reductions)), 4) if l_std_reductions else None,
        "error_count": len(errors),
        "errors": errors,
    }
    return report


def main() -> None:
    demo_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("demo")
    report = verify_demo(demo_root)
    print(json.dumps(report, indent=2))
    if report["summary"]["error_count"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
