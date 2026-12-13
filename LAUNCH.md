# Unspine — Launch Copy Kit

Ready-to-post drafts for Show HN, X/Twitter, Reddit, V2EX, and Xiaohongshu.
All numbers below match the frozen `uv run unspine demo --dir demo --seed 42 --engine mesh` run and explicitly distinguish synthetic benchmark results from real phone footage.

---

## 1. Show HN

**Title:**
`Show HN: Unspine – Turn a phone book-flipping video into flat PDF/Markdown (no gen AI)`

**Top-level comment:**
Hi HN,

I built Unspine because I got tired of choosing between tapping a phone scanner app 80 times per chapter, buying a $400 overhead scanner I'd rarely use, or feeding pages to VLM/diffusion "enhancers" that quietly alter equations and hallucinate words under a thumb.

Repo: https://github.com/Priska997/unspine (MIT, Python 3.11–3.13, 100% offline)

The workflow is one continuous overhead phone video—flip pages, pause ~0.5 s on each spread—then:

    uv run unspine process book.mp4

What happens locally, with zero network calls:

1. **Optical-flow pause & focus picker (`frames.py`)**: Samples at 10 Hz, tracks Shi-Tomasi corners with forward/backward Lucas-Kanade to wait for 300 ms holds, picks the single sharpest Laplacian peak per hold (skipping sharp mid-turn frames), and deduplicates adjacent pauses with 32×32 DCT pHash + aligned 256×256 edge-mask IoU.
2. **Spread & spine seam (`spread.py`)**: Fits the outer paper quad on a contrasting desk and traces the gutter valley via dynamic programming (`--mode auto|spread|single`, `--reading-order ltr|rtl` without mirroring pixels).
3. **Pure geometric unwarping (`geometry.py`, `mesh.py`, `uvdoc.py`)**: Every output pixel is sampled from the raw crop in a single `cv2.remap(raw, x, y, cv2.INTER_LINEAR)` pass. It supports a locally converted MIT UVDoc ONNX 2D-grid head (`--model`) or falls back to a deterministic OpenCV/SciPy engine (curved paper boundaries + text-line baseline splines + cylindrical foreshortening fit + vertical monotone PCHIP). Each page saves `map.npz` plus a cyan/amber `mesh_overlay.png` proof image so you can verify zero generative pixels and replay `unwarped.png` byte-for-byte.
4. **Lab illumination & margin-only thumb guard (`clean.py`)**: Estimates warm desk-lamp cast and spine shadow solely on blank paper tiles in CIE Lab while protecting saturated charts. If a thumb sits strictly inside the blank outer 12% margin and clears all text/OCR/figure boxes, it fills from a local paper plane. If a thumb touches print or a chart, it refuses to inpaint, keeps pixels visible, excludes overlapping OCR lines, and emits `[thumb-over-text]` asking for a retake.
5. **Zero-download offline OCR & exports (`ocr.py`, `export.py`)**: On macOS it calls native Apple Vision (`VNRecognizeTextRequest` via PyObjC) directly—no models to download—with optional Tesseract 5 fallback on Linux/Windows. Exports a full-res searchable PDF (ReportLab render-mode-3 invisible text aligned to word boxes) + Obsidian/LLM-ready `book.md` + a `SKILL.md` for coding agents.
6. **Local review UI (`unspine ui`)**: Loopback `127.0.0.1` FastAPI + single-file HTML/JS (no Node build step) with a Before/After slider, `M` key to toggle the UV mesh overlay in place, drag reorder, soft-delete with undo, and instant re-export without re-running CV or OCR.

To make the whole pipeline reproducible in CI without shipping copyrighted book pages, `unspine demo` renders a synthetic 15s 4K clip of a curved 6-page technical booklet (real 3D cylindrical projection, warm directional lamp, motion-blurred turns, margin thumb) and runs the public CLI blindly on the MP4. On that synthetic clip: 3/3 holds extracted, median curvature reduced 57.8% (down to 0.06% of page height), paper L* std reduced 81.8%, and 100% prose word accuracy. Real phone footage with glossy glare or tight hardcover gutters is harder—feedback and brutal edge-case clips are very welcome.

---

## 2. X / Twitter Thread (English)

**Tweet 1 (Attach `demo/launch.mp4`):**
I built an open-source tool that turns a 60-second phone video of flipping book pages into a flat, shadow-free, searchable PDF and Markdown.

No diffusion. No VLM rewriting. Zero hallucinated words. 100% offline.

Meet Unspine (MIT):
`uv run unspine process book.mp4`

[attach: demo/launch.mp4]

**Tweet 2 (Attach `docs/proof-p0004.jpg`):**
Why zero generative AI?

AI "document cleaners" look neat until they silently change a minus sign in an equation or hallucinate a word under your thumb.

Unspine computes a pure float32 backward coordinate map (`map.npz`) and runs ONE `cv2.remap`. Press `M` in `unspine ui` to inspect the exact UV grid sampled from your camera frame.

[attach: docs/proof-p0004.jpg]

**Tweet 3 (Attach `docs/thumb-p0002.jpg`):**
Thumb handling with an actual safety boundary:

- Fingertip in the blank outer 12% margin → smoothly leveled with local paper tone
- Fingertip touching text or a chart → NEVER guessed or inpainted. Pixels stay visible, overlapping OCR is excluded, and `book.md` + the UI flag `[thumb-over-text]` so you retake that page.

[attach: docs/thumb-p0002.jpg]

**Tweet 4:**
Zero-download local stack:
- Optical-flow stillness + Laplacian peak + pHash/edge dedup (skips blurry turns)
- DP spine gutter split (LTR & RTL)
- CIE Lab shadow removal that keeps color charts intact
- Native macOS Apple Vision OCR (Tesseract 5 fallback on Linux/Windows)
- Searchable PDF + Obsidian/LLM `book.md` + agent `SKILL.md`

**Tweet 5:**
Also ships a zero-build local review UI (`unspine ui`) on `127.0.0.1` — drag a Before/After divider, toggle the UV proof mesh, delete bad takes, reorder, and re-export PDF & Markdown in milliseconds without re-running CV or OCR.

MIT licensed. Try the built-in 4K demo locally:
`uv run unspine demo && uv run unspine ui`

GitHub: https://github.com/Priska997/unspine

---

## 3. Reddit (`r/LocalLLaMA` / `r/ObsidianMD` / `r/selfhosted`)

**Title:**
`Unspine: Turn a 60-second phone video of flipping book pages into flat, searchable PDF & Obsidian/LLM Markdown (100% offline, zero generative AI)`

**Body:**
Built a small MIT-licensed Python CLI + local web UI for turning physical book chapters into clean PDFs and Markdown without paying for a hardware book scanner or trusting cloud/generative "page enhancers."

**One command:**
```bash
uv run unspine process book.mp4
```

**What it does (all local, zero network calls):**
- **Smart frame picking**: Optical flow waits for ~0.5 s holds between page flips, picks the sharpest Laplacian frame, and dedups duplicate pauses.
- **Pure geometric spine unwarping**: Uses a single `cv2.remap` coordinate map (optional local MIT UVDoc ONNX or deterministic OpenCV/SciPy spline + cylindrical stretch engine). Saves `map.npz` and a cyan UV mesh overlay per page so you can verify zero pixels were hallucinated.
- **Color-preserving shadow removal**: Normalizes warm desk lamps and spine shadows in CIE Lab strictly from blank paper tiles—charts keep their real colors.
- **Safe thumb removal**: Erases fingers only when completely inside the blank outer 12% margin. If a thumb covers text or a chart, it refuses to invent words and emits `[thumb-over-text]` in `book.md` and the UI.
- **Offline OCR**: Native Apple Vision on macOS (zero model downloads), optional Tesseract 5 on Linux/Windows.
- **Outputs**: Full-res searchable PDF (invisible selectable text aligned to word boxes), Obsidian-ready `book.md` (frontmatter, page anchors, cropped figures), and `SKILL.md` for Claude Code / Codex.
- **Local review UI (`unspine ui`)**: `127.0.0.1` Before/After slider, UV mesh toggle (`M`), drag reorder, soft-delete + undo, and cached re-export without re-running CV/OCR.

Code + reproducible 4K synthetic demo (`uv run unspine demo`): https://github.com/Priska997/unspine

---

## 4. V2EX (`分享创造`)

**标题：**
`开源了一个 100% 离线的「手机翻书视频转平整 PDF / Markdown」工具 Unspine（纯几何展平，零 AI 生图幻觉）`

**正文：**
平时想把纸质技术书里几章扫进 Obsidian 或喂给本地检索，一直很纠结：手机扫描 App 一页一页拍太累，成者高拍仪两三千太占地，而用多模态大模型 / 扩散模型做页面增强，看着干净但会悄悄改公式、甚至对着手指挡住的地方脑补文字。

于是利用业余时间写了这个 MIT 开源小工具 **Unspine**：架好手机录一段连续翻书视频（每翻一页停顿半秒），本地跑一行命令即可：

```bash
uv run unspine process book.mp4
```

主要特点：
1. **光流静止选帧**：自动跳过翻页残影与重复停顿，挑每页最清晰的那一帧；自动识别双页书脊中缝切分（支持 LTR / RTL）。
2. **纯几何展平 + UV 网格自证**：全程只做单次 `cv2.remap` 反向坐标采样（支持本地 MIT UVDoc ONNX 或确定性 OpenCV/SciPy 样条+柱面拉伸引擎），每页导出 `map.npz` 和青色 UV 网格叠加图，可逐字节验证「零生成像素」。
3. **Lab 去黄光阴影 + 仅白边去拇指**：只在纸底色块上校正台灯斜影，保住彩色图表原色；大拇指只在最外侧 12% 空白页边内自动抚平，若压到正文/图表绝不脑补，直接保留原像素并在 Markdown 和 UI 标 `[thumb-over-text]` 提醒重拍。
4. **macOS 零下载离线 OCR**：直接调系统原生 Apple Vision（Linux/Windows 自动回退 Tesseract 5），导出全分辨率可搜索 PDF（词级透明文字层）+ Obsidian 就绪 `book.md` + `SKILL.md`。
5. **零 Node 构建的本地校对 UI（`unspine ui`）**：`127.0.0.1` 浏览器打开，拖动 Before/After 滑块、按 `M` 切换 UV 网格证明、删废页、拖拽调序，秒级重导 PDF/MD（不重跑 CV 和 OCR）。

内置了一键可复现的 4K 合成测试书 Demo（`uv run unspine demo && uv run unspine ui`），欢迎各位 v 友拍砖和提 Issue！

仓库地址：https://github.com/Priska997/unspine

---

## 5. 小红书图文 / 视频笔记草稿

**封面 / 视频**：直接使用 `demo/launch.mp4`（或 `docs/proof-p0004.jpg` 三联对比图）

**标题：**
`手机录 1 分钟翻书视频，本地直接变平整可搜索 PDF＋Markdown（免费开源、零 AI 瞎编字）`

**正文：**
每次想把厚纸书里的好章节存进 Obsidian / Zotero 都很崩溃：
手机扫描 App 翻一页拍一下拍到手酸，高拍仪又贵又占桌子，用 AI 增强又怕它偷偷把公式和数字改错……

自己撸了个完全离线免费开源的小工具 **Unspine**：
架好手机录一段连贯翻书视频，每翻开一页停稳半秒，终端一行命令直接出片：

- **自动跳过翻页模糊**：光流检测静止帧，自动挑最清晰那一帧，双页自动沿书脊中缝切开
- **弯曲书脊纯几何拉平**：不是 AI 重画！每页都会附一张青色 **UV 坐标网格自证图**，每个像素都来自原视频，绝不编造半个字
- **台灯黄光阴影一键抹平**：同时保住彩色折线图/插图原色
- **大拇指防呆机制**：压在空白页边自动隐身；万一压到正文绝不乱猜，直接弹橙色 `[thumb-over-text]` 提醒重拍
- **macOS 原生 Apple Vision 离线 OCR**：不用下大模型，直接出可复制搜索的高清 PDF + 带插图和页码锚点的 Markdown + 本地网页滑动对比校对台

代码 MIT 开源，Mac 装完就能跑（也支持接 Claude Code / Codex 用 `SKILL.md` 自动扫书）。

#开源工具 #效率神器 #电子书扫描 #Obsidian #PDF工具 #Mac效率 #程序员日常 #本地离线
