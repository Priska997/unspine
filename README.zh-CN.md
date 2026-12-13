# Unspine

**拿手机连拍 60 秒翻书视频，本地一键输出平整、去阴影、可搜索的 PDF 与 LLM/Obsidian 就绪的 Markdown。**  
纯几何曲面展平——**零 AI 生图、零文字幻觉、100% 离线运行。**

[English](README.md) | 简体中文

[![License: MIT](https://img.shields.io/badge/License-MIT-43F4E2.svg?style=flat-square)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-F6F2E9.svg?style=flat-square)](pyproject.toml)
[![100% Offline](https://img.shields.io/badge/Network-0%20Calls%20Offline-171C21.svg?style=flat-square)](#为什么是零幻觉纯几何展平)

<p align="center">
  <img src="demo/launch.gif" alt="Unspine 演示：4K 弯曲纸书视频经 UV 几何网格展平，导出可搜索 PDF 与 Markdown" width="100%" />
</p>

<p align="center">
  <a href="demo/launch.mp4">观看 1080p 完整演示视频 (demo/launch.mp4)</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="#为什么是零幻觉纯几何展平">零幻觉自证</a> ·
  <a href="#本地校对与对比界面">本地校对 UI</a> ·
  <a href="SKILL.md">Agent SKILL.md</a>
</p>

---

## 为什么做这个工具

想把厚平装书里的几章扫进 Obsidian 或 PDF 阅读器，目前的选择都挺别扭：

- **手机扫描 App**：翻一页按一次快门、手动拉四角，扫三十页手就酸了。
- **成者（CZUR）等桌面高拍仪**：动辄两三千块，一年里 360 天都在吃灰。
- **大模型 / 扩散模型「文档增强」**：远看很干净，放大一看把 `E = I/r²` 默默画成了 `E = I/r³`，甚至对着大拇指遮住的地方自己编字。

Unspine 走一条更克制的路：把手机架在书上方录一段连续翻页视频，每翻开一页停顿半秒，然后跑一行命令：

```bash
uv run unspine process book.mp4
```

直接得到三样东西：
1. **`book.pdf`** —— 全分辨率平整页面，叠加按词级坐标精确对齐的透明 Unicode 文字层（在 macOS 预览、Zotero、Acrobat 中可直接框选搜索）。
2. **`book.md`** —— 开箱即用的 Obsidian / LLM Markdown：带 YAML frontmatter、稳定页码锚点（`<a id="p0004"></a>`）、独立裁切的彩色插图、按阅读顺序排布的段落，以及明确的重拍告警。
3. **`pages/<id>/map.npz` 与 `mesh_overlay.png`** —— 精确的 float32 反向坐标映射网格与叠加可视化图，直接证明输出图里的每一个像素都来自原始相机帧。

---

## 为什么是「零幻觉」纯几何展平

每一页的展平只经过**唯一一次** `cv2.remap(raw, x, y, cv2.INTER_LINEAR)` 坐标采样：不调用任何扩散模型、不超分重绘笔画、也不用 LLM 在后台偷偷「润色」OCR 结果。

<p align="center">
  <img src="docs/proof-p0004.jpg" alt="第 4 页三联对比：弯曲原图、UV 反向采样网格、展平去阴影并保色的最终页面" width="100%" />
</p>

*上图来自 `unspine demo --seed 42` 生成的 4K 合成测试书《Field Notes on Light》经真实 CLI 管线跑出的结果。任意一页都可以用保存下来的 `map.npz` 执行 `cv2.remap`，逐字节复现 `unwarped.png`。*

### 仅限白边的拇指消除（绝不脑补文字）

当手指只压在**最外侧 12% 空白页边距**内、且完全避开所有正文/公式/图表包围盒时，Unspine 用周围纸面拟合局部颜色平面并柔化边缘：

<p align="center">
  <img src="docs/thumb-p0002.jpg" alt="第 2 页前后对比：白边内拇指被自然消除，正文与图表零改动" width="90%" />
</p>

一旦检测到手指压到正文或插图，Unspine **绝不做任何擦除或脑补**：保留原图可见、将重叠行的 OCR 排除出正文，并在 `manifest.json`、`book.md` 与本地 UI 中标出明确的 `[thumb-over-text]` 重拍提示：

```markdown
> [!warning] [thumb-over-text] Retake this page with your hand clear of the print.
```

---

## 方案对比

| 方案 | 录入速度 | 弯曲书脊展平 | 文字/公式幻觉 | 彩色图表保真 | 成本与隐私 |
| --- | --- | --- | --- | --- | --- |
| 手机逐页扫描 App | 慢（逐页手动拍） | 仅平面四边形拉正 | 无 | 通常保留 | 订阅制 / 云端同步 |
| VLM / 扩散增强 | 中等 | 生成新像素 | **有（会静默改字）** | 易偏色变形 | API 费 + 上传隐私 |
| 硬件高拍仪 | 快 | 激光/曲面模型 | 无 | 保留 | ¥1500–¥4000 占桌面 |
| **Unspine** | **快（一段翻书视频）** | **确定性样条 / UVDoc 坐标映射** | **零生成像素** | **CIE Lab 仅校正纸底（ΔE ≤ 12）** | **免费开源、MIT、100% 离线** |

---

## 管线架构

```mermaid
flowchart LR
    V["手机翻书视频 (.mp4 / .mov)"] --> F["1. 光流静止检测与清晰度选帧<br/>10 Hz LK 光流 · Laplacian · pHash+边缘去重"]
    F --> S["2. 双页定位与中缝切分<br/>动态规划谷底追踪 · 支持 LTR / RTL"]
    S --> G["3. 纯几何展平 (单次 cv2.remap)<br/>UVDoc ONNX 或 OpenCV/SciPy 样条网格<br/>导出 map.npz + mesh_overlay.png"]
    G --> L["4. Lab 光照阴影归一化<br/>32x32 纸底估计 · 保护彩色插图"]
    L --> O["5. 离线 OCR (仅跑一次)<br/>macOS 原生 Apple Vision / Tesseract 回退"]
    O --> T["6. 仅白边拇指防护<br/>安全空白抚平 或 标记 [thumb-over-text]"]
    T --> E["7. 原子导出<br/>book.pdf · book.md · manifest.json"]
    E --> UI["unspine ui (127.0.0.1)<br/>滑动对比 · UV 网格证明 · 调序零算力重导"]
```

---

## 快速上手

需要 Python 3.11–3.13 与 [`uv`](https://docs.astral.sh/uv/)。macOS 直接调用系统原生 Apple Vision OCR，无需下载任何大模型权重。

```bash
git clone https://github.com/Priska997/unspine.git
cd unspine
uv sync --extra dev
```

Linux / Windows 用户请先安装系统 Tesseract 5 及对应语言包，并安装回退依赖：

```bash
uv sync --extra ocr-fallback
```

### 1. 处理一段翻书视频

```bash
uv run unspine process path/to/flipping.mp4 -o ./my-book --title "光学笔记"
```

常用参数：
- `--mode auto|spread|single`：自动识别双页跨页（默认）、强制切分，或按单页处理。
- `--reading-order ltr|rtl`：支持日文、竖排或漫画从右到左排序（绝不镜像画面像素）。
- `--engine auto|uvdoc|mesh`：`auto` 优先加载本地校验通过的 `UVDoc` ONNX 模型，未配置时自动回退至确定性 OpenCV/SciPy 样条网格引擎 `mesh`。
- `--model PATH`：指定本地通过 [`scripts/export_uvdoc.py`](scripts/export_uvdoc.py) 转换好的 MIT UVDoc 2D-head ONNX 权重（运行时绝不联网拉取）。
- `--ocr auto|vision|tesseract|none` 与可重复传入的 `--lang en-US --lang zh-Hans`。
- `--compare`：同时在 `compare/<id>/` 下导出同尺寸对齐的 `before.png` / `mesh.png` / `after.png`。

### 2. 本地校对与对比界面（零 Node 构建）

<a id="本地校对与对比界面"></a>

```bash
uv run unspine ui ./my-book
```

也可以一键生成并打开内置 4K 演示样本：

```bash
uv run unspine demo --engine mesh
uv run unspine ui
```

浏览器打开 `http://127.0.0.1:8765/` 后：
- 直接拖入视频，或点击 **Open Demo** 打开私有复核副本（不会污染原始素材）。
- 拖动或用键盘 `←`/`→` 操控 **Before / After 对比滑块**（按 `R` 复位到 50%）。
- 按 **`M`** 键原地切换「原图 ↔ **UV 展平网格自证图**」，滑块位置保持不动。
- 拖拽缩略图调序、软删除废页（支持撤销）、查看每页 OCR 文本，改完点击 **Re-export** 瞬间重导 PDF & Markdown（不重跑 CV 与 OCR）。

### 3. 命令行极速重导

```bash
uv run unspine reexport ./my-book --title "修订书名" --dpi 300
```

---

## 接入 Claude Code / Codex（`SKILL.md`）

项目根目录自带 [`SKILL.md`](SKILL.md)。把手机翻书视频路径丢给 Agent，它会自动运行 `unspine process`，读取 `manifest.json` 里的 `thumb-over-text` 或 `low-sharpness` 标记，直接交回 `book.pdf` / `book.md` 路径，并明确列出需要重拍的页码，绝不替你瞎猜被遮挡的句子。

---

## 拍摄建议

Unspine v0.1 针对最常见的俯拍场景做了重点优化：
- 放在**与纸面有明显反差的桌面**上（深色木桌、深色桌垫最佳）。
- 保持画面中文字**正向水平**，纸张四角全部在取景框内。
- 每翻完一页后**停稳至少 0.5 秒**再翻下一页。
- 按压书页的手指尽量留在最外侧白边（≤ 12% 页宽），或拍完立刻移开。

---

## 实测数据（可复现 4K 合成基准）

在 Apple Silicon macOS（Python 3.12，`--engine mesh` + 原生 Apple Vision OCR）上运行 `uv run unspine demo --dir demo --seed 42 --engine mesh` 的实测结果：

| 指标 | 4K 合成测试书（*Field Notes on Light*）实测值 |
| --- | --- |
| 输入视频 | 15.0 秒，3840×2160，30 fps（3 个跨页、2 段带运动模糊的 3D 翻页动画、手持微抖） |
| 自动选帧 | 3/3 静止停顿全部命中，0 帧误选翻页残影，自动切分出 6 页（`p0001`–`p0006`） |
| 端到端耗时 | ~28 秒（含 4K 解码、样条展平、Lab 去影、Vision OCR、PDF/MD/对比图导出） |
| 几何弯曲校正 | 文本行弯曲度中位下降 **57.8%**，残余弯曲仅 **0.06%** 页高（全部 6 页 `map.npz` 逐字节可复现） |
| 纸面阴影均一性 | 纸底 CIE L\* 标准差中位下降 **81.8%**（如 `8.84 → 1.07`） |
| 彩色图表保色 | 第 4 页钴蓝 / 青绿 / 朱红三色色块 CIE76 ΔE = `8.55, 4.27, 11.35` |
| 拇指安全防护 | 第 2 页白边拇指完整消除（`thumb_removed: true`）；跨文字/图表测试样本保持 0 像素填充并触发 `thumb-over-text` |
| 正文 OCR 准确率 | 全部 6 页正文词准确率 **100.0%**，6 组测试关键词均可在 `book.pdf` 对应页准确检索 |

> **诚实说明**：以上数值来自 `src/unspine/demo.py` 生成的 4K 合成测试视频（处理管线完全盲跑，不读取任何渲染真值）。真实手机实拍遇到强反光铜版纸、深缝硬壳书或复杂多栏排版时指标会低于合成基准，建议在 `unspine ui` 中快速抽检带警告徽标的页面。

---

## 开发与测试

```bash
# 快速单元测试（帧提取、跨页切分、UVDoc/网格几何、去影与拇指防护、OCR、PDF/MD、Web UI）
uv run --extra dev pytest -m "not e2e"

# 完整测试套件（含 4K 演示端到端校验）
uv run --extra dev pytest

# 代码检查
uv run --extra dev ruff check src tests scripts
```

## 开源协议

基于 [MIT License](LICENSE) 开源。内置 DejaVu 2.37 字体许可及可选 UVDoc 权重说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。
