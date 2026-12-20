# Unspine

**把一段翻书视频转成可搜索的 PDF 和带插图的 Markdown。** Unspine 在本机选出翻页间隙的清晰画面，沿书脊分开左右两页，再把弯曲的文字拉直。

[English](README.md) | 简体中文 · [快速上手](#快速上手) · [MIT 许可](LICENSE)

[下载 v0.1.0 六页样书（ZIP，20.5 MiB）](https://github.com/Priska997/unspine/releases/download/v0.1.0/Unspine-Field-Notes-on-Light.zip)。完整解压后，打开 `book.pdf` 搜索 `visible spectrum`，会定位到第 4 页。再用 Markdown 阅读器打开 `book.md`，可以看到同一张彩色光谱图。六张插图都在 `pages/` 里，请把这个文件夹和 `book.md` 放在同一目录。

[演示视频](demo/launch.mp4)和样书来自同一段 15 秒的 4K 合成动画，书名是《Field Notes on Light》。

![Unspine 展平合成样书的页面，导出 PDF 和 Markdown](demo/launch.gif)

## 快速上手

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Git。项目默认使用 Python 3.12，支持 3.11 到 3.13。第一次运行 `uv run` 会按需下载 Python 和项目依赖。

**生成演示视频**需要带 `libx264` 编码器的 [FFmpeg](https://ffmpeg.org/download.html)，并且能在终端运行 `ffmpeg`。macOS 上可以用 Homebrew 安装，运行 `brew install ffmpeg`。处理已有视频时，Unspine 用 OpenCV 解码，无需单独安装 FFmpeg 命令行工具。

macOS 默认用 Apple Vision 识别文字。Linux 和 Windows 用户请安装 Tesseract 5 和英文语言包（`eng`），把 `tesseract` 加到 PATH，并把下面的 `uv run unspine` 换成 `uv run --extra ocr-fallback unspine`。没有可用的 OCR 引擎时，PDF 只有页面图片，无法搜索文字。

### 生成样书并打开校对页

```bash
git clone https://github.com/Priska997/unspine.git
cd unspine
uv run unspine demo --engine mesh
uv run unspine ui
```

等样书生成完毕，再启动校对页。在 [127.0.0.1:8765](http://127.0.0.1:8765/) 点击 **Open Demo**，打开样书副本。选中第 4 页，拖动分隔线对比展平前后的光谱图，按 **M** 查看采样网格，按 **R** 让分隔线回到中间。

生成的视频在 `demo/input/book.mp4`，样书在 `demo/output/`。下次只需运行 `uv run unspine ui`，生成命令会拒绝覆盖非空的输出目录。下载的 ZIP 包含阅读用的文件，交互校对还需要本地生成的原始帧和采样网格。

### 处理自己的视频

从正上方拍摄，把书放在与纸张颜色反差明显的桌面上。让四角都留在画面里，每次翻页后停稳至少半秒，手指避开正文和插图。

```bash
uv run unspine process book.mp4 -o my-book --title "光学笔记"
uv run unspine ui my-book
```

输出目录要用新目录或空目录。在校对页里可以对照原图检查 OCR 文字、调整页序、删页或撤销删除。点击 **Re-export** 会用已保存的页面重新导出，无需再跑 OCR。网页上的 Markdown 按钮只下载文本文件。要保留插图，请一起复制 `my-book/book.md` 和 `my-book/pages/`。

也可以在命令行修改书名和打印分辨率后重新导出。

```bash
uv run unspine reexport my-book --title "光学笔记修订版" --dpi 300
```

| `process` 参数 | 用法 |
| --- | --- |
| `--mode auto\|spread\|single` | 自动检测跨页、强制切分双页或每帧只保留一页。 |
| `--reading-order rtl` | 先读右页，图像方向不变。默认从左往右读。 |
| `--engine auto\|uvdoc\|mesh` | 复现演示请用 `mesh`。本版不附带 UVDoc 权重，可用 `--model PATH` 指定可信的本地 ONNX 模型。 |
| `--ocr auto\|vision\|tesseract\|none` | 选择 OCR 引擎或关闭识别。识别多种语言时可重复指定，如 `--lang en-US --lang zh-Hans`。 |
| `--compare` | 把原图、网格和处理后的对比图保存到 `compare/`。 |

通过 Codex 或 Claude Code 使用 Unspine 的步骤见 [SKILL.md](SKILL.md)。

## 如何展平书页

Unspine 通过画面运动找到翻页间隙，选出清晰的一帧，再沿书脊切分左右两页。每一页的 `pages/<id>/map.npz` 记录展平时从原图的哪个位置取样。OpenCV 用 `cv2.remap` 按这张表展平书页，之后再校正光照、处理页边。

![合成样书第 4 页的原图、采样网格和处理结果](docs/proof-p0004.jpg)

第 2 页模拟了手指压在空白页边的情况。Unspine 用周围纸张的颜色填补被遮住的白边。检测到手指压住正文或插图时，它会标记 `thumb-over-text`，导出时跳过重叠的 OCR 行。请移开手指，重拍这一页。

![合成样书第 2 页的页边处理前后对比](docs/thumb-p0002.jpg)

OCR 可能会读错公式和图注。样书第 1 页的图注就有识别错误，引用前请对照页面图片。拍摄时的反光、过紧的装订和运动模糊也会影响结果。

## 开发与测试

在仓库根目录运行快速测试和代码检查。

```bash
uv run --extra dev pytest -m "not e2e"
uv run --extra dev ruff check src tests scripts
```

完整测试会逐页搜索 PDF 里的六组关键词，并用保存的采样网格重建展平图。新克隆的仓库没有生成文件，直接运行 pytest 会跳过这项检查。在有 Apple Vision 和 FFmpeg 的 Mac 上，从新仓开始运行下面两条命令。如果已经按上文生成样书，只需运行第二条。

```bash
uv run unspine demo --engine mesh
uv run --extra dev pytest -rs
```

运行 `uv run --extra dev python scripts/verify_demo.py` 可查看逐页报告。[设计说明](PLAN.md) 中列出的是验收目标。这里用的是合成样书，手机实拍效果需要单独验证。

## 开源许可

Unspine 采用 [MIT 许可](LICENSE)。内置 DejaVu 字体和可选 UVDoc 转换工具的说明见 [第三方声明](THIRD_PARTY.md)。
