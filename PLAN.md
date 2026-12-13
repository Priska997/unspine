# Unspine v0.1

Turn a minute of phone footage into a searchable PDF and a Markdown book, entirely on the user's machine. Start with an overhead view of a bound book on a contrasting desk, upright horizontal text, and at least half a second of rest after each turn. The first thing a reader should see is a curved line of type straighten as they drag the divider. One click should reveal where each sample came from.

The geometry stage can only sample the camera image. Lighting correction changes color, and margin cleanup can replace verified blank paper. Keep these stages separately inspectable. Never reconstruct obscured words or ask a language model to correct them. OCR can still misread visible type. Describe this as “no generated text or imagery” and show uncertain pages for review.

All numbers below are initial implementation settings or release targets. Calibrate them on the synthetic clip and separate phone recordings before claiming measured results.

## 1. Files and ownership

```text
pyproject.toml, uv.lock, .python-version   package, resolved versions, Python 3.12
LICENSE, THIRD_PARTY.md                    MIT and bundled asset notices
README.md, README.zh-CN.md, LAUNCH.md      capture tips, examples, measured claims
SKILL.md                                  agent workflow, local paths, warning handling
src/unspine/
  __init__.py                             package version
  cli.py                                  four commands, validation, Rich and exit codes
  pipeline.py                             stream candidates, process each side, publish job
  frames.py                               orientation, optical flow, focus, adjacent dedup
  spread.py                               paper contour, gutter seam, crop transforms
  geometry.py                             common map validation, remap, overlay, curvature
  uvdoc.py                                local ONNX session and normalized grid adapter
  mesh.py                                 boundary fit, baseline tracks, cylindrical spline
  clean.py                                paper estimate, protected regions, thumb mask
  ocr.py                                  Vision and Tesseract adapters, pixel boxes
  layout.py                               blocks, reading order, figure crops, paragraphs
  manifest.py                             versioned records, revision checks, atomic saves
  export.py                               PDF, Markdown, optional comparison images and cached re-export
  web.py, index.html                      loopback API and self-contained review client
  demo.py                                 original page artwork, camera, renderer, encoder
  assets/fonts/                           DejaVuSans.ttf, DejaVuSerif.ttf and license
  assets/uvdoc/                           grid.onnx, provenance.json and license if cleared
scripts/
  export_uvdoc.py                         maintainer-only checkpoint conversion and parity
  verify_demo.py                          compare output with private test oracle, check assets
tests/
  test_frames.py, test_spread.py           pauses, blur, near duplicates, seam safety
  test_geometry.py, test_clean.py          replay, grid orientation, color, occlusion
  test_ocr.py, test_export.py              coordinate fixtures, selection, Markdown order
  test_web.py, test_demo.py                review transaction and full video acceptance
demo/
  input/book.mp4                          generated camera footage
  reference/                              flat originals, masks, text and timing for tests only
  output/                                 real processing run, frozen for review and trailer
```

Build in three passes. First run a two-page fixture through the deterministic path, OCR and both exporters. Then render the full clip, integrate UVDoc and compare both maps against the same tests. Finish the review UI, verify the installed wheel offline, and freeze the successful demo run. The main developer owns the four documentation files. The skill should run the CLI, inspect warnings, return file paths and ask for a retake when content is covered.

## 2. Packaging and offline operation

Use the following `pyproject.toml` constraints. Pin the local interpreter to `3.12` in `.python-version` and commit the resolved `uv.lock` after testing wheel availability on arm64.

```toml
[build-system]
requires = ["hatchling>=1.27,<2"]
build-backend = "hatchling.build"

[project]
name = "unspine"
version = "0.1.0"
requires-python = ">=3.11,<3.14"
license = "MIT"
dependencies = [
  "numpy>=2.1,<2.3", "scipy>=1.14.1,<1.17",
  "opencv-python-headless>=4.11,<4.13", "pillow>=11.1,<13",
  "onnxruntime>=1.21,<1.25", "pyobjc-framework-Vision>=12.0,<13; sys_platform == 'darwin'",
  "click>=8.1.8,<9", "rich>=13.9,<15", "reportlab>=4.3,<5",
  "fastapi>=0.115.8,<1", "uvicorn>=0.34,<1", "python-multipart>=0.0.20,<1",
]

[project.scripts]
unspine = "unspine.cli:main"

[project.optional-dependencies]
ocr-fallback = ["pytesseract>=0.3.13,<0.4"]
dev = ["pytest>=8.3,<10", "httpx>=0.28,<0.29", "pypdf>=5.3,<7",
       "pypdfium2>=4.30,<6", "ruff>=0.11,<1"]

[tool.hatch.build.targets.wheel]
packages = ["src/unspine"]
```

Install once with `uv sync --extra dev`. On non-Mac systems add `--extra ocr-fallback` and install Tesseract 5 with the desired local language packs. Only demo encoding requires an external FFmpeg with libx264. Use OpenCV's video decoder for normal processing. Ship HTML, fonts, notices and cleared model files as package resources. Keep the demo directory outside the wheel. A source checkout includes a ready-to-review demo, and an installed CLI can create it locally with `unspine demo`.

No network calls, model fetch, remote fonts or telemetry during processing or review. Test with `uv run --offline --frozen` after installation. Keep Torch and ONNX conversion tools in an isolated maintainer environment. Record their exact versions, upstream revision, checkpoint hash, conversion command, opset and final SHA-256 in model provenance.

## 3. Pipeline

Use upright sRGB RGB8 images, top-left origin, x right and y down. Convert BGR at the decoder boundary. Honor rotation metadata exactly once. Pixel centers run from 0 to W−1 and 0 to H−1. Rectangles use half-open pixel edges. Preserve the frame timestamp and crop origin through every stage. Process one spread at a time and keep only the current and pending best full-resolution frames.

### 3.1 Select one sharp frame per pause

1. Sample by presentation time at 10 Hz. Resize grayscale to width 640, exclude the outer 5%, and track up to 300 Shi–Tomasi corners (quality 0.01, minimum gap 8 px) with pyramidal Lucas–Kanade (21 px window, 3 pyramid levels). Reject forward/backward error above 1 px. Subtract the median translation from each vector.
2. Call an interval still when residual flow p80 ≤ 0.85 px, translation ≤ 2.5 px and fewer than 8% of aligned pixels change by more than 20 gray levels. With fewer than 30 tracks require changed area ≤ 3% and median absolute difference ≤ 4. Require three consecutive still intervals (300 ms). Close after two moving intervals, exclude both, and flush at EOF.
3. Rank eligible frames by variance of the 3×3 Laplacian on the inner 90% at width 1280, 8-bit gray, float64 response. Keep the maximum, breaking ties by lower motion then earlier time. Flag scores below 80 as `low-sharpness` and keep the best available pause for review. Never select an isolated sharp frame mid-turn.
4. Compute pHash on the desk-trimmed spread, 32×32 gray DCT, top-left 8×8 excluding DC, threshold at the AC median. Merge adjacent candidates only at Hamming distance ≤ 5/63 **and** aligned 256×256 edge-mask IoU ≥ 0.92. For two blank edge masks use mean absolute difference ≤ 3. Keep the sharper frame. Preserve similar layouts with changed text and nonadjacent revisits.

### 3.2 Locate the spread

On a 1000 px wide preview, combine adaptive paper thresholding and closed Canny edges. Fit a convex outer contour covering ≥ 35% of the frame. Use its quadrilateral to get an upright analysis view. If uncertain, retain the full image and flag `boundary-uncertain`.

Search x/W ∈ [0.35, 0.65] over the central 80% of rows. Compare a central strip of width 0.012W with shoulders at ±0.04W. Score each row by mean shoulder luminance minus center luminance plus 0.25 times the mean absolute horizontal Sobel response on both flanks (scale Sobel by 1/8). Trace the maximum-score seam with a 2 px step limit and a 2-point penalty per lateral pixel. Smooth with a 31-row median.

In `auto`, split when W/H ≥ 1.18, both resulting width/height ratios lie in [0.45, 1.05], and ≥ 65% of rows have a valley depth ≥ 12/255 with opposing flank gradients. Otherwise keep one page and flag ambiguous wide views. Forced `spread` uses the center with a warning if evidence fails. Forced `single` bypasses splitting. Map the seam back to the frame, keep 1.5% of W as overlap on each crop for fitting, and end each final surface at the seam. Reverse acquisition order within each spread for RTL. Never mirror the pixels.

### 3.3 Flatten once and show the actual map

Save the native rectangular camera crop as `raw.png`. Estimate output width and height from opposite boundary arc lengths, capped at 4096 px on the long edge unless explicitly sized. Compose all transforms back to the crop before resampling. Both engines return a dense float32 backward map M of shape H×W×2 in raw pixel centers.

**UVDoc first.** The [MIT upstream](https://github.com/tanguymagne/UVDoc/blob/main/LICENSE) supplies a PyTorch checkpoint. Follow its [demo](https://github.com/tanguymagne/UVDoc/blob/main/demo.py) and [grid convention](https://github.com/tanguymagne/UVDoc/blob/main/utils.py). Verify checkpoint redistribution terms separately before bundling. Export only the 2D head, opset 17, CPU execution. Resize the RGB crop to 488×712, divide by 255 and transpose to float32 [1,3,712,488]. Expect [1,2,45,31] normalized x,y. Validate against upstream on asymmetric fixtures to max grid error 1e−4. Check SHA-256 once per job and reuse one session.

For output center (i,j), interpolate the coarse grid bilinearly at (30i/(W−1), 44j/(H−1)), preserving both endpoints. Convert each normalized pair (gx,gy) to ((gx+1)(Wr−1)/2, (gy+1)(Hr−1)/2) for raw dimensions Wr,Hr. Plain half-pixel resize changes this convention.

**Deterministic mesh.** Fit a homography P from the normalized page rectangle into the raw quadrilateral. In the rectified analysis view, trace the paper's top and bottom and link similarly sized connected components into text rows. Retain tracks spanning ≥ 35% of page width with ≥ 12 glyphs. Reject outliers beyond 2.5 median absolute deviations and fit cubic smoothing splines with knots every 0.1 width. Use normalized coordinates with u measured from spine to outer edge. Reflect the working coordinates of left pages into and out of this convention.

Model a curved inner strip of arc length a followed by flat paper. For angle θ ∈ {0°, 5°, …, 65°}, a ∈ {0.15, 0.25, 0.35, 0.45} and r=a/θ in radians, projected distance is

```text
d(u) = r [sin θ − sin(θ − u/r)]    when u ≤ a
     = r sin θ + u − a               otherwise
x(u) = d(u) / d(1)                   use x=u at θ=0
```

Choose the smallest bend minimizing robust variation of median glyph widths across columns after inverse stretch, using only matched text heights and a 0.02θ² penalty on normalized variance. Use θ=0 for sparse evidence. At x(u), anchor v=0,1 to the two boundary splines. Anchor each row's target v (median outer-half height relative to boundaries) to its observed spline height. Interpolate vertically with monotone PCHIP, skipping crossing tracks and tapering unsupported ends to the boundary fit. Then M[j,i]=P(x(u),y(u,v)) with homogeneous division. Below three usable tracks use boundaries alone and mark low confidence. Report curvature as median p95 absolute line residual from a fitted straight line divided by page height, before and after, or null when unavailable.

**Checks and proof.** Reject nonfinite values, inverted cells, > 0.5% out-of-bounds centers or a map that worsens measured curvature by > 10%. In auto mode fall back from UVDoc to mesh, then to the page homography with a reason. Clamp tiny overshoots before final validation and record their count. Save the final maps as `map.npz` with keys `x,y`. Compute `unwarped[j,i] = bilinear(raw, M[j,i])` using `cv2.remap(raw, x, y, INTER_LINEAR, borderMode=BORDER_REPLICATE)`, with array indexing `x[j,i], y[j,i]`. Require byte-identical replay with the same OpenCV build. No texture prediction, inpainting or lighting adjustment in this image.

For `mesh_overlay.png`, trace 25 columns and 33 rows at rounded, evenly spaced output indices through **every** mapped point onto the untouched raw crop. Draw antialiased cyan #43F4E2 lines at 1.5 px per 1440 px width over a 3 px charcoal keyline, every fourth line brighter. Add amber #FFB54A arrows at every fourth intersection from the planar projection to M when displacement exceeds 4 px. Clip at the crop edge. The overlay illustrates the transformation. The saved map and replay test establish provenance.

### 3.4 Correct illumination and protect content

Estimate illumination in float32 Lab (L in [0,100], signed a,b). At analysis width 1000, mask ink edges, high-chroma graphics and tentative skin. Use the brightest quartile of remaining paper in 32×32 tiles to estimate median background channels B. Interpolate missing tiles from valid neighbors and smooth with σ=20 px. Refine L near the gutter with a 31 px grayscale closing on paper, retaining the broad estimate under ink. Upsample the fields to full size.

```text
gain = clip(96 / max(BL, 30), 0.85, 1.8)
L' = clip(L × gain, 0, 100)
w = clip(1 − hypot(a−Ba, b−Bb) / 32, 0, 1)
(a', b') = (a,b) − w × (Ba,Bb)
```

Limit gain to [0.90,1.15] within illustrations. If < 20% of tiles contain reliable paper, preserve color and flag `lighting-uncertain`. Keep the result before any fill for collision checks. Convert back to sRGB once. Avoid independent channel equalization.

Detect skin on both the original unwarped image and its corrected copy. Start with OpenCV YCrCb Cr 133–180, Cb 75–135, Y ≥ 35 and HSV hue 0–25 or 165–179, S 25–210 (8-bit scales). Close gaps with a 5 px disk at analysis width. Grow connected components from the outer 3% into the **whole** page. Require a rounded, solid edge contact, solidity ≥ 0.75 and area 0.15–8% of page for automatic cleanup. Protect text-line envelopes, page numbers, chart frames, dense edge blocks and colored figures detected independently of skin. Extend partial lines across occlusions using adjacent row margins. Include OCR boxes obtained on the corrected, unfilled page. Dilate protected boxes by 1% of page width.

Only fill if the entire candidate and 3 px feather lie in the outer 12%, clear every protected box, have a low-variance paper collar and a confidently established blank margin. Interpolate the surrounding corrected paper color by a local least-squares plane and feather inward. Save the applied alpha mask. Any plausible thumb crossing content or an uncertain margin stays visible. Record `thumb-over-text`, its rectangle and “Retake this page with your hand clear of the print.” Never fill a clipped piece of an unsafe candidate. Keep overlapping OCR observations for review, exclude them from exported text, and insert the warning at the affected page.

### 3.5 Read once

Use a single `recognize(image, languages) → observations` interface returning line text, confidence [0,1], pixel boxes and optional word boxes. Run on the unfilled normalized page before the final cleanup decision. Filling a verified empty margin leaves all retained text coordinates unchanged.

- **macOS default** uses PyObjC. Inside an autorelease pool per page, encode the upright image as PNG NSData. Construct `Vision.VNImageRequestHandler.alloc().initWithData_options_(data, {})` and `VNRecognizeTextRequest.alloc().init()`. Set `setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)`, `setUsesLanguageCorrection_(False)` and `setRecognitionLanguages_(supportedTags)`. Intersect requested BCP-47 tags with installed languages for the request revision. Invoke `performRequests_error_([request], None)` synchronously off the web event loop. Check success and NSError, then read `results()` and `topCandidates_(1)`. For token rectangles call `boundingBoxForRange_error_` with UTF-16 NSRanges. Keep the line box if word geometry is unavailable.
- Vision normalized bottom-left (x,y,w,h) becomes top-left `[xW,(1−y−h)H,(x+w)W,(1−y)H]`. Clip to the page, preserve floats until raster cropping. A box (0.1,0.7,0.2,0.1) on 1000×2000 maps to [100,400,300,600].
- PyObjC installs through uv and needs no compiler or helper cache at first use. Swift gives typed Vision calls and avoids Python bridge metadata issues, but requires a local toolchain or signed binaries per architecture. Use PyObjC for v0.1 and smoke-test its arm64 wheel and range API on macOS 26.7.3 with Python 3.12 before release.
- **Fallback** uses `pytesseract.image_to_data` with `--psm 3`, local tags such as en-US→eng and zh-Hans→chi_sim, and word confidence divided by 100. Check the executable and trained data first. Auto without any usable engine emits `ocr-unavailable`, an image-only PDF and page image links in Markdown with installation guidance. Explicitly requested unavailable engines fail early. Record the actual engine, language and revision.

### 3.6 Persist and export

Use one UTF-8 `manifest.json` as the review and re-export source. Paths are POSIX relative to its directory. The following is a **schema sketch**. All dimensions are [width,height], times are integer milliseconds, scores are numbers or null, and IDs never change with review order.

```text
schema_version=1, revision, title, source{filename,sha256,width,height,fps,duration_ms},
settings{mode,reading_order,languages,dpi}, warnings[], pages[], exports{revision,pdf,markdown}
pages[]:
  id, spread_id, side(left|right|single), timestamp_ms, crop_xyxy, raw_size, size,
  paths{frame,raw,mesh_overlay,map,unwarped,clean,fill_mask,thumb},
  geometry{engine,model_sha256,clamped_count,fallback_reason},
  metrics{sharpness,curvature_before,curvature_after,paper_L_std_before,
          paper_L_std_after,thumb_removed,ocr_word_count},
  flags[], occlusions[{box,status}], review{order,deleted},
  ocr{engine,revision,languages,lines:[{text,box,confidence,words:[{text,box}],excluded}]},
  blocks[{kind,box,line_indices,figure_path}], figures[{path,box}]
```

Measure both paper standard deviations on the same registered background mask before and after normalization. Store line indices in reading order, count only retained words, and distinguish null OCR from a genuinely blank page. Keep review order a contiguous zero-based permutation including deleted pages. Sort by order and skip deleted pages for both exports. Stage both files in the destination, validate, replace via same-filesystem renames and publish the new export revision last. On failure retain the previous pair or restore it from staged backups. A stale revision disables downloads until re-export.

**PDF.** Use ReportLab alone at runtime. One clean full-resolution page per sheet at s=72/dpi points per pixel. Draw the image at (0,0,W·s,H·s) without downsampling. For each retained word (or whole line when necessary), embed a licensed TrueType font with Unicode mapping and set text render mode 3. With ascent A and descent D in 1000-em units, choose font size 1000·s·(y1−y0)/(A−D), baseline s·(H−y1)−D·size/1000 and horizontal scale 100·s·(x1−x0)/stringWidth(text,font,size) percent. Position x at s·x0. Skip zero-width runs. Preserve spaces and reading order. Use bundled DejaVu for Latin and a local compatible Unicode TTF for missing glyphs. Report missing coverage explicitly and retain the Unicode text in Markdown. Check selection and extraction in a separate PDF reader.

**Markdown.** YAML-quote user strings, keep stable HTML anchors and escape literal markup from OCR. For horizontal text, split at whitespace gutters ≥ 5% width spanning ≥ 60% of a block, order columns by reading direction and lines top to bottom. Join lines within a paragraph when the gap is ≤ 1.5× median line pitch and indentation agrees. Preserve headings, equations, list breaks, punctuation and uncertain hyphens. Crop detected figures from clean pixels, keep captions separate and never invent alt text describing unseen content. Example with a flagged page follows.

```markdown
---
title: "Field Notes on Light"
source: "book.mp4"
pages: 6
reading_order: ltr
ocr: vision
---

<a id="p0003"></a>
## Page 3

> [!warning] [thumb-over-text] Retake this page with your hand clear of the print.

![Figure 1](pages/p0003/figures/f01.png)
```

## 4. CLI contract

```text
uv run unspine process VIDEO [-o DIR] [--mode auto|spread|single] [--reading-order ltr|rtl]
    [--engine auto|uvdoc|mesh] [--model PATH] [--ocr auto|vision|tesseract|none]
    [--lang TAG ...] [--dpi 300] [--page-size WxH] [--compare] [--title TEXT]
uv run unspine ui [DIR] [--port 8765] [--demo-dir demo/output] [--no-browser]
uv run unspine reexport DIR [--title TEXT] [--dpi 300]
uv run unspine demo [--dir demo] [--seed 42] [--video-only] [--engine auto|uvdoc|mesh]
```

Use `--compare` for fixed-canvas trailer assets at the output page size. Default to `./<stem>.unspine/`, auto detection, LTR, auto geometry, auto OCR, en-US and native output size. Repeat `--lang` per language. Re-export inherits persisted settings. Explicit `uvdoc` requires a verified local model, `mesh` skips ONNX initialization and `auto` records fallback reasons. Refuse to overwrite an existing job with `process` or `demo`. Re-export replaces only the derived book files and associated manifest fields.

Show Rich progress on stderr with video time, accepted pauses, page index, engine, OCR words and warnings, then print the manifest and export paths on stdout. Use plain lines without a TTY. Exit 0 for usable output including flagged pages, 2 for invalid arguments or destination, 3 for decode failure or no stable frames, 4 for missing required resources, 5 for processing or export failure and 130 for cancellation. Discard unfinished staging files on cancel.

## 5. Review at 127.0.0.1

FastAPI with one worker and one active processing job. Serve the single packaged HTML file at `/`. Bind loopback only, restrict hosts and write origins, accept uploads via multipart, assign server-side job IDs and serve only manifest-listed files under the job root. No client-supplied filesystem paths. Keep uploaded videos in temporary storage until processing ends. Return a visible local output directory for each job.

| Operation | Response and behavior |
| --- | --- |
| `POST /api/jobs` | Stream video to disk, validate, enqueue in a worker thread, return 202 and ID. Return 409 while busy. |
| `POST /api/demo` | Open a private review copy of the demo with immutable shared image assets and separate manifest and exports. Never change trailer inputs. |
| `GET /api/jobs/{id}` | Poll at 500 ms for stage, progress, warnings and errors. Return manifest when ready. |
| `GET /api/jobs/{id}/files/{path}` | Read an allowlisted asset or current book download. Reject traversal and escaping symlinks. |
| `PATCH /api/jobs/{id}/review` | Submit revision, full ordered ID list and deleted IDs. Reject duplicate, missing or foreign IDs with 422 and stale revisions with 409. Atomically replace manifest under the job lock. |
| `POST /api/jobs/{id}/reexport` | Accept current revision, refuse an empty selection, serialize with edits, return new download links. Never initialize CV or OCR. |

Start with a drop target and **Open demo**. Load an existing DIR immediately. Use graphite #101316, warm ivory #F6F2E9, large serif page numbers, tabular metrics, cyan geometry and amber retake badges. Center a full-height paper view above a horizontal filmstrip. Preview thumbnails first and preload only adjacent full pages. Fit raw and mesh into identical rectangles. Clip clean over raw with a draggable, keyboard-accessible divider and a 50% reset. Mesh replaces the raw layer without moving the divider. Show source time, engine and measured curvature under the image.

Click or arrow through pages. Drag to reorder or use labeled move buttons. Soft-delete with undo and show excluded pages dimmed. Persist each edit, expose stale exports, and show separate PDF and Markdown download buttons after one re-export. On narrow screens keep the divider, warnings and actions reachable above the filmstrip.

## 6. Reproducible phone-video demo

Run `uv run unspine demo --dir demo --seed 42 --video-only`, then `uv run unspine process demo/input/book.mp4 -o demo/output --page-size 1440x1920 --compare --title "Field Notes on Light"`. Plain `unspine demo` runs these two steps in sequence through the same public pipeline. Supply `--engine mesh` to reproduce the lightweight route independent of model availability. The only input from the renderer to processing is the MP4. Never use page IDs, timing, textures, masks or poses from the renderer to select, split or rectify frames. Run the acceptance check with the reference directory unavailable to the processor.

**Artwork.** Draw original English pages at 2880×3840 with Pillow, using vector paths sampled at 2× final resolution, bundled fonts, a 14% outer margin, 11% inner margin, 96 px serif titles and 36 px body type at final scale. Use real explanatory prose (110–160 words per page), a small chapter header, folio, axis units and one caption. Place a distinct searchable phrase in each page's body. Use teal, vermilion and cobalt on lightly textured ivory.

| Spread | Left page | Right page |
| --- | --- | --- |
| 1 | 01 · Inverse square law. Lamp ray diagram, concentric arcs, E = I/r², “radiant intensity”. | 02 · Measuring falloff. Plot E at 1–5 m for I = 100 cd, labeled dots and a small table, “distance from the source”. |
| 2 | 03 · Cosine response. Tilted plane, normal vector and angle arc, E = E₀ cos θ, “angle of incidence”. | 04 · Spectral bands. Three colored wavelength curves over 400–700 nm, “visible spectrum”. This is the color and mesh hero shot. |
| 3 | 05 · Exposure time. Motion trail panels and a logarithmic shutter scale, H = E t, “exposure duration”. | 06 · Sampling light. Sine wave, sample stems and aliased curve, fₛ > 2fₘₐₓ, “sampling frequency”. |

**Surface and camera.** Use physical page width 150 mm, height 200 mm. From the spine let arc length s increase outward. Integrate a tangent angle α(s)=α₀·max(1−s/b,0) with α₀=48–60° and b=38–48 mm. Each side has X=±∫cos α ds, Y=t−100, Z=∫sin α ds, so the gutter sits below both outer leaves. Tessellate at 1 mm across the bend and 4 mm elsewhere. Rotate by pitch 8°, yaw −5° and roll 1.5°, project with focal length 4200 px at 480 mm distance, centered at (1920,1080). Rasterize textured triangles with depth testing and perspective-correct UV interpolation. Check every corner stays in view. Add seeded, low-pass hand motion of ±3 px and ±0.15°, matte walnut desk grain, a thin page stack and subtle sensor noise. Cache static surface projections and stream encoded frames.

**Light and hands.** In linear RGB, multiply albedo by ambient 0.38 plus a warm key (1.0,0.84,0.65) times 0.78·max(0,n·l) with inverse-square falloff relative to the page center. Place the lamp above camera left. Apply a gutter factor 1−0.32·exp(−s/9 mm) and soft contact shadows. Rest a shaded fingertip with a nail and knuckle crease on page 02 at the outer edge, y=72% of height, depth 8% of width and height 13%. Leave blank paper around it. Withdraw before the turn. A separate fixture moves it to 22% depth across a sentence and another across a figure.

**Timing.** Encode 450 frames, 3840×2160, 30 fps, 15 s, H.264 CRF 16, yuv420p, fixed seed and no audio. Hold spreads on [0,4), [5.5,9.5) and [11,15) seconds. Over each 1.5 s turn, lift the right leaf from the outer corner. Rotate its tangent about the binding by π·smoothstep(progress), leading at the free edge and trailing toward the spine. Add a diagonal curl proportional to sin(π·progress), integrate along arc length to preserve paper length, and render the next left page on the reverse with correct orientation. Reveal the next right page underneath. Depth-test the leaf and its moving shadow. Average five subframes over a 1/60 s shutter during motion. Save flat artwork, text blocks, paper and thumb masks, projected control points and exposure intervals under `demo/reference/` for scoring only.

## 7. Trailer asset contract

Freeze a clean six-page LTR run at revision 0. IDs p0001–p0006 follow capture order, with odd pages on the left. Two pages share each full camera frame. No absolute paths, symlinks to reference art, reconstructed beauty shots or guessed metrics. The trailer can ingest the following paths directly.

| Path under `demo/output/` | Exact format |
| --- | --- |
| `manifest.json`, `book.pdf`, `book.md` | Schema 1, six searchable sheets, UTF-8 Markdown with six stable anchors |
| `frames/s0001.png` … `frames/s0003.png` | 3840×2160 upright RGB8 selected frames, no overlays |
| `pages/p0004/raw.png`, `pages/p0004/mesh_overlay.png` | Native crop and matching proof, identical dimensions from `raw_size` |
| `pages/p0004/map.npz` | Two float32 arrays of shape [1920 rows, 1440 columns] indexing that raw crop |
| `pages/p0004/unwarped.png`, `pages/p0004/clean.png` | 1440×1920 RGB8 geometry-only and finished page |
| `pages/p0004/fill_mask.png`, `pages/p0004/thumb.jpg` | 1440×1920 grayscale alpha (zero where untouched), 240×320 sRGB filmstrip |
| `pages/p0004/figures/f01.png` | First detected figure in reading order, native size from its manifest box |
| `compare/p0004/before.png`, `compare/p0004/mesh.png`, `compare/p0004/after.png` | 1440×1920 RGB8 each. Contain raw and proof with the same centered fit and #101316 padding. After is a lossless copy of clean. |

Repeat the page and compare paths for all six IDs. Figures exist only where detected. Both workflows pass `--compare` to the same exporter. It writes the comparison images from the saved page files. The verification script only reads them. Use p0004 for the divider, p0002 for margin cleanup and the three frames for the filmstrip. Read duration, actual page count, timestamps, engine, OCR word counts and curvature from the manifest. Hide null metrics and label synthetic footage. Fail preflight on stale exports, missing required images, mismatched dimensions, missing p0004 chart or an unverified map.

## 8. Release checks

Run `uv run --extra dev pytest -m "not e2e"` for fast fixtures. Run `uv run --extra dev pytest -m e2e` on the target Mac with Vision, once with forced mesh and once with verified UVDoc. Record OS, lockfile, model hash, FFmpeg build, elapsed time and peak memory. Mark missing resources as untested. A skipped engine cannot substantiate a claim about it.

| Check | Acceptance target |
| --- | --- |
| Pause and split | Unit clips cover a final pause, jitter, a sharp moving leaf, repeat pause, same-template text change, single page and RTL. Demo yields three distinct holds, six ordered pages, no turn samples. Each winner reaches ≥ 95% of the best eligible Laplacian score in its reference hold. |
| Geometry | Identity and asymmetric grid tests catch x/y swaps and corner drift. Replay all maps byte-for-byte. No folds. Against independently annotated curved lines, median RMS deviation from a straight fit falls ≥ 50% and ends ≤ 0.35% of page height on text-rich pages. |
| Light and color | On registered paper masks excluding ink and hands, median within-page L standard deviation falls ≥ 40%. Median CIE76 ΔE of saturated chart patches against the flat art ≤ 12. |
| Thumb safety | p0002 removes ≥ 90% of the visible thumb mask with zero fill inside protected content. Text and chart overlap fixtures yield empty fill masks, visible original content, the flag in JSON, Markdown and UI, and no substituted OCR words. |
| Text and PDF | Test the Vision box example and a non-BMP token. Require ≥ 95% aggregate word accuracy (1−WER, case-folded prose, normalized whitespace, excluding equations and occluded spans). Extract each unique phrase on its expected PDF page, compare PDFium word centers to OCR boxes within 0.3 line heights, and verify invisible text leaves the rendered image unchanged. |
| Review and cached export | Load demo, reorder, delete, reload, undo, trigger a stale write, re-export and check both books. Force CV and OCR entry points to raise during re-export. Verify immutable asset hashes, stale download handling and image-only mode. Manually test drag, keyboard slider, mesh registration and warnings at desktop and phone widths. |
| Installation and field trial | Build with `uv build`, install the wheel into a fresh 3.12 environment, disable network and exercise all four commands. Review three independent phone clips covering a paperback, glossy color charts and a warm lamp. Log missed turns, damage to print and false thumb fills. Block release on any protected-content fill. |

## 9. Eight engineering pitfalls

1. **Vision coordinates.** Flipping y without subtracting box height shifts every text line. Check a top-edge word, a bottom-edge word and a rotated video.
2. **Bridge drift.** An installed PyObjC package can still fail on an NSError or NSRange signature. Smoke-test actual recognition and bounding boxes on the target Mac. Fall back to line boxes when only token ranges fail.
3. **Wheel contents.** A source run can hide missing fonts, HTML or ONNX data. Inspect the wheel and run from outside the checkout using package resources.
4. **Channel order.** BGR leakage breaks model input, skin thresholds and chart colors. Pass red and blue patches through decoder, Vision PNG, overlay and PDF.
5. **Model provenance and availability.** A missing, incompatible or unlicensed conversion must never cause a runtime download. Verify the local artifact and surface any fallback in the manifest and UI.
6. **PDF alignment.** Font ascent, missing glyphs and reader-specific extraction can make selectable text drift. Test a second reader, mixed scripts and zoomed selection over the image.
7. **Color and occlusion.** A peach chart may resemble skin, and local whitening can erase pale ink. Protect figures before filling, retain the unwarped source and test a skin-colored border illustration.
8. **Synthetic bias.** A matching bend model can overstate performance. Vary curl, lamp and timing on held-out seeds, then compare actual phone footage. Report synthetic and real observations separately.
