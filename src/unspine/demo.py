"""Reproducible 4K synthetic phone-video generator ('Field Notes on Light') for demo & verification."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .manifest import atomic_write_json, get_font_path

# Editorial palette
PAPER_IVORY = (248, 244, 234)
INK_CHARCOAL = (26, 30, 35)
INK_MUTED = (92, 99, 108)
ACCENT_TEAL = (14, 124, 123)
ACCENT_VERMILION = (214, 73, 51)
ACCENT_COBALT = (31, 90, 166)
GRID_LIGHT = (214, 208, 196)


@dataclass
class PageArtSpec:
    page_num: int
    side: str  # "left" | "right"
    chapter: str
    title: str
    unique_phrase: str
    equation: str
    prose_paragraphs: list[str]
    caption: str


PAGE_SPECS: list[PageArtSpec] = [
    PageArtSpec(
        page_num=1,
        side="left",
        chapter="CHAPTER I · PROPAGATION",
        title="01 · Inverse Square Law",
        unique_phrase="radiant intensity",
        equation="E = I / r^2",
        prose_paragraphs=[
            (
                "A compact lamp radiates energy outward across expanding spherical shells. "
                "When the distance from the filament doubles, the same beam spreads across four "
                "times the surface area. Consequently, the illuminance arriving on a flat sheet "
                "falls in proportion to the square of the separation, linking local brightness "
                "directly to the source radiant intensity."
            ),
            (
                "In overhead book photography, this geometric falloff creates an uneven pool of "
                "warm light whenever a desk lamp sits close to one corner of the spread. Because "
                "the luminance varies smoothly across blank paper, dividing by the estimated paper "
                "field restores uniform contrast without inventing any synthetic ink."
            ),
        ],
        caption="Figure 1. Spherical wavefronts from a point lamp showing 1x, 4x, and 9x area expansion.",
    ),
    PageArtSpec(
        page_num=2,
        side="right",
        chapter="CHAPTER I · PROPAGATION",
        title="02 · Measuring Falloff",
        unique_phrase="distance from the source",
        equation="I = 100 cd   ->   E(r) = 100 / r^2 lux",
        prose_paragraphs=[
            (
                "Direct bench measurements confirm the inverse square curve cleanly across "
                "ordinary studio distances. Using a calibrated reference lamp rated at one "
                "hundred candela, a handheld meter records one hundred lux at one meter, "
                "dropping sharply to twenty-five lux at two meters as the distance from the "
                "source increases along the optical bench."
            ),
            (
                "Notice how steeply the slope flattens beyond three meters. Raising a reading "
                "lamp even twenty centimeters higher above an open paperback greatly reduces "
                "the left-to-right brightness gradient across both pages before a single pixel "
                "is captured by the phone sensor."
            ),
        ],
        caption="Figure 2. Measured illuminance E in lux from 1 m to 5 m for a 100 cd reference lamp.",
    ),
    PageArtSpec(
        page_num=3,
        side="left",
        chapter="CHAPTER II · GEOMETRY",
        title="03 · Cosine Response",
        unique_phrase="angle of incidence",
        equation="E = E0 cos(theta)",
        prose_paragraphs=[
            (
                "Paper rarely lies perfectly perpendicular to an overhead lamp. Near the bound "
                "gutter of a thick paperback, each leaf bends sharply downward toward the spine. "
                "Because a tilted patch intercepts a narrower cross-section of incoming rays, "
                "its received flux scales with the cosine of the angle of incidence between the "
                "surface normal and the light direction."
            ),
            (
                "This same surface tilt compresses horizontal letter widths near the spine in "
                "perspective projection. Recovering the underlying cylindrical profile lets us "
                "resample each curved row back onto a flat coordinate grid using pure geometric "
                "interpolation from the original camera pixels."
            ),
        ],
        caption="Figure 3. Tilted page patch with surface normal n, incident beam, and angle theta.",
    ),
    PageArtSpec(
        page_num=4,
        side="right",
        chapter="CHAPTER II · COLOR & SPECTRUM",
        title="04 · Spectral Bands",
        unique_phrase="visible spectrum",
        equation="lambda in [400 nm, 700 nm]",
        prose_paragraphs=[
            (
                "Warm tungsten desk lamps emit far more long-wavelength red and amber energy "
                "than short-wavelength blue light. Across the visible spectrum from four hundred "
                "to seven hundred nanometers, that warm cast shifts neutral white paper into a "
                "yellow gradient while leaving saturated diagram inks clearly separated in "
                "perceptual chroma space."
            ),
            (
                "Naive threshold binarization destroys color plots, whereas naive per-channel "
                "histogram stretching washes out cobalt, teal, and vermilion curves. Estimating "
                "illumination strictly on blank paper tiles in CIE Lab neutralizes the yellow "
                "cast on margins while preserving original ink hues inside every chart."
            ),
        ],
        caption="Figure 4. Three primary spectral response curves spanning 400 to 700 nm.",
    ),
    PageArtSpec(
        page_num=5,
        side="left",
        chapter="CHAPTER III · CAPTURE",
        title="05 · Exposure Time",
        unique_phrase="exposure duration",
        equation="H = E * t",
        prose_paragraphs=[
            (
                "Every video frame integrates light over a finite shutter window. Total sensor "
                "exposure equals the product of scene illuminance and exposure duration. Under "
                "indoor desk lighting, phones typically open the shutter to one-sixtieth or "
                "one-thirtieth of a second, which renders a turning leaf as an unreadable smear "
                "of overlapping trajectories."
            ),
            (
                "Rather than asking a generative network to hallucinate letters out of motion "
                "blur, a video scanner tracks dense optical flow across consecutive frames. By "
                "waiting for each half-second pause after a page settles and picking the single "
                "sharpest Laplacian peak, crisp typography arrives straight from optics."
            ),
        ],
        caption="Figure 5. Motion-blur trail comparison and logarithmic shutter speed scale.",
    ),
    PageArtSpec(
        page_num=6,
        side="right",
        chapter="CHAPTER III · CAPTURE",
        title="06 · Sampling Light",
        unique_phrase="sampling frequency",
        equation="fs > 2 * fmax",
        prose_paragraphs=[
            (
                "Digital imaging replaces a continuous optical field with discrete samples on "
                "a rectangular pixel lattice. To represent fine serifs, subscripts, and narrow "
                "diagram lines without moire distortion, the spatial sampling frequency must "
                "exceed twice the highest spatial detail present on the printed page."
            ),
            (
                "Composing perspective rectification, spline unwarping, and cylindrical spine "
                "expansion into a single backward-mapping pass avoids stacked resampling blur. "
                "Each final pixel samples the raw camera frame exactly once, preserving crisp "
                "glyph edges for native offline optical character recognition."
            ),
        ],
        caption="Figure 6. Continuous waveform, discrete sample stems, and aliased reconstruction.",
    ),
]


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_figure_for_page(
    draw: ImageDraw.ImageDraw,
    page_num: int,
    box: tuple[int, int, int, int],
    font_label: ImageFont.FreeTypeFont,
    font_small: ImageFont.FreeTypeFont,
) -> dict[str, Any]:
    """Draw crisp 2x-supersampled technical illustrations & charts directly with Pillow vectors."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    meta: dict[str, Any] = {"box_2x": [x0, y0, x1, y1], "color_patches_1x": []}

    # Subtle inset card frame with ivory-white background
    draw.rounded_rectangle([x0, y0, x1, y1], radius=20, fill=(253, 251, 246), outline=(196, 190, 178), width=4)

    if page_num == 1:
        # Inverse square law: lamp source on left + concentric arcs + 1x, 4x, 9x rays
        sx = x0 + int(bw * 0.14)
        sy = y0 + int(bh * 0.52)
        radii = [int(bw * 0.22), int(bw * 0.44), int(bw * 0.66)]
        # Diverging beam cone
        ang_top, ang_bot = -0.34, 0.34
        for ang in np.linspace(ang_top, ang_bot, 5):
            ex = sx + int(radii[-1] * 1.08 * math.cos(ang))
            ey = sy + int(radii[-1] * 1.08 * math.sin(ang))
            draw.line([(sx, sy), (ex, ey)], fill=(214, 174, 102), width=4)

        arc_colors = [ACCENT_VERMILION, ACCENT_TEAL, ACCENT_COBALT]
        labels = ["r = 1 m (1x area)", "r = 2 m (4x area)", "r = 3 m (9x area)"]
        for idx, (rad, col, lbl) in enumerate(zip(radii, arc_colors, labels)):
            draw.arc(
                [sx - rad, sy - rad, sx + rad, sy + rad],
                start=math.degrees(ang_top) - 4,
                end=math.degrees(ang_bot) + 4,
                fill=col,
                width=10,
            )
            # Small shaded patch grid representing area scaling
            px = sx + int(rad * 0.96)
            patch_h = int(42 * (idx + 1))
            patch_w = int(26 * (idx + 1))
            draw.rectangle(
                [px - patch_w // 2, sy - patch_h // 2, px + patch_w // 2, sy + patch_h // 2],
                outline=col,
                width=5,
            )
            draw.text((px - 80, sy + int(rad * 0.42) + 20), lbl, fill=col, font=font_small)

        # Glowing lamp icon
        draw.ellipse([sx - 34, sy - 34, sx + 34, sy + 34], fill=(250, 210, 120), outline=ACCENT_VERMILION, width=6)
        draw.ellipse([sx - 16, sy - 16, sx + 16, sy + 16], fill=(255, 248, 220))
        draw.text((sx - 56, sy + 52), "Source I", fill=INK_CHARCOAL, font=font_label)

    elif page_num == 2:
        # Plot E(r) = 100 / r^2 at r = 1..5 m + compact side table
        px0 = x0 + int(bw * 0.13)
        px1 = x0 + int(bw * 0.64)
        py0 = y0 + int(bh * 0.14)
        py1 = y0 + int(bh * 0.80)
        pw, ph = px1 - px0, py1 - py0

        # Grid & axes
        for val in (0, 25, 50, 75, 100):
            yy = py1 - int(ph * (val / 100.0))
            draw.line([(px0, yy), (px1, yy)], fill=GRID_LIGHT, width=3)
            draw.text((px0 - 110, yy - 20), f"{val}", fill=INK_MUTED, font=font_small)
        for r_m in range(1, 6):
            xx = px0 + int(pw * ((r_m - 0.6) / 4.8))
            draw.line([(xx, py0), (xx, py1)], fill=GRID_LIGHT, width=3)
            draw.text((xx - 16, py1 + 16), f"{r_m}m", fill=INK_MUTED, font=font_small)
        draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=INK_CHARCOAL, width=6)
        draw.text((px0 - 110, py0 - 58), "E (lux)", fill=INK_CHARCOAL, font=font_small)
        draw.text((px0 + pw // 2 - 110, py1 + 66), "Distance r (m)", fill=INK_CHARCOAL, font=font_small)

        # Smooth cobalt curve
        pts = []
        for r_val in np.linspace(1.0, 5.0, 120):
            ev = 100.0 / (r_val ** 2)
            xx = px0 + pw * ((r_val - 0.6) / 4.8)
            yy = py1 - ph * (ev / 100.0)
            pts.append((xx, yy))
        draw.line(pts, fill=ACCENT_COBALT, width=10)

        # Labeled vermilion points
        table_rows = [(1, 100.0), (2, 25.0), (3, 11.1), (4, 6.3), (5, 4.0)]
        for r_m, ev in table_rows:
            xx = int(round(px0 + pw * ((r_m - 0.6) / 4.8)))
            yy = int(round(py1 - ph * (ev / 100.0)))
            draw.ellipse([xx - 15, yy - 15, xx + 15, yy + 15], fill=ACCENT_VERMILION, outline=(255, 255, 255), width=4)
            draw.text((xx + 18, yy - 34), f"{ev:g}", fill=ACCENT_VERMILION, font=font_small)

        # Compact table on right
        tx0 = x0 + int(bw * 0.69)
        ty0 = py0 + 20
        tw = int(bw * 0.27)
        row_h = int(ph * 0.14)
        draw.rectangle([tx0, ty0, tx0 + tw, ty0 + row_h], fill=ACCENT_TEAL)
        draw.text((tx0 + 24, ty0 + 18), "r (m)", fill=(255, 255, 255), font=font_small)
        draw.text((tx0 + tw // 2 + 12, ty0 + 18), "E (lux)", fill=(255, 255, 255), font=font_small)
        for i, (r_m, ev) in enumerate(table_rows, start=1):
            ry = ty0 + i * row_h
            bg = (242, 239, 231) if i % 2 == 0 else (253, 251, 246)
            draw.rectangle([tx0, ry, tx0 + tw, ry + row_h], fill=bg, outline=GRID_LIGHT, width=2)
            draw.text((tx0 + 36, ry + 18), f"{r_m}", fill=INK_CHARCOAL, font=font_small)
            draw.text((tx0 + tw // 2 + 20, ry + 18), f"{ev:5.1f}", fill=INK_CHARCOAL, font=font_small)

    elif page_num == 3:
        # Cosine response: tilted plane, normal vector n, incident light beam, angle arc theta
        cx = x0 + int(bw * 0.50)
        cy = y0 + int(bh * 0.68)
        plane_len = int(bw * 0.34)
        tilt = math.radians(24)
        p_left = (cx - int(plane_len * math.cos(tilt)), cy + int(plane_len * math.sin(tilt)))
        p_right = (cx + int(plane_len * math.cos(tilt)), cy - int(plane_len * math.sin(tilt)))

        # Tilted paper slab
        slab_dx, slab_dy = int(28 * math.sin(tilt)), int(28 * math.cos(tilt))
        poly = [p_left, p_right, (p_right[0] + slab_dx, p_right[1] + slab_dy), (p_left[0] + slab_dx, p_left[1] + slab_dy)]
        draw.polygon(poly, fill=(224, 232, 242), outline=INK_CHARCOAL, width=5)

        # Normal vector n (perpendicular to plane)
        n_len = int(bh * 0.48)
        nx = cx - int(n_len * math.sin(tilt))
        ny = cy - int(n_len * math.cos(tilt))
        draw.line([(cx, cy), (nx, ny)], fill=ACCENT_COBALT, width=10)
        draw.polygon([(nx, ny), (nx + 28, ny + 26), (nx - 16, ny + 38)], fill=ACCENT_COBALT)
        draw.text((nx - 140, ny - 20), "Normal n", fill=ACCENT_COBALT, font=font_label)

        # Incident light ray (from upper right)
        ray_ang = math.radians(-26)
        rx = cx - int(n_len * 1.05 * math.sin(ray_ang))
        ry = cy - int(n_len * 1.05 * math.cos(ray_ang))
        draw.line([(rx, ry), (cx, cy)], fill=ACCENT_VERMILION, width=10)
        # Parallel helper rays
        for off in (-85, 85):
            draw.line([(rx + off, ry), (cx + off, cy)], fill=(238, 175, 160), width=5)
        draw.text((rx - 40, ry - 52), "Incident Light", fill=ACCENT_VERMILION, font=font_label)

        # Angle arc theta between normal and incident ray
        ar = 150
        draw.arc([cx - ar, cy - ar, cx + ar, cy + ar], start=-114, end=-64, fill=ACCENT_TEAL, width=10)
        draw.text((cx - 18, cy - ar - 56), "theta", fill=ACCENT_TEAL, font=font_label)

        # Projected footprint annotation (clear of tilted slab!)
        draw.text((x0 + int(bw * 0.48), y1 - 86), "Projected area = A cos(theta)", fill=INK_MUTED, font=font_label)

    elif page_num == 4:
        # HERO COLOR SHOT: Spectral bands 400-700 nm with 3 vibrant curves + color swatches for ΔE verification
        px0 = x0 + int(bw * 0.13)
        px1 = x0 + int(bw * 0.94)
        py0 = y0 + int(bh * 0.15)
        py1 = y0 + int(bh * 0.78)
        pw, ph = px1 - px0, py1 - py0

        # Grid lines
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = py1 - int(ph * frac)
            draw.line([(px0, yy), (px1, yy)], fill=GRID_LIGHT, width=3)
            draw.text((px0 - 110, yy - 18), f"{frac:.2f}", fill=INK_MUTED, font=font_small)
        for wl in range(400, 701, 50):
            xx = px0 + int(pw * ((wl - 400.0) / 300.0))
            draw.line([(xx, py0), (xx, py1)], fill=GRID_LIGHT, width=3)
            draw.text((xx - 34, py1 + 18), f"{wl}", fill=INK_MUTED, font=font_small)

        draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=INK_CHARCOAL, width=6)
        draw.text((px0 - 110, py0 - 58), "Relative Flux", fill=INK_CHARCOAL, font=font_small)
        draw.text((px0 + pw // 2 - 140, py1 + 66), "Wavelength (nm)", fill=INK_CHARCOAL, font=font_small)

        curves = [
            ("Blue 455 nm", 455.0, 28.0, 0.88, ACCENT_COBALT, (190, 212, 240)),
            ("Green 540 nm", 540.0, 36.0, 0.96, ACCENT_TEAL, (186, 230, 228)),
            ("Red 625 nm", 625.0, 34.0, 0.92, ACCENT_VERMILION, (246, 204, 194)),
        ]
        wls = np.linspace(400.0, 700.0, 240)
        for _name, mu, sig, amp, col, fill_tint in curves:
            ys = amp * np.exp(-0.5 * ((wls - mu) / sig) ** 2)
            poly = [(px0, py1)]
            line_pts = []
            for wl, yv in zip(wls, ys):
                xx = px0 + pw * ((wl - 400.0) / 300.0)
                yy = py1 - ph * yv
                poly.append((xx, yy))
                line_pts.append((xx, yy))
            poly.append((px1, py1))
            draw.polygon(poly, fill=fill_tint)
            draw.line(line_pts, fill=col, width=12)

        # Crisp saturated legend swatches cleanly positioned above peaks (also recorded in reference for CIE76 ΔE!)
        lx = px0 + 36
        ly = y0 + 28
        for idx, (name, _mu, _sig, _amp, col, _fill) in enumerate(curves):
            sx0 = lx + idx * int(pw * 0.32)
            sy0 = ly
            sw, sh = 56, 40
            draw.rectangle([sx0, sy0, sx0 + sw, sy0 + sh], fill=col, outline=INK_CHARCOAL, width=3)
            draw.text((sx0 + sw + 16, sy0 + 2), name, fill=INK_CHARCOAL, font=font_small)
            meta["color_patches_1x"].append(
                {
                    "name": name,
                    "rgb": list(col),
                    "box_1x": [sx0 // 2, sy0 // 2, (sx0 + sw) // 2, (sy0 + sh) // 2],
                }
            )

    elif page_num == 5:
        # Exposure time: 3 motion trail panels + logarithmic shutter scale
        gap = 36
        pad = 44
        panel_w = (bw - 2 * pad - 2 * gap) // 3
        panel_h = int(bh * 0.56)
        py0 = y0 + 40
        specs = [
            ("1/1000 s", 16, ACCENT_TEAL, "Crisp hold"),
            ("1/60 s", 110, ACCENT_COBALT, "Mild streak"),
            ("1/4 s", 240, ACCENT_VERMILION, "Page turn blur"),
        ]
        for idx, (lbl, trail, col, note) in enumerate(specs):
            px = x0 + pad + idx * (panel_w + gap)
            draw.rounded_rectangle([px, py0, px + panel_w, py0 + panel_h], radius=14, fill=(241, 238, 230), outline=GRID_LIGHT, width=4)
            cy = py0 + panel_h // 2
            cx0 = px + 60
            # Draw motion streak pill
            draw.rounded_rectangle([cx0, cy - 26, min(px + panel_w - 40, cx0 + trail + 52), cy + 26], radius=26, fill=col)
            draw.ellipse([cx0 + 6, cy - 20, cx0 + 46, cy + 20], fill=(255, 255, 255))
            draw.text((px + 28, py0 + 24), lbl, fill=INK_CHARCOAL, font=font_label)
            draw.text((px + 28, py0 + panel_h - 62), note, fill=INK_MUTED, font=font_small)

        # Logarithmic shutter scale bar underneath
        sy = y0 + int(bh * 0.78)
        sx0, sx1 = x0 + pad, x1 - pad
        draw.line([(sx0, sy), (sx1, sy)], fill=INK_CHARCOAL, width=8)
        ticks = ["1/1000", "1/250", "1/60", "1/15", "1/4 s"]
        for i, tk in enumerate(ticks):
            tx = sx0 + int((sx1 - sx0) * (i / (len(ticks) - 1)))
            draw.line([(tx, sy - 20), (tx, sy + 20)], fill=ACCENT_COBALT if i < 3 else ACCENT_VERMILION, width=7)
            draw.text((tx - 46, sy + 28), tk, fill=INK_CHARCOAL, font=font_small)

    elif page_num == 6:
        # Sampling light: continuous cobalt sine wave, teal sample stems + vermilion dots, dashed aliased curve
        px0 = x0 + int(bw * 0.11)
        px1 = x0 + int(bw * 0.95)
        py0 = y0 + int(bh * 0.16)
        py1 = y0 + int(bh * 0.80)
        pw, ph = px1 - px0, py1 - py0
        cy = (py0 + py1) // 2
        amp = int(ph * 0.36)

        draw.line([(px0, cy), (px1, cy)], fill=GRID_LIGHT, width=4)
        draw.line([(px0, py0), (px0, py1)], fill=INK_CHARCOAL, width=6)

        ts = np.linspace(0.0, 1.0, 320)
        # True high-frequency sine wave (3 cycles)
        true_pts = [(px0 + pw * t, cy - amp * math.sin(2.0 * math.pi * 3.0 * t)) for t in ts]
        draw.line(true_pts, fill=ACCENT_COBALT, width=10)

        # Aliased low-frequency reconstruction (1 cycle, opposite phase, matching sample points at 4 samples/span!)
        alias_pts = [(px0 + pw * t, cy + amp * math.sin(2.0 * math.pi * 1.0 * t)) for t in ts]
        for i in range(0, len(alias_pts) - 6, 12):
            draw.line(alias_pts[i : i + 7], fill=ACCENT_VERMILION, width=8)

        # Sample stems at 8 evenly spaced intervals (fs < 2*fmax -> exact aliasing at intersections)
        for k in range(1, 8):
            tk = k / 8.0
            sx = int(round(px0 + pw * tk))
            sy = int(round(cy - amp * math.sin(2.0 * math.pi * 3.0 * tk)))
            draw.line([(sx, cy), (sx, sy)], fill=ACCENT_TEAL, width=6)
            draw.ellipse([sx - 14, sy - 14, sx + 14, sy + 14], fill=ACCENT_VERMILION, outline=(255, 255, 255), width=4)

        draw.text((px0 + 24, py0 + 8), "True signal (3 cycles)", fill=ACCENT_COBALT, font=font_small)
        draw.text((px0 + int(pw * 0.45), py0 + 8), "Aliased fit (dashed)", fill=ACCENT_VERMILION, font=font_small)
        draw.text((px0 + pw // 2 - 120, py1 + 26), "Spatial Coordinate x", fill=INK_CHARCOAL, font=font_small)

    return meta


def render_page_artwork(spec: PageArtSpec, seed: int = 42) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw a high-resolution 2880x3840 original page and return (rgb_2x, metadata)."""
    W, H = 2880, 3840
    rng = np.random.default_rng(seed + spec.page_num * 97)

    # Lightly textured warm ivory paper
    base = np.empty((H, W, 3), dtype=np.float32)
    base[:, :] = PAPER_IVORY
    grain = rng.normal(0.0, 2.2, size=(H // 4, W // 4, 1)).astype(np.float32)
    grain_up = cv2.resize(grain, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]
    base = np.clip(base + grain_up, 0, 255).astype(np.uint8)

    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    font_serif_bold = ImageFont.truetype(str(get_font_path("DejaVuSerif-Bold.ttf")), 152)
    font_chapter = ImageFont.truetype(str(get_font_path("DejaVuSans-Bold.ttf")), 44)
    font_body = ImageFont.truetype(str(get_font_path("DejaVuSans.ttf")), 68)
    font_eq = ImageFont.truetype(str(get_font_path("DejaVuSansMono.ttf")), 72)
    font_caption = ImageFont.truetype(str(get_font_path("DejaVuSerif.ttf")), 52)
    font_label = ImageFont.truetype(str(get_font_path("DejaVuSans-Bold.ttf")), 48)
    font_small = ImageFont.truetype(str(get_font_path("DejaVuSans.ttf")), 40)

    # 14% outer margin, 11% inner margin
    if spec.side == "left":
        left_m = int(W * 0.14)
        right_m = int(W * 0.11)
    else:
        left_m = int(W * 0.11)
        right_m = int(W * 0.14)

    text_w = W - left_m - right_m

    # Running chapter header + subtle rule
    y_cur = int(H * 0.068)
    draw.text((left_m, y_cur), spec.chapter, fill=ACCENT_TEAL, font=font_chapter)
    folio_txt = f"{spec.page_num:02d}"
    fb = draw.textbbox((0, 0), folio_txt, font=font_chapter)
    draw.text((W - right_m - (fb[2] - fb[0]), y_cur), folio_txt, fill=INK_MUTED, font=font_chapter)
    draw.line([(left_m, y_cur + 64), (W - right_m, y_cur + 64)], fill=GRID_LIGHT, width=4)

    # Title
    y_cur = int(H * 0.11)
    draw.text((left_m, y_cur), spec.title, fill=INK_CHARCOAL, font=font_serif_bold)
    y_cur += 210

    # Paragraph 1
    p1_lines = _wrap_text(draw, spec.prose_paragraphs[0], font_body, text_w)
    for ln in p1_lines:
        draw.text((left_m, y_cur), ln, fill=INK_CHARCOAL, font=font_body)
        y_cur += 98

    # Equation band
    y_cur += 36
    eq_b = draw.textbbox((0, 0), spec.equation, font=font_eq)
    eq_w = eq_b[2] - eq_b[0]
    eq_x = left_m + max(0, (text_w - eq_w) // 2)
    draw.rounded_rectangle(
        [left_m + 60, y_cur - 22, W - right_m - 60, y_cur + 104],
        radius=16,
        fill=(240, 235, 224),
        outline=GRID_LIGHT,
        width=3,
    )
    draw.text((eq_x, y_cur), spec.equation, fill=ACCENT_COBALT, font=font_eq)
    y_cur += 164

    # Figure block
    fig_h = int(H * 0.305)
    fig_box = (left_m, y_cur, W - right_m, y_cur + fig_h)
    fig_meta = _draw_figure_for_page(draw, spec.page_num, fig_box, font_label, font_small)
    y_cur += fig_h + 34

    # Caption
    cap_lines = _wrap_text(draw, spec.caption, font_caption, text_w)
    for ln in cap_lines:
        draw.text((left_m, y_cur), ln, fill=INK_MUTED, font=font_caption)
        y_cur += 72

    # Paragraph 2
    y_cur += 44
    p2_lines = _wrap_text(draw, spec.prose_paragraphs[1], font_body, text_w)
    for ln in p2_lines:
        draw.text((left_m, y_cur), ln, fill=INK_CHARCOAL, font=font_body)
        y_cur += 98

    # Subtle bottom page folio
    bot_folio = f"Field Notes on Light  ·  Page {spec.page_num}"
    bb = draw.textbbox((0, 0), bot_folio, font=font_small)
    draw.text((left_m + (text_w - (bb[2] - bb[0])) // 2, int(H * 0.925)), bot_folio, fill=INK_MUTED, font=font_small)

    rgb_2x = np.asarray(img, dtype=np.uint8)
    meta = {
        "page_num": spec.page_num,
        "side": spec.side,
        "title": spec.title,
        "unique_phrase": spec.unique_phrase,
        "prose": " ".join(spec.prose_paragraphs),
        "caption": spec.caption,
        "figure": fig_meta,
    }
    return rgb_2x, meta


def paint_realistic_thumb(
    page_rgb: np.ndarray,
    *,
    side: str = "right",
    y_center_frac: float = 0.72,
    depth_frac: float = 0.08,
    height_frac: float = 0.13,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a shaded realistic fingertip (with nail highlight, knuckle crease & soft contact shadow)
    entering from the outer edge of page_rgb.

    Returns (composited_rgb, binary_thumb_mask_u8).
    """
    h, w = page_rgb.shape[:2]
    out = page_rgb.astype(np.float32)

    thumb_len = max(20.0, w * depth_frac)
    thumb_rad = max(14.0, 0.5 * h * height_frac)
    cy = h * y_center_frac

    # Coordinate grid in pixels
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if side == "right":
        # Enters from right edge (x = w - 1) inward to x = w - 1 - thumb_len
        # Distance inward from outer edge: d_in = (w - 1) - xx
        tip_cx = (w - 1.0) - max(1.0, thumb_len - thumb_rad * 0.65)
        dx = np.maximum(0.0, tip_cx - xx)  # 0 on shaft right of tip center, >0 toward rounded fingertip
        dy = (yy - cy) / thumb_rad
        dx_n = dx / max(thumb_rad * 0.65, 1.0)
        # Signed distance field for stadium/capsule extending cleanly to right border
        sdf = np.hypot(dx_n, dy) - 1.0
        # Restrict strictly to right side of page
        in_region = xx >= (w - 1.0 - thumb_len - 4.0)
    else:
        tip_cx = max(1.0, thumb_len - thumb_rad * 0.65)
        dx = np.maximum(0.0, xx - tip_cx)
        dy = (yy - cy) / thumb_rad
        dx_n = dx / max(thumb_rad * 0.65, 1.0)
        sdf = np.hypot(dx_n, dy) - 1.0
        in_region = xx <= (thumb_len + 4.0)

    # Soft contact shadow beneath the fingertip (offset slightly down-right)
    shadow_alpha = np.clip(1.0 - np.hypot(dx_n, (yy - (cy + thumb_rad * 0.14)) / (thumb_rad * 1.15)), 0.0, 1.0)
    shadow_alpha = np.where(in_region, shadow_alpha * 0.32, 0.0)
    out *= (1.0 - shadow_alpha[:, :, None])

    # Crisp antialiased fingertip alpha
    alpha = np.clip(0.5 - sdf * 18.0, 0.0, 1.0)
    alpha = np.where(in_region, alpha, 0.0)
    mask_u8 = (alpha > 0.5).astype(np.uint8) * 255

    # Natural skin tone shading (warm peach-tan, comfortably inside YCrCb/HSV skin range!)
    # Base skin RGB ~(212, 152, 118) with cylindrical 3D cross-section shading
    nz = np.sqrt(np.clip(1.0 - np.clip(dy * 0.88, -0.99, 0.99) ** 2, 0.05, 1.0))
    # Slight directional shading (brighter top, warmer shadow bottom)
    shade = 0.72 + 0.30 * nz - 0.12 * np.clip(dy, -1.0, 1.0)

    skin = np.empty_like(out)
    skin[:, :, 0] = 216.0 * shade
    skin[:, :, 1] = 152.0 * shade
    skin[:, :, 2] = 118.0 * shade

    # Fingernail oval near the tip (slightly lighter pinkish highlight)
    if side == "right":
        nail_cx = (w - 1.0) - thumb_len * 0.68
    else:
        nail_cx = thumb_len * 0.68
    nail_rx = thumb_len * 0.24
    nail_ry = thumb_rad * 0.58
    nail_d = np.hypot((xx - nail_cx) / max(nail_rx, 1.0), (yy - cy) / max(nail_ry, 1.0))
    nail_w = np.clip((1.0 - nail_d) * 4.5, 0.0, 1.0) * 0.35
    skin[:, :, 0] = skin[:, :, 0] * (1.0 - nail_w) + 236.0 * nail_w
    skin[:, :, 1] = skin[:, :, 1] * (1.0 - nail_w) + 194.0 * nail_w
    skin[:, :, 2] = skin[:, :, 2] * (1.0 - nail_w) + 178.0 * nail_w

    # Subtle knuckle crease line closer to page edge
    crease_x = (w - 1.0) - thumb_len * 0.22 if side == "right" else thumb_len * 0.22
    crease = np.exp(-0.5 * ((xx - crease_x) / max(thumb_rad * 0.06, 2.0)) ** 2) * np.clip(1.0 - np.abs(dy) * 1.1, 0.0, 1.0)
    skin *= (1.0 - 0.14 * crease[:, :, None])

    skin = np.clip(skin, 0.0, 255.0)
    out = out * (1.0 - alpha[:, :, None]) + skin * alpha[:, :, None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8), mask_u8


def _make_walnut_desk(width: int, height: int, seed: int) -> np.ndarray:
    """Procedural matte walnut wood-grain desk surface at 4K."""
    rng = np.random.default_rng(seed + 777)
    # Build low-res directional streaks and upsample smoothly
    gh, gw = height // 4, width // 4
    base_noise = rng.normal(0.0, 1.0, size=(gh // 8, gw)).astype(np.float32)
    streaks = cv2.resize(base_noise, (gw, gh), interpolation=cv2.INTER_CUBIC)
    streaks = cv2.GaussianBlur(streaks, (3, 35), 0)

    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    wave = np.sin(xx * 0.025 + streaks * 2.2) * 0.5 + 0.5
    fine = rng.normal(0.0, 0.04, size=(gh, gw)).astype(np.float32)

    # Radial desk vignette from overhead-left key lamp
    lx, ly = gw * 0.34, gh * 0.36
    dist = np.hypot((xx - lx) / gw, (yy - ly) / gh)
    vig = np.clip(1.12 - 0.52 * dist, 0.55, 1.12)

    # Matte walnut tones (#3C291E to #563C2B)
    r = (58.0 + 26.0 * wave + 18.0 * fine) * vig
    g = (40.0 + 18.0 * wave + 12.0 * fine) * vig
    b = (30.0 + 13.0 * wave + 9.0 * fine) * vig
    desk_small = np.clip(np.stack([r, g, b], axis=2), 0, 255).astype(np.uint8)
    return cv2.resize(desk_small, (width, height), interpolation=cv2.INTER_LINEAR)


def _rotation_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([pitch_deg, yaw_deg, roll_deg])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], dtype=np.float64)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], dtype=np.float64)
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _static_page_3d_grid(
    side: str,
    *,
    alpha0_deg: float = 54.0,
    bend_b_mm: float = 43.0,
    page_w_mm: float = 150.0,
    page_h_mm: float = 200.0,
    nu: int = 121,
    nv: int = 81,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3D curved book surface (X, Y, Z), surface normals (nx, ny, nz), and arc distance s_mm.

    Gutter sits at s=0 (Z=0) and curves upward toward outer leaf (Z > 0) so spine sits below outer leaves.
    """
    # Tessellate densely across bend, coarser on flat outer area -> uniform fine 121 grid (~1.25mm) is super smooth!
    s = np.linspace(0.0, page_w_mm, nu, dtype=np.float64)
    t = np.linspace(0.0, page_h_mm, nv, dtype=np.float64)

    alpha0 = math.radians(alpha0_deg)
    alpha = alpha0 * np.maximum(1.0 - s / bend_b_mm, 0.0)

    # Cumulative trapezoidal integration along arc length s
    ds = np.diff(s)
    cos_a = np.cos(alpha)
    sin_a = np.sin(alpha)
    x_abs = np.concatenate([[0.0], np.cumsum(0.5 * (cos_a[:-1] + cos_a[1:]) * ds)])
    z_1d = np.concatenate([[0.0], np.cumsum(0.5 * (sin_a[:-1] + sin_a[1:]) * ds)])

    sign = 1.0 if side == "right" else -1.0
    x_1d = sign * x_abs

    # Surface normal pointing toward camera (+Z up):
    # Tangent along +s is (sign*cos_a, 0, sin_a); tangent along +t (down page) is (0, 1, 0)
    # Normal pointing toward +Z is (-sign*sin_a, 0, cos_a)
    nx_1d = -sign * sin_a
    nz_1d = cos_a

    X = np.broadcast_to(x_1d[None, :], (nv, nu)).copy()
    Y = np.broadcast_to((t - page_h_mm * 0.5)[:, None], (nv, nu)).copy()
    Z = np.broadcast_to(z_1d[None, :], (nv, nu)).copy()
    NX = np.broadcast_to(nx_1d[None, :], (nv, nu)).copy()
    NY = np.zeros_like(X)
    NZ = np.broadcast_to(nz_1d[None, :], (nv, nu)).copy()
    S = np.broadcast_to(s[None, :], (nv, nu)).copy()
    return X, Y, Z, np.stack([NX, NY, NZ], axis=2), S, np.broadcast_to((t / page_h_mm)[:, None], (nv, nu)).copy()


def _shade_page_texture(
    page_rgb: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    N: np.ndarray,
    S_mm: np.ndarray,
    *,
    side: str,
) -> np.ndarray:
    """Apply physical linear-RGB warm desk-lamp lighting + inverse-square falloff + gutter darkening onto page texture."""
    th, tw = page_rgb.shape[:2]
    # Lamp above camera left: (-230, -140, 350) mm
    lamp = np.array([-230.0, -140.0, 350.0], dtype=np.float64)
    center = np.array([0.0, 0.0, 15.0], dtype=np.float64)
    d_center = float(np.linalg.norm(lamp - center))

    vec_l = lamp[None, None, :] - np.stack([X, Y, Z], axis=2)
    dist = np.linalg.norm(vec_l, axis=2, keepdims=True)
    l_dir = vec_l / np.maximum(dist, 1e-6)
    ndotl = np.maximum(0.0, np.sum(N * l_dir, axis=2))

    falloff = (d_center / np.maximum(dist[:, :, 0], 50.0)) ** 2
    falloff = np.clip(falloff, 0.55, 1.45)

    gutter = 1.0 - 0.32 * np.exp(-S_mm / 9.0)

    key_rgb = np.array([1.0, 0.84, 0.65], dtype=np.float64)
    # Irradiance in linear RGB on coarse (nv, nu) surface grid
    irr = (0.38 + (0.78 * ndotl * falloff)[:, :, None] * key_rgb[None, None, :]) * gutter[:, :, None]

    # Map coarse (nv, nu) grid to texture orientation:
    # For right page, u=0 (spine) is texture left (x=0), u=1 (outer) is texture right (x=tw-1).
    # For left page, u=0 (spine) is texture right (x=tw-1), u=1 (outer) is texture left (x=0).
    if side == "left":
        irr = irr[:, ::-1, :]

    irr_full = cv2.resize(irr.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)

    # Convert albedo sRGB -> linear, multiply by irradiance, convert back linear -> sRGB
    lin = np.power(page_rgb.astype(np.float32) / 255.0, 2.2)
    lit = np.clip(lin * irr_full, 0.0, 1.0)
    srgb = np.power(lit, 1.0 / 2.2)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _project_points(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    R: np.ndarray,
    *,
    cam_dist_mm: float = 480.0,
    focal_px: float = 4200.0,
    cx: float = 1920.0,
    cy: float = 1080.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D world points (book coords, +Z toward camera) to screen (sx, sy, depth)."""
    pts = np.stack([X, Y, Z], axis=-1)  # (..., 3)
    rot = pts @ R.T
    depth = cam_dist_mm - rot[..., 2]
    depth = np.maximum(depth, 10.0)
    sx = cx + focal_px * (rot[..., 0] / depth)
    sy = cy + focal_px * (rot[..., 1] / depth)
    return sx, sy, depth


def _render_projected_surface_exact(
    canvas: np.ndarray,
    lit_tex: np.ndarray,
    sx_grid: np.ndarray,
    sy_grid: np.ndarray,
    *,
    side: str,
    z_grid: np.ndarray | None = None,
    z_buffer: np.ndarray | None = None,
    flip_u_for_backface: bool = False,
    n_quads_u: int = 18,
    n_quads_v: int = 10,
) -> np.ndarray:
    """Fast exact inverse-mapped rasterizer for a curved 3D book page using piecewise quad homographies."""
    H, W = canvas.shape[:2]
    th, tw = lit_tex.shape[:2]
    nv, nu = sx_grid.shape

    mask_out = np.zeros((H, W), dtype=np.uint8)

    us = np.unique(np.round(np.linspace(0, nu - 1, n_quads_u + 1)).astype(np.int32))
    vs = np.unique(np.round(np.linspace(0, nv - 1, n_quads_v + 1)).astype(np.int32))

    # Build quad list, sort back-to-front by mean depth if z_grid provided (painter's order handles curling self-overlap!)
    quads: list[tuple[float, int, int, int, int]] = []
    for r in range(len(vs) - 1):
        v0, v1 = int(vs[r]), int(vs[r + 1])
        for c in range(len(us) - 1):
            u0, u1 = int(us[c]), int(us[c + 1])
            d_mean = float(np.mean(z_grid[v0 : v1 + 1, u0 : u1 + 1])) if z_grid is not None else 0.0
            quads.append((d_mean, v0, v1, u0, u1))

    if z_grid is not None:
        # Larger depth = farther from camera -> draw first (painter's order)
        quads.sort(key=lambda item: item[0], reverse=True)

    for _d, v0, v1, u0, u1 in quads:
        dst = np.array(
            [
                [sx_grid[v0, u0], sy_grid[v0, u0]],
                [sx_grid[v0, u1], sy_grid[v0, u1]],
                [sx_grid[v1, u1], sy_grid[v1, u1]],
                [sx_grid[v1, u0], sy_grid[v1, u0]],
            ],
            dtype=np.float32,
        )
        # Compute screen bounding box clipped to canvas
        bx0 = max(0, int(math.floor(float(np.min(dst[:, 0])))) - 1)
        by0 = max(0, int(math.floor(float(np.min(dst[:, 1])))) - 1)
        bx1 = min(W, int(math.ceil(float(np.max(dst[:, 0])))) + 2)
        by1 = min(H, int(math.ceil(float(np.max(dst[:, 1])))) + 2)
        if bx1 <= bx0 + 1 or by1 <= by0 + 1:
            continue

        # Texture U coordinates
        fu0 = u0 / float(nu - 1)
        fu1 = u1 / float(nu - 1)
        fv0 = v0 / float(nv - 1)
        fv1 = v1 / float(nv - 1)

        if side == "left":
            tu0 = (1.0 - fu0) * (tw - 1.0)
            tu1 = (1.0 - fu1) * (tw - 1.0)
        else:
            tu0 = fu0 * (tw - 1.0)
            tu1 = fu1 * (tw - 1.0)
        if flip_u_for_backface:
            tu0 = (tw - 1.0) - tu0
            tu1 = (tw - 1.0) - tu1

        tv0 = fv0 * (th - 1.0)
        tv1 = fv1 * (th - 1.0)

        src = np.array([[tu0, tv0], [tu1, tv0], [tu1, tv1], [tu0, tv1]], dtype=np.float32)
        dst_local = dst.copy()
        dst_local[:, 0] -= bx0
        dst_local[:, 1] -= by0

        M = cv2.getPerspectiveTransform(src, dst_local)
        pw, ph = bx1 - bx0, by1 - by0
        warped = cv2.warpPerspective(lit_tex, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        poly_local = np.round(dst_local).astype(np.int32)
        qmask = np.zeros((ph, pw), dtype=np.uint8)
        cv2.fillConvexPoly(qmask, poly_local, 255, lineType=cv2.LINE_8)

        m = qmask > 0
        roi = canvas[by0:by1, bx0:bx1]
        roi[m] = warped[m]
        mask_out[by0:by1, bx0:bx1][m] = 255

    return mask_out


def _render_static_spread(
    desk_4k: np.ndarray,
    left_tex: np.ndarray,
    right_tex: np.ndarray,
    *,
    alpha0_deg: float = 54.0,
    bend_b_mm: float = 43.0,
    pitch_deg: float = 8.0,
    yaw_deg: float = -5.0,
    roll_deg: float = 1.5,
) -> np.ndarray:
    """Render a full 4K static open book spread on the walnut desk with page-stack edges & contact shadow."""
    H, W = desk_4k.shape[:2]
    canvas = desk_4k.copy()
    R = _rotation_matrix(pitch_deg, yaw_deg, roll_deg)

    # Compute 3D grids for both leaves
    Xl, Yl, Zl, Nl, Sl, _ = _static_page_3d_grid("left", alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm)
    Xr, Yr, Zr, Nr, Sr, _ = _static_page_3d_grid("right", alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm)

    sxl, syl, zl = _project_points(Xl, Yl, Zl, R)
    sxr, syr, zr = _project_points(Xr, Yr, Zr, R)

    # Soft book contact shadow on walnut desk + visible page stack thickness underneath outer leaves
    shadow_poly = np.array(
        [
            [sxl[0, -1] - 16, syl[0, -1] + 28],
            [sxr[0, -1] + 24, syr[0, -1] + 28],
            [sxr[-1, -1] + 30, syr[-1, -1] + 44],
            [sxl[-1, -1] - 18, syl[-1, -1] + 44],
        ],
        dtype=np.int32,
    )
    sh_mask = np.zeros((H, W), dtype=np.float32)
    cv2.fillConvexPoly(sh_mask, shadow_poly, 0.55)
    sh_mask = cv2.GaussianBlur(sh_mask, (0, 0), sigmaX=28.0)
    canvas = np.clip(canvas.astype(np.float32) * (1.0 - sh_mask[:, :, None]), 0, 255).astype(np.uint8)

    # Thin cream page stack edges along outer left, outer right, and bottom of book
    for step in range(10, 0, -2):
        # Project slightly lower Z (z - step * 0.9 mm) for crisp page-block thickness
        dz = -step * 0.95
        shade = int(205 - step * 6)
        col = (shade, int(shade * 0.96), int(shade * 0.88))
        for Xg, Yg, Zg in ((Xl, Yl, Zl), (Xr, Yr, Zr)):
            px, py, _ = _project_points(Xg, Yg, Zg + dz, R)
            # Draw outer vertical edge + bottom edge
            outer_pts = np.round(np.stack([px[:, -1], py[:, -1]], axis=1)).astype(np.int32)
            bot_pts = np.round(np.stack([px[-1, :], py[-1, :]], axis=1)).astype(np.int32)
            cv2.polylines(canvas, [outer_pts], False, col, thickness=5, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [bot_pts], False, col, thickness=5, lineType=cv2.LINE_AA)

    lit_left = _shade_page_texture(left_tex, Xl, Yl, Zl, Nl, Sl, side="left")
    lit_right = _shade_page_texture(right_tex, Xr, Yr, Zr, Nr, Sr, side="right")

    _render_projected_surface_exact(canvas, lit_left, sxl, syl, side="left", z_grid=zl)
    _render_projected_surface_exact(canvas, lit_right, sxr, syr, side="right", z_grid=zr)

    # Subtle spine crease darkening right along the gutter seam
    seam_pts = np.round(np.stack([sxr[:, 0], syr[:, 0]], axis=1)).astype(np.int32)
    seam_mask = np.zeros((H, W), dtype=np.float32)
    cv2.polylines(seam_mask, [seam_pts], False, 0.34, thickness=14, lineType=cv2.LINE_AA)
    seam_mask = cv2.GaussianBlur(seam_mask, (0, 0), sigmaX=7.0)
    canvas = np.clip(canvas.astype(np.float32) * (1.0 - seam_mask[:, :, None]), 0, 255).astype(np.uint8)

    return canvas


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _render_turning_leaf_subframe(
    base_canvas_half: np.ndarray,
    front_tex_half: np.ndarray,
    back_tex_half: np.ndarray,
    progress: float,
    *,
    R: np.ndarray,
    scale: float = 0.5,
) -> np.ndarray:
    """Render one subframe of the 3D turning right leaf over the open book (front -> next-left reverse)."""
    out = base_canvas_half.copy()
    H, W = out.shape[:2]

    nu, nv = 49, 33
    page_w_mm = 150.0
    page_h_mm = 200.0
    s = np.linspace(0.0, page_w_mm, nu, dtype=np.float64)
    t = np.linspace(0.0, page_h_mm, nv, dtype=np.float64)

    p = _smoothstep(progress)
    # Leaf lifts from bottom-right corner first (diagonal curl proportional to sin(pi * p))
    curl_amp = math.sin(math.pi * p)

    X = np.zeros((nv, nu), dtype=np.float64)
    Y = np.zeros((nv, nu), dtype=np.float64)
    Z = np.zeros((nv, nu), dtype=np.float64)
    N = np.zeros((nv, nu, 3), dtype=np.float64)

    ds = page_w_mm / float(nu - 1)
    for vi, tv in enumerate(t):
        v_frac = tv / page_h_mm  # 0 top, 1 bottom (corner lifts slightly ahead)
        p_row = _smoothstep(min(1.0, max(0.0, progress + 0.14 * (v_frac - 0.5) * curl_amp)))
        # Hinge angle rotates from 0 (right side) to pi (left side)
        phi_base = math.pi * p_row
        # Integrate arc length along s preserving paper length!
        # Local tangent angle starts near spine bend and sweeps across phi_base with arch curl
        u_frac = s / page_w_mm
        arch = 0.45 * curl_amp * np.sin(math.pi * u_frac)
        phi = np.clip(phi_base - 0.22 * (1.0 - u_frac) * math.sin(math.pi * p_row) + arch * (1.0 - 2.0 * p_row), 0.0, math.pi)

        dx_ds = np.cos(phi)
        dz_ds = np.sin(phi)
        x_row = np.concatenate([[0.0], np.cumsum(0.5 * (dx_ds[:-1] + dx_ds[1:]) * ds)])
        z_row = np.concatenate([[0.0], np.cumsum(0.5 * (dz_ds[:-1] + dz_ds[1:]) * ds)])

        X[vi, :] = x_row
        Y[vi, :] = tv - page_h_mm * 0.5
        Z[vi, :] = z_row + 12.0 * curl_amp * np.sin(math.pi * u_frac)
        # Surface normal pointing out of whichever face is facing the camera
        nx = -np.sin(phi)
        nz = np.cos(phi)
        if p_row > 0.5:
            nx, nz = -nx, -nz
        N[vi, :, 0] = nx
        N[vi, :, 2] = nz

    # Cast soft moving shadow onto underlying pages before drawing the leaf
    sx_sh, sy_sh, _ = _project_points(
        X + 18.0 * (1.0 - 2.0 * p),
        Y + 10.0,
        np.zeros_like(Z),
        R,
        focal_px=4200.0 * scale,
        cx=1920.0 * scale,
        cy=1080.0 * scale,
    )
    sh_poly = np.array(
        [
            [sx_sh[0, 0], sy_sh[0, 0]],
            [sx_sh[0, -1], sy_sh[0, -1]],
            [sx_sh[-1, -1], sy_sh[-1, -1]],
            [sx_sh[-1, 0], sy_sh[-1, 0]],
        ],
        dtype=np.int32,
    )
    sh = np.zeros((H, W), dtype=np.float32)
    cv2.fillConvexPoly(sh, sh_poly, float(0.28 * curl_amp))
    sh = cv2.GaussianBlur(sh, (0, 0), sigmaX=14.0)
    out = np.clip(out.astype(np.float32) * (1.0 - sh[:, :, None]), 0, 255).astype(np.uint8)

    # Determine whether front or back of leaf faces camera
    showing_back = p > 0.5
    tex = back_tex_half if showing_back else front_tex_half
    S_mm = np.broadcast_to(s[None, :], (nv, nu))
    lit = _shade_page_texture(tex, X, Y, Z, N, S_mm, side=("left" if showing_back else "right"))

    sx, sy, zdepth = _project_points(
        X,
        Y,
        Z,
        R,
        focal_px=4200.0 * scale,
        cx=1920.0 * scale,
        cy=1080.0 * scale,
    )
    _render_projected_surface_exact(
        out,
        lit,
        sx,
        sy,
        side=("left" if showing_back else "right"),
        z_grid=zdepth,
        n_quads_u=10,
        n_quads_v=6,
    )
    return out


def _apply_hand_jitter_and_noise(
    frame_4k: np.ndarray,
    dx: float,
    dy: float,
    angle_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    h, w = frame_4k.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    M[0, 2] += dx
    M[1, 2] += dy
    shifted = cv2.warpAffine(frame_4k, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Subtle realistic CMOS sensor noise (sigma ~ 1.4 luma levels)
    noise = rng.integers(-2, 3, size=(h // 2, w // 2, 1), dtype=np.int16)
    noise_up = cv2.resize(noise, (w, h), interpolation=cv2.INTER_NEAREST)[:, :, None]
    return np.clip(shifted.astype(np.int16) + noise_up, 0, 255).astype(np.uint8)


def generate_demo_video(
    demo_root: Path,
    *,
    seed: int = 42,
    alpha0_deg: float = 60.0,
    bend_b_mm: float = 48.0,
) -> dict[str, Any]:
    """Generate demo/input/book.mp4 (450 frames, 3840x2160, 30 fps, 15s) and demo/reference/ fixtures."""
    try:
        encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"])
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("The demo requires FFmpeg with libx264 on PATH.") from exc
    if not any(line.split()[1:2] == [b"libx264"] for line in encoders.splitlines()):
        raise RuntimeError("Install an FFmpeg build with the libx264 encoder to run the demo.")

    demo_root = Path(demo_root)
    input_dir = demo_root / "input"
    ref_dir = demo_root / "reference"
    input_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    video_path = input_dir / "book.mp4"
    rng = np.random.default_rng(seed)

    # 1. Draw all 6 original pages at 2880x3840 and save 1440x1920 reference originals
    pages_2x: list[np.ndarray] = []
    pages_meta: list[dict[str, Any]] = []
    for spec in PAGE_SPECS:
        art_2x, meta = render_page_artwork(spec, seed=seed)
        pages_2x.append(art_2x)
        pages_meta.append(meta)
        art_1x = cv2.resize(art_2x, (1440, 1920), interpolation=cv2.INTER_AREA)
        Image.fromarray(art_1x, mode="RGB").save(ref_dir / f"p{spec.page_num:04d}_flat.png", format="PNG")

    # 2. Composite realistic margin-only thumb on Page 02 (outer right edge, y=72%, depth=8%, height=13%)
    p2_with_thumb_2x, p2_thumb_mask_2x = paint_realistic_thumb(
        pages_2x[1],
        side="right",
        y_center_frac=0.72,
        depth_frac=0.08,
        height_frac=0.13,
    )
    p2_thumb_mask_1x = cv2.resize(p2_thumb_mask_2x, (1440, 1920), interpolation=cv2.INTER_NEAREST)
    Image.fromarray(p2_thumb_mask_1x, mode="L").save(ref_dir / "p0002_thumb_mask.png", format="PNG")

    # 3. Render matte walnut desk & cached static 4K spreads
    W, H = 3840, 2160
    desk_4k = _make_walnut_desk(W, H, seed=seed)

    spread1_thumb = _render_static_spread(desk_4k, pages_2x[0], p2_with_thumb_2x, alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm, pitch_deg=12.0)
    spread1_clean = _render_static_spread(desk_4k, pages_2x[0], pages_2x[1], alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm, pitch_deg=12.0)
    spread2 = _render_static_spread(desk_4k, pages_2x[2], pages_2x[3], alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm, pitch_deg=12.0)
    spread3 = _render_static_spread(desk_4k, pages_2x[4], pages_2x[5], alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm, pitch_deg=12.0)

    # Base canvases for the two turns (half-res 1920x1080 for fast 5x shutter motion blur, upscaled smoothly)
    turn1_base_4k = _render_static_spread(desk_4k, pages_2x[0], pages_2x[3], alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm, pitch_deg=12.0)
    turn2_base_4k = _render_static_spread(desk_4k, pages_2x[2], pages_2x[5], alpha0_deg=alpha0_deg, bend_b_mm=bend_b_mm, pitch_deg=12.0)
    turn1_base_half = cv2.resize(turn1_base_4k, (1920, 1080), interpolation=cv2.INTER_AREA)
    turn2_base_half = cv2.resize(turn2_base_4k, (1920, 1080), interpolation=cv2.INTER_AREA)

    pages_half = [cv2.resize(p, (1440, 1920), interpolation=cv2.INTER_AREA) for p in pages_2x]
    R = _rotation_matrix(12.0, -5.0, 1.5)

    # Smooth seeded handheld camera micro-jitter (±3 px, ±0.15°) across 450 frames
    fps = 30
    total_frames = 450  # 15.0 seconds
    raw_jx = rng.normal(0.0, 1.0, size=total_frames)
    raw_jy = rng.normal(0.0, 1.0, size=total_frames)
    raw_jr = rng.normal(0.0, 1.0, size=total_frames)
    kern = np.exp(-0.5 * (np.linspace(-2.5, 2.5, 25) ** 2))
    kern /= kern.sum()
    jx = np.clip(np.convolve(raw_jx, kern, mode="same") * 3.8, -3.0, 3.0)
    jy = np.clip(np.convolve(raw_jy, kern, mode="same") * 3.8, -3.0, 3.0)
    jr = np.clip(np.convolve(raw_jr, kern, mode="same") * 0.18, -0.15, 0.15)

    # 4. Stream raw RGB24 frames directly into FFmpeg H.264 CRF 16 yuv420p (zero audio)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(video_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for fi in range(total_frames):
            t_sec = fi / float(fps)

            if t_sec < 4.0:
                # Spread 1 hold [0, 4.0): thumb rests on p02 during [0, 3.3s), withdraws cleanly before turn
                if t_sec < 3.3:
                    base_frame = spread1_thumb
                elif t_sec < 3.7:
                    # Smooth brief withdrawal crossfade on margin so focus/motion sees thumb leave cleanly
                    w_out = (t_sec - 3.3) / 0.4
                    base_frame = cv2.addWeighted(spread1_thumb, 1.0 - w_out, spread1_clean, w_out, 0.0)
                else:
                    base_frame = spread1_clean
                # Subtle micro-focus breathing near start of hold so sharpness picker picks peak crisp hold
                frame = _apply_hand_jitter_and_noise(base_frame, float(jx[fi]), float(jy[fi]), float(jr[fi]), rng)
                if fi < 8:
                    frame = cv2.GaussianBlur(frame, (5, 5), sigmaX=0.9)

            elif t_sec < 5.5:
                # Turn 1 [4.0, 5.5): 5-subframe 1/60s shutter motion blur
                acc = np.zeros((1080, 1920, 3), dtype=np.float32)
                for s_i in range(5):
                    dt = (s_i / 4.0 - 0.5) * (1.0 / 60.0)
                    prog = max(0.0, min(1.0, ((t_sec + dt) - 4.0) / 1.5))
                    sub = _render_turning_leaf_subframe(
                        turn1_base_half,
                        pages_half[1],
                        pages_half[2],
                        prog,
                        R=R,
                        scale=0.5,
                    )
                    acc += sub.astype(np.float32)
                avg_half = np.clip(np.round(acc / 5.0), 0, 255).astype(np.uint8)
                frame = cv2.resize(avg_half, (W, H), interpolation=cv2.INTER_LINEAR)

            elif t_sec < 9.5:
                # Spread 2 hold [5.5, 9.5)
                frame = _apply_hand_jitter_and_noise(spread2, float(jx[fi]), float(jy[fi]), float(jr[fi]), rng)
                if fi < 172:
                    frame = cv2.GaussianBlur(frame, (5, 5), sigmaX=0.8)

            elif t_sec < 11.0:
                # Turn 2 [9.5, 11.0): 5-subframe 1/60s shutter motion blur
                acc = np.zeros((1080, 1920, 3), dtype=np.float32)
                for s_i in range(5):
                    dt = (s_i / 4.0 - 0.5) * (1.0 / 60.0)
                    prog = max(0.0, min(1.0, ((t_sec + dt) - 9.5) / 1.5))
                    sub = _render_turning_leaf_subframe(
                        turn2_base_half,
                        pages_half[3],
                        pages_half[4],
                        prog,
                        R=R,
                        scale=0.5,
                    )
                    acc += sub.astype(np.float32)
                avg_half = np.clip(np.round(acc / 5.0), 0, 255).astype(np.uint8)
                frame = cv2.resize(avg_half, (W, H), interpolation=cv2.INTER_LINEAR)

            else:
                # Spread 3 hold [11.0, 15.0)
                frame = _apply_hand_jitter_and_noise(spread3, float(jx[fi]), float(jy[fi]), float(jr[fi]), rng)
                if fi < 337:
                    frame = cv2.GaussianBlur(frame, (5, 5), sigmaX=0.8)

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg demo encode failed (rc={ret}): {stderr_bytes.decode('utf-8', errors='replace')}")

    ref_manifest = {
        "seed": seed,
        "video": "input/book.mp4",
        "width": W,
        "height": H,
        "fps": fps,
        "frames": total_frames,
        "duration_ms": 15000,
        "hold_intervals_ms": [
            {"spread_id": "s0001", "start_ms": 0, "end_ms": 4000, "thumb_on_p0002_until_ms": 3300},
            {"spread_id": "s0002", "start_ms": 5500, "end_ms": 9500},
            {"spread_id": "s0003", "start_ms": 11000, "end_ms": 15000},
        ],
        "surface": {"alpha0_deg": alpha0_deg, "bend_b_mm": bend_b_mm},
        "pages": pages_meta,
    }
    atomic_write_json(ref_dir / "reference.json", ref_manifest)
    return ref_manifest
