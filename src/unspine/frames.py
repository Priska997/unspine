"""Smart video frame extraction: optical-flow stillness, sharpness peaks, and pHash dedup."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


@dataclass
class VideoInfo:
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_ms: int


@dataclass
class SelectedFrame:
    spread_id: str
    frame_index: int
    timestamp_ms: int
    sharpness: float
    motion_score: float
    rgb: np.ndarray  # H x W x 3 uint8 sRGB
    flags: list[str] = field(default_factory=list)


def _apply_rotation(rgb: np.ndarray, rotation: int) -> np.ndarray:
    rot = int(rotation) % 360
    if rot == 90:
        return cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(rgb, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return rgb


def read_video_info(video_path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    try:
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        except Exception:
            pass
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.1:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Could not decode first frame from: {video_path}")
        h, w = bgr.shape[:2]
        duration_ms = int(round((frame_count / fps) * 1000.0)) if frame_count > 0 else 0
        return VideoInfo(
            filename=video_path.name,
            width=w,
            height=h,
            fps=fps,
            frame_count=frame_count,
            duration_ms=duration_ms,
        )
    finally:
        cap.release()


def compute_laplacian_sharpness(rgb: np.ndarray) -> float:
    """Variance of 3x3 Laplacian on inner 90% at width 1280, 8-bit gray, float64 response."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if w != 1280:
        new_h = max(16, int(round(h * (1280.0 / w))))
        gray = cv2.resize(gray, (1280, new_h), interpolation=cv2.INTER_AREA if w > 1280 else cv2.INTER_LINEAR)
    gh, gw = gray.shape
    y0, y1 = int(round(gh * 0.05)), int(round(gh * 0.95))
    x0, x1 = int(round(gw * 0.05)), int(round(gw * 0.95))
    roi = gray[y0:y1, x0:x1]
    lap = cv2.Laplacian(roi, cv2.CV_64F, ksize=3)
    return float(lap.var())


def _resize_gray_width(rgb: np.ndarray, target_w: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if w == target_w:
        return gray
    new_h = max(16, int(round(h * (target_w / float(w)))))
    interp = cv2.INTER_AREA if w > target_w else cv2.INTER_LINEAR
    return cv2.resize(gray, (target_w, new_h), interpolation=interp)


def _measure_interval_motion(prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[bool, float]:
    """Compare two consecutive 10 Hz grayscale frames at width 640.

    Returns (is_still, motion_score) where lower motion_score means stiller.
    """
    gh, gw = prev_gray.shape
    my, mx = int(round(gh * 0.05)), int(round(gw * 0.05))
    mask = np.zeros((gh, gw), dtype=np.uint8)
    mask[my : gh - my, mx : gw - mx] = 255

    pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=8,
        mask=mask,
        blockSize=7,
    )

    roi_prev = prev_gray[my : gh - my, mx : gw - mx]
    roi_curr = curr_gray[my : gh - my, mx : gw - mx]

    if pts is not None and len(pts) >= 30:
        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        next_pts, status_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None, **lk_params)
        back_pts, status_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, next_pts, None, **lk_params)

        valid = (status_fwd.reshape(-1) == 1) & (status_bwd.reshape(-1) == 1)
        if np.any(valid):
            p0 = pts.reshape(-1, 2)[valid]
            p1 = next_pts.reshape(-1, 2)[valid]
            pb = back_pts.reshape(-1, 2)[valid]
            fb_err = np.linalg.norm(p0 - pb, axis=1)
            good = fb_err <= 1.0
            if int(np.sum(good)) >= 30:
                flow = p1[good] - p0[good]
                med_shift = np.median(flow, axis=0)
                trans_mag = float(np.linalg.norm(med_shift))
                residual = np.linalg.norm(flow - med_shift, axis=1)
                p80_res = float(np.percentile(residual, 80))

                # Align curr_gray back by -med_shift to compute changed-pixel area
                M = np.array([[1.0, 0.0, -float(med_shift[0])], [0.0, 1.0, -float(med_shift[1])]], dtype=np.float32)
                aligned = cv2.warpAffine(curr_gray, M, (gw, gh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                aligned_roi = aligned[my : gh - my, mx : gw - mx]
                diff = np.abs(aligned_roi.astype(np.int16) - roi_prev.astype(np.int16))
                changed_frac = float(np.mean(diff > 20))

                is_still = (p80_res <= 0.85) and (trans_mag <= 2.5) and (changed_frac < 0.08)
                motion_score = p80_res + 0.1 * trans_mag + 5.0 * changed_frac
                return is_still, float(motion_score)

    # Sparse-feature fallback (< 30 reliable tracks)
    diff = np.abs(roi_curr.astype(np.int16) - roi_prev.astype(np.int16))
    changed_frac = float(np.mean(diff > 20))
    mad = float(np.median(diff))
    is_still = (changed_frac <= 0.03) and (mad <= 4.0)
    motion_score = mad * 0.25 + 10.0 * changed_frac
    return is_still, float(motion_score)


def _trim_desk_region(rgb: np.ndarray) -> np.ndarray:
    """Roughly crop bright paper region for pHash/edge dedup so desk jitter doesn't dominate."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = min(1.0, 512.0 / max(w, 1))
    small = cv2.resize(gray, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    _, thresh = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        largest = max(cnts, key=cv2.contourArea)
        area_frac = cv2.contourArea(largest) / float(small.shape[0] * small.shape[1])
        if area_frac >= 0.25:
            x, y, bw, bh = cv2.boundingRect(largest)
            x0 = int(round(x / scale))
            y0 = int(round(y / scale))
            x1 = min(w, int(round((x + bw) / scale)))
            y1 = min(h, int(round((y + bh) / scale)))
            if (x1 - x0) >= w * 0.35 and (y1 - y0) >= h * 0.35:
                return rgb[y0:y1, x0:x1]
    return rgb


def compute_phash_bits(rgb: np.ndarray) -> np.ndarray:
    """32x32 gray DCT, top-left 8x8 excluding DC -> 63 boolean bits."""
    trimmed = _trim_desk_region(rgb)
    gray = cv2.cvtColor(trimmed, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    block = dct[:8, :8].reshape(-1)[1:]  # exclude DC (index 0) -> 63 AC coefficients
    med = float(np.median(block))
    return block > med


def _edge_mask_256(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trimmed = _trim_desk_region(rgb)
    gray = cv2.cvtColor(trimmed, cv2.COLOR_RGB2GRAY)
    g256 = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(g256, 60, 150) > 0
    return edges, g256


def is_adjacent_duplicate(a_rgb: np.ndarray, b_rgb: np.ndarray) -> bool:
    """True iff pHash Hamming <= 5/63 AND aligned 256x256 edge-mask IoU >= 0.92 (or blank MAD <= 3)."""
    bits_a = compute_phash_bits(a_rgb)
    bits_b = compute_phash_bits(b_rgb)
    hamming = int(np.sum(bits_a != bits_b))
    if hamming > 5:
        return False

    ea, ga = _edge_mask_256(a_rgb)
    eb, gb = _edge_mask_256(b_rgb)

    # Align small translation via phase correlation on float gray
    shift, _ = cv2.phaseCorrelate(ga.astype(np.float32), gb.astype(np.float32))
    dx, dy = float(np.clip(shift[0], -12.0, 12.0)), float(np.clip(shift[1], -12.0, 12.0))
    M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    eb_aligned = cv2.warpAffine(eb.astype(np.uint8) * 255, M, (256, 256), flags=cv2.INTER_NEAREST) > 0
    gb_aligned = cv2.warpAffine(gb, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Slight 1px dilation absorbs sub-pixel edge shifts while keeping text changes distinct
    k = np.ones((3, 3), dtype=np.uint8)
    ea_d = cv2.dilate(ea.astype(np.uint8), k) > 0
    eb_d = cv2.dilate(eb_aligned.astype(np.uint8), k) > 0

    union_raw = int(np.sum(ea | eb_aligned))
    if union_raw < 40:
        mad = float(np.mean(np.abs(ga.astype(np.float32) - gb_aligned.astype(np.float32))))
        return mad <= 3.0

    # Strict IoU with sub-pixel tolerance: intersection where ea hits eb_d and eb hits ea_d
    sym_inter = int(np.sum((ea & eb_d) | (eb_aligned & ea_d)))
    iou = sym_inter / float(union_raw)
    if iou < 0.92:
        return False

    # Secondary check: ensure local high-frequency text blocks didn't change on same template
    # Compute normalized pixel diff inside union edge band
    band = ea_d | eb_d
    if int(np.sum(band)) > 0:
        edge_mad = float(np.mean(np.abs(ga[band].astype(np.float32) - gb_aligned[band].astype(np.float32))))
        if edge_mad > 14.0:
            return False
    return True


def _pick_better_frame(
    best: tuple[int, int, float, float, np.ndarray] | None,
    cand: tuple[int, int, float, float, np.ndarray],
) -> tuple[int, int, float, float, np.ndarray]:
    if best is None:
        return cand
    b_idx, b_ts, b_sharp, b_mot, _ = best
    c_idx, c_ts, c_sharp, c_mot, _ = cand
    if c_sharp > b_sharp + 1e-6:
        return cand
    if abs(c_sharp - b_sharp) <= 1e-6:
        if c_mot < b_mot - 1e-6:
            return cand
        if abs(c_mot - b_mot) <= 1e-6 and c_ts < b_ts:
            return cand
    return best


def extract_stable_frames(
    video_path: Path,
    *,
    sample_hz: float = 10.0,
    min_still_intervals: int = 3,
    close_moving_intervals: int = 2,
    low_sharpness_threshold: float = 80.0,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> tuple[VideoInfo, list[SelectedFrame]]:
    """Stream video at 10 Hz, detect pauses, select sharpest frame per pause, and dedup adjacent pauses."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    try:
        auto_orient_ok = False
        try:
            auto_orient_ok = bool(cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1))
        except Exception:
            auto_orient_ok = False
        meta_rotation = 0
        if not auto_orient_ok:
            try:
                meta_rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
            except Exception:
                meta_rotation = 0

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.1:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        step_ms = 1000.0 / sample_hz
        next_sample_ms = 0.0

        width = 0
        height = 0
        last_ts_ms = 0
        frame_idx = -1

        prev_gray_640: np.ndarray | None = None
        prev_sample_tuple: tuple[int, int, np.ndarray] | None = None  # (frame_idx, ts_ms, rgb)

        still_streak = 0
        moving_streak = 0
        in_pause = False

        # Candidate frames inside an unconfirmed still streak (max ~3 frames kept)
        pending_still: list[tuple[int, int, float, float, np.ndarray]] = []
        # Best frame in the currently active confirmed pause
        active_best: tuple[int, int, float, float, np.ndarray] | None = None
        # Keep the last frame before moving_streak started so moving frames are excluded
        raw_winners: list[tuple[int, int, float, float, np.ndarray]] = []

        def _flush_pause() -> None:
            nonlocal in_pause, active_best, still_streak, moving_streak, pending_still
            if in_pause and active_best is not None:
                raw_winners.append(active_best)
            in_pause = False
            active_best = None
            still_streak = 0
            moving_streak = 0
            pending_still = []

        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frame_idx += 1

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if frame_idx > 0 and pos_msec <= 0.0:
                pos_msec = (frame_idx / fps) * 1000.0
            elif frame_idx == 0 and pos_msec < 0.0:
                pos_msec = 0.0
            ts_ms = int(round(pos_msec))
            last_ts_ms = max(last_ts_ms, ts_ms)

            if frame_idx == 0:
                rgb0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if meta_rotation:
                    rgb0 = _apply_rotation(rgb0, meta_rotation)
                height, width = rgb0.shape[:2]
            else:
                if pos_msec + 1e-3 < next_sample_ms:
                    continue
                rgb0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if meta_rotation:
                    rgb0 = _apply_rotation(rgb0, meta_rotation)

            while next_sample_ms <= pos_msec + 1e-3:
                next_sample_ms += step_ms

            curr_gray_640 = _resize_gray_width(rgb0, 640)

            if prev_gray_640 is None:
                prev_gray_640 = curr_gray_640
                prev_sample_tuple = (frame_idx, ts_ms, rgb0)
                if on_progress is not None:
                    on_progress(ts_ms, int(round((total_frames / fps) * 1000.0)) if total_frames else 0, len(raw_winners))
                continue

            is_still, motion_score = _measure_interval_motion(prev_gray_640, curr_gray_640)

            if is_still:
                sharp = compute_laplacian_sharpness(rgb0)
                if not in_pause:
                    if still_streak == 0 and prev_sample_tuple is not None:
                        p_idx, p_ts, p_rgb = prev_sample_tuple
                        p_sharp = compute_laplacian_sharpness(p_rgb)
                        pending_still = [(p_idx, p_ts, p_sharp, motion_score, p_rgb)]
                    still_streak += 1
                    pending_still.append((frame_idx, ts_ms, sharp, motion_score, rgb0))
                    if still_streak >= min_still_intervals:
                        in_pause = True
                        moving_streak = 0
                        for item in pending_still:
                            active_best = _pick_better_frame(active_best, item)
                        pending_still = []
                else:
                    moving_streak = 0
                    active_best = _pick_better_frame(active_best, (frame_idx, ts_ms, sharp, motion_score, rgb0))
            else:
                if in_pause:
                    moving_streak += 1
                    # Exclude moving frames from active_best; close pause after 2 consecutive moving intervals
                    if moving_streak >= close_moving_intervals:
                        _flush_pause()
                else:
                    still_streak = 0
                    pending_still = []

            prev_gray_640 = curr_gray_640
            prev_sample_tuple = (frame_idx, ts_ms, rgb0)

            if on_progress is not None:
                est_dur = int(round((total_frames / fps) * 1000.0)) if total_frames else last_ts_ms
                on_progress(ts_ms, est_dur, len(raw_winners) + (1 if in_pause else 0))

        # Flush final pause at EOF
        _flush_pause()

        duration_ms = int(round((total_frames / fps) * 1000.0)) if total_frames > 0 else last_ts_ms
        if duration_ms < last_ts_ms:
            duration_ms = last_ts_ms

        info = VideoInfo(
            filename=video_path.name,
            width=width,
            height=height,
            fps=fps,
            frame_count=max(total_frames, frame_idx + 1),
            duration_ms=duration_ms,
        )

        # Deduplicate adjacent winners
        deduped: list[tuple[int, int, float, float, np.ndarray]] = []
        for cand in raw_winners:
            if deduped and is_adjacent_duplicate(deduped[-1][4], cand[4]):
                deduped[-1] = _pick_better_frame(deduped[-1], cand)
            else:
                deduped.append(cand)

        selected: list[SelectedFrame] = []
        for idx, (f_idx, ts_ms, sharp, mot, rgb) in enumerate(deduped, start=1):
            flags: list[str] = []
            if sharp < low_sharpness_threshold:
                flags.append("low-sharpness")
            selected.append(
                SelectedFrame(
                    spread_id=f"s{idx:04d}",
                    frame_index=f_idx,
                    timestamp_ms=ts_ms,
                    sharpness=round(float(sharp), 2),
                    motion_score=round(float(mot), 4),
                    rgb=rgb,
                    flags=flags,
                )
            )

        return info, selected
    finally:
        cap.release()
