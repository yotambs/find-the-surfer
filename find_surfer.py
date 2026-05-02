#!/usr/bin/env python3
"""
Copy MP4 clips containing a surfer in a blue shirt to a destination folder.
Detection is done purely via image processing — no external APIs.

On startup an interactive calibration UI lets you sample the target colour
from a reference clip.  The derived HSV range replaces the built-in defaults.
Pass --no-calibrate to skip the UI entirely.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# ── Colour ranges in HSV (OpenCV: H 0-179, S 0-255, V 0-255) ────────────────
# Built-in defaults — replaced at runtime by calibrate_color().

_BLUE_LOWER = np.array([95, 60, 50])
_BLUE_UPPER = np.array([135, 255, 220])

_SKIN_LOWER = np.array([0, 25, 60])
_SKIN_UPPER = np.array([25, 170, 255])

# ── Detection thresholds ─────────────────────────────────────────────────────

_PROXIMITY_THRESHOLD = 0.008
_CONTOUR_MIN_FRAC    = 0.004
_CONTOUR_MAX_FRAC    = 0.18


# ── Helpers ──────────────────────────────────────────────────────────────────

def _resize(frame: np.ndarray, max_side: int = 640) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        return cv2.resize(frame, (int(w * scale), int(h * scale)))
    return frame


# ── Calibration UI ───────────────────────────────────────────────────────────

def _pick_sample_clip() -> Path | None:
    """Open a native file dialog to choose a reference clip."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path_str = filedialog.askopenfilename(
            title="Pick a sample clip containing the target colour",
            filetypes=[("MP4 files", "*.mp4 *.MP4"), ("All files", "*")],
        )
        root.destroy()
        return Path(path_str) if path_str else None
    except Exception as exc:
        print(f"File dialog unavailable ({exc}).")
        raw = input("Clip path (or blank to skip calibration): ").strip()
        return Path(raw) if raw else None


def _hsv_range_from_polygon(
    frame_bgr: np.ndarray,
    pts: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute (lower_hsv, upper_hsv) from the pixels inside the polygon.
    Uses 2nd–98th percentile plus a small padding on each channel.
    """
    mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    hsv    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    pixels = hsv[mask == 255]
    if len(pixels) < 10:
        return _BLUE_LOWER.copy(), _BLUE_UPPER.copy()

    pad = (8, 25, 25)   # H, S, V margin beyond the 2nd/98th percentile
    caps = (179, 255, 255)
    lower = np.array([
        max(0,      int(np.percentile(pixels[:, c], 2))  - pad[c]) for c in range(3)
    ])
    upper = np.array([
        min(caps[c], int(np.percentile(pixels[:, c], 98)) + pad[c]) for c in range(3)
    ])
    return lower, upper


def _draw_hud(img: np.ndarray, lines: list[str]) -> None:
    """Overlay a semi-transparent text bar at the bottom of *img* (in-place)."""
    h, w = img.shape[:2]
    lh   = 22
    y0   = max(4, h - lh * len(lines) - 8)
    bar  = img.copy()
    cv2.rectangle(bar, (0, y0 - 4), (w, h), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(bar, 0.60, img, 0.40, 0, img)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (8, y0 + lh * i + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)


def calibrate_color(sample_clip: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Interactive colour-calibration UI.

    Workflow
    --------
    1. A file dialog opens — pick a reference clip (or pass *sample_clip*).
    2. The clip plays in a loop.  Press SPACE to pause.
    3. While paused: left-click to place polygon vertices around the
       target colour; right-click to undo the last vertex.
    4. Press ENTER (with >= 3 vertices) to lock in the polygon and preview
       which pixels the derived colour range matches (shown in cyan).
    5. Press ENTER again to accept, or C to clear and retry.
    6. Press ESC at any point to skip calibration entirely.

    Returns (lower_hsv, upper_hsv) as numpy uint8 arrays.
    """
    if sample_clip is None:
        sample_clip = _pick_sample_clip()
    if sample_clip is None:
        print("Calibration skipped — using built-in thresholds.")
        return _BLUE_LOWER.copy(), _BLUE_UPPER.copy()

    cap = cv2.VideoCapture(str(sample_clip))
    if not cap.isOpened():
        print(f"Cannot open '{sample_clip}' — using built-in thresholds.")
        return _BLUE_LOWER.copy(), _BLUE_UPPER.copy()

    fps      = cap.get(cv2.CAP_PROP_FPS) or 25.0
    play_ms  = max(1, int(1000 / fps))

    WIN = "Colour Calibration"
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

    playing      = True
    display      = None          # current display-sized BGR frame
    polygon: list[tuple[int, int]] = []
    colour_range = None          # (lower, upper) once polygon is confirmed

    def on_mouse(event, x, y, flags, _):
        # Only allow edits while paused and before the range is confirmed.
        if playing or colour_range is not None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            polygon.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and polygon:
            polygon.pop()

    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        # ── advance / loop clip ──────────────────────────────────────────────
        if playing:
            ret, raw = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, raw = cap.read()
            if ret:
                display = _resize(raw, max_side=800)

        if display is None:
            if cv2.waitKey(30) & 0xFF == 27:
                break
            continue

        # ── composite display image ──────────────────────────────────────────
        vis = display.copy()

        # Polygon drawing overlay
        if polygon:
            pts_arr = np.array(polygon, dtype=np.int32)

            if len(polygon) >= 3 and colour_range is None:
                ov = vis.copy()
                cv2.fillPoly(ov, [pts_arr], (0, 255, 0))
                cv2.addWeighted(ov, 0.25, vis, 0.75, 0, vis)
                cv2.line(vis, polygon[-1], polygon[0], (0, 200, 0), 1)

            if len(polygon) >= 2:
                cv2.polylines(vis, [pts_arr], isClosed=False,
                              color=(0, 255, 0), thickness=2)
            for pt in polygon:
                cv2.circle(vis, pt, 5, (0, 255, 0), -1)

        # Colour-match preview (after polygon accepted)
        if colour_range is not None:
            lo, hi       = colour_range
            colour_mask  = cv2.inRange(
                cv2.cvtColor(display, cv2.COLOR_BGR2HSV), lo, hi
            )
            hit                     = display.copy()
            hit[colour_mask > 0]    = (255, 255, 0)   # cyan highlight (BGR)
            cv2.addWeighted(vis, 0.55, hit, 0.45, 0, vis)

        # ── HUD text ─────────────────────────────────────────────────────────
        if playing:
            hud = ["SPACE  pause/resume   |   ESC  skip calibration"]
        elif colour_range is not None:
            lo, hi = colour_range
            hud = [
                f"Matched pixels shown in cyan   "
                f"HSV [{lo[0]}-{hi[0]}, {lo[1]}-{hi[1]}, {lo[2]}-{hi[2]}]",
                "ENTER  accept and continue   |   C  clear and retry   |   ESC  skip",
            ]
        else:
            hud = [
                "Left-click: add polygon vertex   Right-click: undo last point",
                f"Vertices: {len(polygon)}   "
                "ENTER confirm (need >= 3)   |   C clear   |   ESC skip",
            ]
        _draw_hud(vis, hud)

        cv2.imshow(WIN, vis)

        # ── key handling ─────────────────────────────────────────────────────
        key = cv2.waitKey(play_ms if playing else 30) & 0xFF

        if key == 27:                           # ESC — skip
            colour_range = None
            break
        elif key == ord(' '):                   # SPACE — toggle play
            playing = not playing
            if playing:
                polygon.clear()
                colour_range = None
        elif key in (10, 13):                   # ENTER / Return
            if colour_range is not None:
                break                           # accepted
            elif not playing and len(polygon) >= 3:
                colour_range = _hsv_range_from_polygon(display, polygon)
        elif key in (ord('u'), ord('z')):       # undo last vertex
            if polygon:
                polygon.pop()
            colour_range = None
        elif key == ord('c'):                   # clear
            polygon.clear()
            colour_range = None

        # detect window close (X button)
        try:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                colour_range = None
                break
        except cv2.error:
            break

    cap.release()
    cv2.destroyAllWindows()

    if colour_range is None:
        print("Calibration skipped — using built-in thresholds.")
        return _BLUE_LOWER.copy(), _BLUE_UPPER.copy()

    lo, hi = colour_range
    print(f"Calibrated colour range: HSV [{lo[0]}-{hi[0]}, {lo[1]}-{hi[1]}, {lo[2]}-{hi[2]}]")
    return lo, hi


# ── Frame extraction ─────────────────────────────────────────────────────────

def extract_frames(video_path: Path, num_frames: int) -> list[np.ndarray]:
    """Return up to *num_frames* evenly-spaced BGR frames from an MP4."""
    cap   = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return []

    indices = [int(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()
    return frames


# ── Per-frame detectors ──────────────────────────────────────────────────────

def _target_near_skin(frame: np.ndarray) -> bool:
    """Primary detector: target colour pixels adjacent to skin-coloured pixels."""
    hsv          = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    colour_mask  = cv2.inRange(hsv, _BLUE_LOWER, _BLUE_UPPER)
    skin_mask    = cv2.inRange(hsv, _SKIN_LOWER, _SKIN_UPPER)
    kernel       = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (60, 60))
    skin_dilated = cv2.dilate(skin_mask, kernel, iterations=1)
    overlap      = cv2.bitwise_and(colour_mask, skin_dilated)
    frac         = np.count_nonzero(overlap) / (frame.shape[0] * frame.shape[1])
    return frac >= _PROXIMITY_THRESHOLD


def _target_blob_in_lower_frame(frame: np.ndarray) -> bool:
    """
    Fallback detector: medium-sized, shirt-proportioned blob of the target
    colour in the lower 85 % of the frame (top 15 % is typically sky).
    """
    h   = frame.shape[0]
    roi = frame[int(h * 0.15):, :]

    hsv         = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    colour_mask = cv2.inRange(hsv, _BLUE_LOWER, _BLUE_UPPER)
    kernel      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    colour_mask = cv2.morphologyEx(colour_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(colour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area    = roi.shape[0] * roi.shape[1]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (roi_area * _CONTOUR_MIN_FRAC < area < roi_area * _CONTOUR_MAX_FRAC):
            continue
        _, _, cw, ch = cv2.boundingRect(cnt)
        if 0.3 < cw / max(ch, 1) < 4.0:
            return True

    return False


def frame_has_target_colour(frame: np.ndarray) -> bool:
    small = _resize(frame)
    return _target_near_skin(small) or _target_blob_in_lower_frame(small)


# ── Clip-level check ─────────────────────────────────────────────────────────

def clip_has_target_colour(video_path: Path, num_frames: int) -> bool:
    """Return True if any sampled frame contains the target colour on a person."""
    for frame in extract_frames(video_path, num_frames):
        if frame_has_target_colour(frame):
            return True
    return False


# ── Main processing loop ─────────────────────────────────────────────────────

def process(input_dir: Path, output_dir: Path, num_frames: int, workers: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    mp4_files = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() == ".mp4")
    if not mp4_files:
        print(f"No MP4 files found under {input_dir}")
        return

    total    = len(mp4_files)
    n_workers = min(workers, total)
    print(f"Found {total} clip(s) — sampling {num_frames} frames each  [{n_workers} workers]\n")
    copied = 0

    # Detection runs in parallel threads; OpenCV releases the GIL during image
    # processing so threads genuinely overlap.  File copies stay on the main
    # thread (results arrive via as_completed) so there are no write races.
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_map = {
            executor.submit(clip_has_target_colour, vp, num_frames): (i + 1, vp)
            for i, vp in enumerate(mp4_files)
        }
        for future in as_completed(future_map):
            idx, video_path = future_map[future]
            rel = video_path.relative_to(input_dir)
            print(f"[{idx}/{total}] {rel} ... ", end="", flush=True)
            try:
                if future.result():
                    dest = output_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(video_path, dest)
                    print("YES — copied")
                    copied += 1
                else:
                    print("no")
            except Exception as exc:
                print(f"ERROR: {exc}")

    print(f"\nDone. {copied}/{total} clip(s) copied to {output_dir}")


def main() -> None:
    global _BLUE_LOWER, _BLUE_UPPER

    parser = argparse.ArgumentParser(
        description=(
            "Find MP4 clips where a surfer wears a target-colour shirt and copy them. "
            "A calibration UI opens first to let you sample the colour from a reference clip."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_dir",  type=Path, help="Root folder with MP4 clips")
    parser.add_argument("output_dir", type=Path, help="Destination folder for matching clips")
    parser.add_argument(
        "--frames", type=int, default=10, metavar="N",
        help="Number of frames to sample per clip",
    )
    parser.add_argument(
        "--sample", type=Path, metavar="CLIP",
        help="Reference clip for colour calibration (skips the file dialog)",
    )
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 4, metavar="N",
        help="Number of parallel worker threads",
    )
    parser.add_argument(
        "--no-calibrate", action="store_true",
        help="Skip calibration entirely and use built-in blue-shirt thresholds",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"Error: '{args.input_dir}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    if not args.no_calibrate:
        _BLUE_LOWER, _BLUE_UPPER = calibrate_color(sample_clip=args.sample)

    process(args.input_dir, args.output_dir, args.frames, args.workers)


if __name__ == "__main__":
    main()
