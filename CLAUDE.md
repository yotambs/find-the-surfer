# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project does

Scans a folder tree of MP4 surfing clips and copies any clip that contains a surfer wearing a target-colour shirt to a destination folder. Detection uses pure OpenCV image processing — no external APIs.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run (calibration UI opens first)
python find_surfer.py <input_dir> <output_dir>

# Skip calibration (use built-in blue-shirt thresholds)
python find_surfer.py <input_dir> <output_dir> --no-calibrate

# Provide the reference clip directly (skips the file dialog)
python find_surfer.py <input_dir> <output_dir> --sample /path/to/clip.mp4

# Control how many frames are sampled per clip (default: 10)
python find_surfer.py <input_dir> <output_dir> --frames 8
```

## Architecture

Single-file Python script (`find_surfer.py`) with four sections:

1. **Calibration UI** (`calibrate_color`) — On startup, opens a tkinter file dialog to pick a reference clip, then plays the clip in a loop inside an OpenCV window.  The user pauses with SPACE, draws a polygon around the target colour by left-clicking, and presses ENTER to derive an HSV range from the polygon pixels (2nd–98th percentile ± padding).  A cyan highlight preview shows which pixels the range matches before final acceptance.  The derived `(lower_hsv, upper_hsv)` arrays overwrite the global `_BLUE_LOWER` / `_BLUE_UPPER` constants used by all downstream detectors.

2. **Frame extraction** (`extract_frames`) — OpenCV reads each MP4 and returns N evenly-spaced BGR frames.

3. **Per-frame detection** (`frame_has_target_colour`) — Two detectors run in series:
   - *Primary* (`_target_near_skin`): dilates the skin-colour mask and ANDs it with the target-colour mask; a sufficient overlap fraction means a person is wearing the target colour.
   - *Fallback* (`_target_blob_in_lower_frame`): looks for a medium-sized, shirt-proportioned blob of the target colour in the lower 85 % of the frame.

4. **File copy** (`process`) — Walks `input_dir` recursively for `*.mp4` files, calls the detector, and copies matches to `output_dir` preserving the subfolder structure.

**Input layout:**
```
input_dir/
  session_a/
    clip1.mp4
  session_b/
    clip2.mp4
```

**Output layout** mirrors the input subfolder structure under `output_dir`.

## Key constants (in `find_surfer.py`)

| Constant | Purpose |
|---|---|
| `_BLUE_LOWER` / `_BLUE_UPPER` | HSV range for the target colour (updated by calibration) |
| `_SKIN_LOWER` / `_SKIN_UPPER` | Fixed HSV range for skin tones |
| `_PROXIMITY_THRESHOLD` | Minimum overlap fraction (blue-near-skin detector) |
| `_CONTOUR_MIN/MAX_FRAC` | Blob size bounds as a fraction of the ROI area |
