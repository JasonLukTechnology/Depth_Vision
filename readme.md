# Stereo Vision Navigation System

This project provides a stereo vision-based depth mapping and obstacle detection system for autonomous navigation. It processes stereo image pairs to create depth maps, detect obstacles, and determine navigation decisions.

## Features

- Depth map generation from stereo camera images
- Obstacle detection with configurable distance thresholds
- Navigation decision-making (left turn, right turn, stop, or continue)
- Fast, accurate matching: SGBM at half resolution by default (3-4.3x faster than the original
  full-resolution StereoBM, ~5x fewer edge pixels misread as obstacle); StereoBM still selectable
- Vectorized (NumPy) obstacle detection with a small-blob noise filter
- Live camera mode with decision smoothing (stops immediately, steadies turns)
- Built-in calibration tools: chessboard capture, stereo calibration, distance-model fitting
- Visual output of depth maps and detected obstacles

## Installation

### Prerequisites

- Python 3.8+ (tested on 3.12)
- OpenCV
- NumPy
- [StereoVision](https://github.com/erget/StereoVision) library - only for the calibration step;
  navigation loads the exported calibration files directly, so the robot doesn't need it

### Setup

1. Clone this repository:
   ```
   git clone https://github.com/yourusername/stereo_vision.git
   cd stereo_vision
   ```

2. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Calibrate your stereo camera (creates the `calib_result` folder) - see the [Calibration guide](#calibration-guide).

## Usage

### Basic Usage

Process a stereo image with default settings:

```bash
python -m stereo_vision.stereo_depth_map path/to/stereo_image.jpg
```

### Advanced Options

Specify detection distance and orientation:

```bash
python -m stereo_vision.stereo_depth_map path/to/stereo_image.jpg --distance 40 --downward --calib calib_result
```

| Option | Default | Meaning |
|---|---|---|
| `--distance` | 30 | Detection distance in cm |
| `--downward` | off | Camera tilted down (scans from row 100, distance shifted by 10 cm) |
| `--calib` | `calib_result` | StereoVision calibration folder |
| `--min-blob` | 50 | Noise filter: ignore obstacle regions smaller than this many pixels (0 = off). Untuned; adjust on real footage |
| `--quiet` | off | Print only the final decision |
| `--matcher` | `sgbm` | `sgbm` (best quality) or `bm` (the original StereoBM) |
| `--scale` | 0.5 | Matching resolution: `0.5` = half (fast) or `1` = full (finest distance steps) |
| `--camera N` | - | Live mode: read camera N instead of an image (give either an image or `--camera`) |
| `--smooth` | 5 | Live mode: decision smoothing window in frames (1 = off) |
| `--no-show` | off | Live mode: no preview window |

Input must be a 1280x480 side-by-side stereo photo (left camera on the left half).

> **Note:** `num_disparities=96` (full-resolution pixels) lets the default engine output raw disparities up to
> 1504, which with the default distance model reaches obstacles down to ≈18 cm. If you lower it, close distances
> become undetectable (e.g. 64 → nothing closer than ≈50 cm); a warning is printed when a requested distance is
> out of range.

### Live Camera Mode

Run continuously on a side-by-side stereo camera (1280x480 frames); press `q` in the preview to quit:

```bash
python -m stereo_vision.stereo_depth_map --camera 0 --distance 40
```

Single frames flicker, so decisions are smoothed over the last `--smooth` frames: a turn or "clear"
only takes effect when it wins a majority of them, while **"Blocked - stop" takes effect immediately**
and is only lifted once most recent frames agree the way is open. From code, pass
`on_decision=callback` to `run_live` to receive each smoothed `(result, angle)` (e.g. to drive motors).

### Performance

Measured end to end (rectify + match + detect + decide) on a desktop x86 CPU limited to 4 and 1
threads, using synthetic 1280x480 frames. **Not measured on ARM** (e.g. Raspberry Pi): expect every
number to be several times higher there; the relative gain is likely similar but untested.

| Pipeline | 4 threads | 1 thread |
|---|---|---|
| Before: StereoBM full-res + StereoVision rectify + colour map every frame | 13.9 ms | 29.4 ms |
| Now `--matcher bm --scale 1` (same matcher, new pipeline) | 14.2 ms | 22.8 ms |
| **Now default: SGBM at half resolution** | **4.7 ms** | **6.8 ms** |

Where a default frame's time goes now (1 thread): SGBM matching ~2/3, rectification ~5%,
detection ~7%, the rest (colour conversion, resizing, padding, decision) ~20%.

Accuracy against ground truth: synthetic scenes with a close object over a background, half of
them "hard" (low-texture band, weak-texture object, 12% exposure mismatch between the cameras,
sensor noise); mean of 10 scenes:

| Matcher | Coverage | Bad pixels (>1.5 px) | Edge pixels read as near | Background read as near | Missed obstacle pixels | Correct decisions |
|---|---|---|---|---|---|---|
| StereoBM block 23, full res (original) | 76.6% | 1.18% | 492 | 0 | 1845 | 10/10 |
| **SGBM block 5, half res (default)** | **79.2%** | 1.63% | **104** | **0** | **1327** | **10/10** |

Also checked, default vs original: no false obstacles anywhere in the background at any detection
limit (swept down to 5 px above the background disparity), "no obstacles" on empty scenes, a small
30 px box is detected in 10/10 scenes (77% vs 70% of its pixels), and a 10 px-wide pole is
detected in 9/10 scenes (original: 0/10). **Very thin obstacles (~6 px wide, e.g. a chair leg at a
distance) are not detected by either matcher.** The SGBM bad-pixel rate is a little higher: its
extra errors are in textureless background, far from the detection limit.

Where the speed comes from:

- **Half-resolution matching** (`--scale 0.5`): ~4x fewer pixels and half the disparity range; the
  result is upsampled back to 640x480, so detection, thresholds and the distance model are unchanged.
  Distances come in slightly coarser steps (a fitted model's residuals were ~1 cm vs 0.2 cm full-res).
- **Rectify straight to half resolution**: the source is area-downsampled and remapped with
  half-resolution maps (1.2 ms -> 0.4 ms per frame on 1 thread) instead of rectifying full size and
  shrinking; distances agree within 0.4 px of disparity.
- **Detection on the ROI's bounding box** instead of the whole frame: identical results, ~2x less work.
- **Row cropping**: without a preview only the rows the detector scans (+32 rows margin) are rectified
  and matched. StereoBM gives bit-identical results; SGBM differs on ~1% of edge pixels with no
  accuracy loss, never in the decision.
- **Lazy colour map**: the JET visualisation is built only when something displays/saves it.
- **Fixed-point rectification maps** loaded once; bilinear instead of nearest-neighbour sampling
  (smoother edges for sub-pixel matching; not measurable on the synthetic rig).
- Measured and **rejected**: starting the disparity search above the background (e.g. at 32 px) to
  skip far-away work. 27% faster, but background below the search range gets mismatched into it:
  ~1000 false obstacle pixels per scene and only 3/10 correct decisions.
- **Live mode** reads the camera in a background thread and always processes the newest frame,
  so a slow frame never makes the robot react to old images (it waits up to 10 s for a slow
  camera's first frame, 2 s for later ones).

SGBM parameters (`SGBM_PARAMS`) are tuned on synthetic scenes only; check them on your own footage.

### Visual Example

Save the disparity map, frames and block map (detected obstacle pixels in red) to `output/`:

```bash
python examples/obstacle_detection.py path/to/stereo_image.jpg --distance 60 --no-show
```

### Running Tests

```bash
python -m unittest discover -s tests -v
```

### Using as a Library

```python
from stereo_vision.stereo_depth_map import process_stereo_image

# Progress lines go through the `logging` module; enable them if you want to see them
import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")

# Process an image with 30cm detection distance
result, angle = process_stereo_image("path/to/image.jpg", 30)

# Check the navigation decision
if result == 1:
    print(f"Turn left {angle} degrees")
elif result == 2:
    print(f"Turn right {angle} degrees")
elif result == 0:
    print("Continue straight")
else:
    print("Stop - obstacle ahead")
```

## Calibration Guide

Calibration has two parts, both done with `python -m stereo_vision.calibrate`:

1. **Stereo calibration** - lens distortion and rectification maps, so the left and right rows line up.
2. **Distance fit** - the line that converts raw disparity to centimetres for *your* rig.

Redo **both** whenever the cameras move relative to each other (even slightly), the lenses/focus
change, or the resolution changes. Redo the **distance fit** whenever you change the StereoBM
parameters (`DEFAULT_PARAMS`), since they change the measured disparity.

### 1. Print a chessboard

- Print a chessboard with **10 x 7 squares** (= **9 x 6 inner corners**, the defaults) on A4/Letter.
- Glue it to something **flat and rigid** (cardboard, clipboard); a bent board ruins calibration.
- Measure one square with a ruler, in **cm** (e.g. `2.5`). This sets the unit of the reported baseline.
- Other boards work: pass their inner-corner counts with `--rows` / `--columns`.

### 2. Capture chessboard pairs

```bash
python -m stereo_vision.calibrate capture --camera 0 --out calib_photos --count 20
```

A preview opens; the text turns green when the board is found in **both** halves. Press `SPACE` to
save (only green frames are saved), `q` to stop. Tips for a good set of **15-30 pairs**:

- Fill different parts of the frame: centre, all four corners, left and right edges.
- Vary distance (near and far) and tilt the board up to ~30 degrees in different directions.
- Hold the board **still** when saving (motion blur shifts the corners) and keep it fully visible.
- Good, even lighting; avoid glare on the board.

You can also use photos taken another way: any folder of 1280x480 side-by-side images works.

### 3. Compute the calibration

```bash
python -m stereo_vision.calibrate calibrate calib_photos --square 2.5
```

Output (from a test run):

```
Skipped pair_99_bad.png: chessboard not found in both halves
Calibrated from 15 pairs (1 skipped): epipolar error 0.041 px, baseline 6.00 cm
Exported to calib_result
```

- Pairs where either half has no detectable board are skipped and listed; at least 10 usable pairs are required.
- **Epipolar error**: average distance (pixels) of each corner from where the other camera says it
  must lie. Below ~0.5 px is good, ~1 px is usable; above that, recapture (blur, a bent board or
  too little variety are the usual causes).
- **Baseline**: distance between the two cameras in the unit of `--square`. Check it against a
  ruler; a large mismatch means a wrong `--square` or a bad set.
- The calibration is written as `.npy` files into `calib_result/` (`--calib` to change):
  camera matrices, distortion coefficients, rectification/undistortion maps, etc.
  **Don't move the cameras afterwards.**

### 4. Fit the distance model

Stereo geometry gives `disparity = focal_length * baseline / distance`, so the navigation uses

```
raw_disparity = disparity_scale / distance_cm + disparity_offset
```

(`raw` = StereoBM's output, which is pixels x 16). The built-in default is derived from the author's
camera (it reproduces the original raw thresholds 1220 at 28.85 cm and 950 at 62 cm), so fit your own:

1. Place a **flat, textured** object (a box with print on it, a patterned board - plain walls give no
   disparity) facing the camera, centred in front of it.
2. Take a photo at each of several distances covering your detection range, e.g. 35-90 cm in 5-10 cm
   steps, and **name each photo by its distance**: `35cm.png`, `40cm.png`, `62.5cm.png`...
   (save with `capture`, any camera tool, or a few frames from live mode).
3. Run:

```bash
python -m stereo_vision.calibrate fit-distance distance_photos
```

It measures the median disparity in a centre patch (`--roi X Y W H` in left-frame pixels if your
object is elsewhere), fits the curve and saves `calib_result/distance_model.json`, which the
navigation then uses automatically (the CLI logs "Using fitted distance model ..."). Output from a
test run:

```
    35.0 cm  disparity  1358.0  residual -0.1 cm
    ...
    90.0 cm  disparity   516.0  residual -1.1 cm
Fitted DistanceModel(disparity_scale=48032.0, disparity_offset=-11.0) from 8 samples (35-90 cm); max |residual| 1.1 cm
```

- **Residuals** = real distance minus the distance the model predicts from each photo. On a real
  camera expect a few cm at most; a large one points to a mislabelled photo, a patch that missed
  the object (adjust `--roi`) or a textureless surface. Retake that photo.
- **disparity_scale** is roughly `focal_length_px * baseline_cm * 16` (here 500 x 6 x 16 = 48000),
  a quick sanity check against your rig; **disparity_offset** should be small compared to it.
- The obstacle thresholds (`NEAR_CM`, `MID_CM`) are in centimetres, so they follow the fitted model.
- Detection distances must be > 0 cm (> 10 cm with `--downward`, which subtracts 10 cm).

### 5. Check it

```bash
python -m stereo_vision.stereo_depth_map distance_photos/40cm.png --distance 50
```

The logged "Nearest obstacle" should be close to 40 cm (the test run logged `~40 cm`) and the
decision should be a stop or turn.
Note: the default matcher range (`num_disparities=96`) tops out at a raw disparity of 1504; if your
fitted model needs more for your closest distances, a warning tells you to raise `num_disparities`
(then redo step 4). Fit with the same `--matcher` / `--scale` you navigate with (both default to
the navigation defaults).

## Project Structure

- `stereo_vision/` - Main package directory
  - `stereo_depth_map.py` - Core functionality (depth map, obstacle detection, navigation decision, live mode)
  - `calibrate.py` - Calibration tools (capture, calibrate, fit-distance)
- `examples/` - Example usage and demonstrations
- `tests/` - Unit tests
- `calib_result/` - Calibration data (`.npy` files + `distance_model.json`), created by `calibrate.py`

## License

This project is licensed under the MIT License - see the [license.md](license.md) file for details.

## Acknowledgements

- OpenCV for computer vision algorithms
- StereoVision library for the stereo calibration step
