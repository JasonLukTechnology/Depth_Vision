# Stereo Vision Navigation System

This project provides a stereo vision-based depth mapping and obstacle detection system for autonomous navigation. It processes stereo image pairs to create depth maps, detect obstacles, and determine navigation decisions.

## Features

- Depth map generation from stereo camera images
- Obstacle detection with configurable distance thresholds
- Navigation decision-making (left turn, right turn, stop, or continue)
- Vectorized (NumPy) obstacle detection with a small-blob noise filter
- Visual output of depth maps and detected obstacles

## Installation

### Prerequisites

- Python 3.6+
- OpenCV
- NumPy
- [StereoVision](https://github.com/erget/StereoVision) library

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

3. Ensure you have calibration data in the `calib_result` folder. If not, you'll need to calibrate your stereo camera first.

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

Input must be a 1280x480 side-by-side stereo photo (left camera on the left half).

> **Note:** the default `num_disparities=96` lets the matcher output raw disparities up to 1520, which covers
> every detection distance down to 0 cm. If you lower it, close distances become undetectable (e.g. 64 → nothing
> closer than ≈54 cm); a warning is printed when the requested distance is out of the matcher's range.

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

## Calibration

For accurate depth mapping, you need to calibrate your stereo camera setup:

1. Capture calibration images using a checkerboard pattern
2. Use the StereoVision library to calculate calibration parameters
3. Save the calibration files to the `calib_result` folder

## Project Structure

- `stereo_vision/` - Main package directory
  - `stereo_depth_map.py` - Core functionality (depth map, obstacle detection, navigation decision)
- `examples/` - Example usage and demonstrations
- `tests/` - Unit tests
- `calib_result/` - Calibration data directory

## License

This project is licensed under the MIT License - see the [license.md](license.md) file for details.

## Acknowledgements

- OpenCV for computer vision algorithms
- StereoVision library for camera calibration utilities
