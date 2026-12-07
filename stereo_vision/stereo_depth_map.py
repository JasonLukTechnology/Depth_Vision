"""
Stereo Vision Depth Mapping and Obstacle Detection System

This module processes stereo image pairs to create depth maps and detect obstacles
for navigation assistance.

Pipeline (each step is a reusable function so callers such as
examples/obstacle_detection.py can run it once and reuse the intermediate results):

    split_stereo_image  ->  Rectifier.rectify  ->  DisparityEngine.compute
        ->  create_block_map (obstacle pixels)  ->  analyze_block_list (turn decision)

Speed/quality design (measured on synthetic scenes with ground truth, see README "Performance"):
  * DisparityEngine defaults to SGBM (3-way) at HALF resolution: ~5x fewer edge/false-near
    pixels than full-res StereoBM and 3-4.3x faster end to end. Results are upsampled to 640x480 raw
    disparity, so detection, thresholds and the distance model don't care which engine ran.
  * Only the image rows the detector scans are rectified and matched (when no full-frame
    visualisation is needed), and the colour map is only built if something displays it.
  * Rectification uses fixed-point remap maps loaded straight from the calibration .npy files,
    so StereoVision is only needed for the calibration step, not on the robot; it rectifies
    straight to the matching resolution, and detection works on the ROI's bounding box only.
  * Live mode reads the camera in a background thread and always processes the newest frame.

`compute_depth_from_frame` bundles the first three steps (`compute_depth` does the same
for an image file), `navigate` the last two, `process_stereo_image` runs the whole thing for
one image file and `run_live` runs it continuously on a stereo camera with DecisionSmoother.

Distances are converted with a 1/distance DistanceModel. The built-in default comes from the
author's camera; stereo_vision/calibrate.py fits a new one for your rig and saves it next to
the calibration files (distance_model.json), where load_distance_model picks it up.
"""
import json
import logging
import threading
import time
import warnings
from collections import Counter, deque
from dataclasses import dataclass
from functools import cached_property
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# Library logs at INFO; the CLI entry points call setup_logging() so output still shows by default
log = logging.getLogger(__name__)

# Disparity engine defaults: which matcher, and the resolution it runs at (1 = full 640x480,
# 0.5 = 320x240, ~4x fewer pixels and half the disparity range -> ~8x less matching work).
DEFAULT_MATCHER = 'sgbm'
DEFAULT_SCALE = 0.5

# StereoBM parameters (the original preset; block sizes are at the matching resolution, so this
# preset is meant for scale=1: `--matcher bm --scale 1`)
BM_PARAMS = {
    'sad_window_size': 23,      # SAD Windows Size (odd 5-255)
    'pre_filter_size': 255,     # Pre Filter Size (odd 5-255)
    'pre_filter_cap': 55,       # Pre Filter Cap (1-63)
    'min_disparity': 0,         # Min Disparity
    # Number of disparities in FULL-resolution pixels (DisparityEngine scales it; the scaled value
    # must stay a multiple of 16). 96 -> max raw disparity ~1520, which with the default
    # DistanceModel reaches obstacles down to ~18 cm, so the 30 cm default and the NEAR (1220)
    # turn branches are reachable. (64 capped at 1008 = ~54 cm: the 30 cm default never fired.)
    'num_disparities': 96,
    'texture_threshold': 0,     # Texture Threshold
    'uniqueness_ratio': 8,      # Uniqueness Ratio
    'speckle_range': 40,        # Speckle Range (StereoBM: in raw x16 units, 40 = 2.5 px)
    'speckle_window_size': 300  # Speckle Size
}

# StereoSGBM parameters (default engine, tuned for scale=0.5 on synthetic scenes with ground truth;
# untuned on real footage). SGBM adds smoothness penalties across the image, so it keeps object
# edges tighter than block matching. The penalties/uniqueness below were chosen so that, unlike
# looser settings, SGBM does not smear a ~6 px disparity bias into low-texture background
# (which caused false stops when the detection limit was close to the background disparity).
SGBM_PARAMS = {
    'block_size': 5,            # matching window at the matching resolution (odd, 1-11)
    'min_disparity': 0,
    'num_disparities': 96,      # FULL-resolution pixels, as for BM
    'p1_factor': 8,             # P1 = p1_factor * block^2: penalty for +-1 px disparity changes
    'p2_factor': 16,            # P2 = p2_factor * block^2: penalty for larger jumps (P2 > P1);
                                # 32 over-smoothed weak texture into wrong disparities
    'disp12_max_diff': 1,       # left-right consistency check: drops occluded/mismatched pixels
    'uniqueness_ratio': 15,     # reject ambiguous matches (10 let wrong low-texture matches through)
    'pre_filter_cap': 31,
    'speckle_window_size': 100,
    'speckle_range': 2,         # SGBM multiplies this by 16 internally (unlike StereoBM)
}
MATCHER_PARAMS = {'bm': BM_PARAMS, 'sgbm': SGBM_PARAMS}

# Rows matched above/below the detection rows when cropping, so the matcher's window and SGBM's
# vertical aggregation see the same context as on the full frame
CROP_MARGIN = 32
INVALID_DISPARITY = -16          # fill value for rows that were not matched (any value < 0 = invalid)

# Folder holding the StereoVision calibration output (relative to the working directory)
CALIB_FOLDER = 'calib_result'

# Stereo image layout: one side-by-side photo, left half = left camera, right half = right camera
IMG_HEIGHT = 480
IMG_WIDTH = 640
PHOTO_WIDTH = 1280

# Horizontal centre of the robot's path in image pixels (tuned for this camera, not IMG_WIDTH/2)
MID_POINT = 315

# Region of interest scanned for obstacles (pixel coordinates in the left/rectified frame)
# Left scan bound. The matcher has no valid matches in roughly the first num_disparities columns
# (~96 px at full resolution with either engine); pixels there are invalid (< 0), never trigger.
DETECT_X_MIN = 90
DETECT_X_MAX = 630
DETECT_Y_MAX = 470
UPPER_ROWS_END = 300         # rows above this are "upper part" of the frame ...
CENTER_GAP_X = (230, 470)    # ... where the centre columns are skipped (only the sides are scanned)
Y_MIN_FORWARD = 150          # first scanned row when looking forward
Y_MIN_DOWNWARD = 100         # first scanned row when looking downward

# Distance <-> RAW StereoBM disparity (StereoBM returns disparity * 16, fixed-point) follows
# stereo geometry, disparity = focal * baseline / distance, so the model is
#     raw_disparity = DISPARITY_SCALE / distance_cm + DISPARITY_OFFSET
# (a straight line, as used before, was off by up to ~8 cm over 35-90 cm).
# Larger disparity = closer object. Re-fit it for your camera with
# `python -m stereo_vision.calibrate fit-distance` (see README "Calibration guide").
DOWNWARD_OFFSET_CM = 10      # looking downward, the detection distance is shifted by 10 cm
DISTANCE_MODEL_FILE = 'distance_model.json'  # fitted model, stored inside the calibration folder

# Distance thresholds used by analyze_block_list to grade how close the nearest obstacle is.
# Expressed in cm so they follow a re-fitted DistanceModel.
NEAR_CM = 28.85              # obstacle very close -> sharper turn
MID_CM = 62.0                # obstacle close-ish  -> moderate turn
# The author's original camera used the raw thresholds 1220 (near) and 950 (mid) at the distances
# above; the default model is the 1/distance curve through exactly those two points, so turn
# decisions on that camera are unchanged.
NEAR_RAW_ORIGINAL = 1220
MID_RAW_ORIGINAL = 950

# Noise filter: hit regions (8-connected) smaller than this many pixels are dropped before
# analysis, because analyze_block_list uses the x-min/x-max/max-disparity of ALL hits and a
# single stray pixel could otherwise flip the decision. 0 disables it. Untuned default:
# adjust on real footage (a 23 px StereoBM block covers 529 px, so real obstacles are far larger).
MIN_BLOB_AREA = 50

# Detection results
RESULT_PASS = 0
RESULT_LEFT_TURN = 1
RESULT_RIGHT_TURN = 2
RESULT_BLOCKED = 3


class DistanceModel(NamedTuple):
    """Stereo distance model: raw_disparity = disparity_scale / cm + disparity_offset."""
    disparity_scale: float       # ~ focal_px * baseline_cm * 16 (raw disparity * cm)
    disparity_offset: float      # raw disparity at infinite distance (~0 for an ideal rig)

    @classmethod
    def through(cls, point_a, point_b):
        """The model passing exactly through two (distance_cm, raw_disparity) points."""
        (cm_a, raw_a), (cm_b, raw_b) = point_a, point_b
        scale = (raw_a - raw_b) / (1 / cm_a - 1 / cm_b)
        return cls(scale, raw_b - scale / cm_b)

    def disparity_at(self, distance_cm):
        """Raw disparity (float) expected for an object at `distance_cm` (> 0)."""
        if distance_cm <= 0:
            raise ValueError(f"distance must be > 0 cm, got {distance_cm}")
        # round(): float noise must not move a threshold like 1220.0 to 1219.9999999
        return round(self.disparity_scale / distance_cm + self.disparity_offset, 6)

    def distance_at(self, raw_disparity):
        """Distance in cm (float) for a raw disparity value; inf when at/below the offset."""
        excess = raw_disparity - self.disparity_offset
        return self.disparity_scale / excess if excess > 0 else float("inf")


DEFAULT_DISTANCE_MODEL = DistanceModel.through((NEAR_CM, NEAR_RAW_ORIGINAL),
                                               (MID_CM, MID_RAW_ORIGINAL))


@lru_cache(maxsize=None)
def default_engine():
    """Shared default DisparityEngine (matchers are reusable; build them once)."""
    return DisparityEngine()


def load_distance_model(calib_folder=CALIB_FOLDER):
    """Fitted DistanceModel from <calib_folder>/distance_model.json, or the built-in default."""
    path = Path(calib_folder) / DISTANCE_MODEL_FILE
    if not path.exists():
        return DEFAULT_DISTANCE_MODEL
    model = DistanceModel(**json.loads(path.read_text()))
    if model.disparity_scale <= 0:
        raise ValueError(f"{path}: disparity_scale must be positive (closer = larger disparity)")
    log.info("Using fitted distance model from %s: %s", path, model)
    return model


@dataclass
class DepthResult:
    """Everything produced by the depth stage, so callers never have to recompute it."""
    left_frame: np.ndarray       # left BGR frame (unrectified), for display/overlays
    right_frame: np.ndarray      # right BGR frame (unrectified)
    disparity: np.ndarray        # full-res raw int16 disparity (pixels * 16, < 0 invalid)
    max_disparity: int           # largest raw disparity the engine can output with its params

    @cached_property
    def disparity_color(self):
        """JET-coloured disparity for display; built on first use only (saves ~2 ms/frame)."""
        return colorize_disparity(self.disparity)


def cm_to_disparity(distance_cm, downward=False, model=DEFAULT_DISTANCE_MODEL):
    """Convert a detection distance (cm) to the raw-disparity limit used for detection.

    Looking downward the distance is shortened by DOWNWARD_OFFSET_CM, so it must exceed that.
    """
    if downward:
        distance_cm -= DOWNWARD_OFFSET_CM
    return int(model.disparity_at(distance_cm))


def disparity_to_cm(raw_disparity, model=DEFAULT_DISTANCE_MODEL):
    """Inverse of cm_to_disparity (forward-looking): raw disparity -> distance in cm (float, may be inf)."""
    return round(model.distance_at(raw_disparity), 1)


def init_stereo_bm(params=None):
    """
    Initialize the StereoBM object with given parameters (num_disparities as given, unscaled).

    `params` may be partial: missing keys fall back to BM_PARAMS.
    """
    params = {**BM_PARAMS, **(params or {})}

    # Validate up front: OpenCV only complains later, inside compute(), with a cryptic assertion
    if params['num_disparities'] <= 0 or params['num_disparities'] % 16:
        raise ValueError("num_disparities must be a positive multiple of 16")
    if params['sad_window_size'] < 5 or params['sad_window_size'] % 2 == 0:
        raise ValueError("sad_window_size must be odd and >= 5")

    sbm = cv2.StereoBM_create(
        numDisparities=params['num_disparities'],
        blockSize=params['sad_window_size'],
    )
    sbm.setPreFilterType(cv2.STEREO_BM_PREFILTER_XSOBEL)
    sbm.setPreFilterSize(params['pre_filter_size'])
    sbm.setPreFilterCap(params['pre_filter_cap'])
    sbm.setMinDisparity(params['min_disparity'])
    sbm.setTextureThreshold(params['texture_threshold'])
    sbm.setUniquenessRatio(params['uniqueness_ratio'])
    sbm.setSpeckleRange(params['speckle_range'])
    sbm.setSpeckleWindowSize(params['speckle_window_size'])

    return sbm


def init_stereo_sgbm(params=None):
    """Initialize StereoSGBM (3-way mode: fast, multithreaded) from SGBM_PARAMS-style params."""
    params = {**SGBM_PARAMS, **(params or {})}
    if params['num_disparities'] <= 0 or params['num_disparities'] % 16:
        raise ValueError("num_disparities must be a positive multiple of 16")
    block = params['block_size']
    if block < 1 or block % 2 == 0:
        raise ValueError("block_size must be odd and >= 1")
    return cv2.StereoSGBM_create(
        minDisparity=params['min_disparity'],
        numDisparities=params['num_disparities'],
        blockSize=block,
        P1=params['p1_factor'] * block * block,
        P2=params['p2_factor'] * block * block,
        disp12MaxDiff=params['disp12_max_diff'],
        preFilterCap=params['pre_filter_cap'],
        uniquenessRatio=params['uniqueness_ratio'],
        speckleWindowSize=params['speckle_window_size'],
        speckleRange=params['speckle_range'],
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def max_raw_disparity(matcher):
    """Largest raw (x16) disparity an OpenCV matcher can return: (min + num - 1) * 16."""
    return (matcher.getMinDisparity() + matcher.getNumDisparities() - 1) * 16


class DisparityEngine:
    """
    A stereo matcher plus the resolution it runs at.

    compute() always returns FULL-resolution raw disparity (pixels x 16, int16), whatever the
    matcher or scale, so everything downstream (detection, thresholds, DistanceModel) is shared.
    At scale 0.5 the images are area-downsampled, matched, and the result is upsampled
    (nearest) with values doubled (a 10 px shift at half size is 20 px at full size).
    Pass prescaled=True when the pair is already at the matching resolution (the Rectifier can
    rectify straight to it, which is ~3x cheaper than rectifying full size and shrinking).

    min_disparity / num_disparities are given in full-resolution pixels and scaled here.
    (Raising min_disparity to skip far-away disparities was measured and rejected: background
    below the search range gets mismatched into it -> false obstacles and wrong decisions.)
    """

    def __init__(self, matcher=DEFAULT_MATCHER, scale=DEFAULT_SCALE, params=None):
        if matcher not in MATCHER_PARAMS:
            raise ValueError(f"matcher must be one of {sorted(MATCHER_PARAMS)}")
        if scale not in (1, 0.5):
            raise ValueError("scale must be 1 or 0.5")
        self.matcher, self.scale = matcher, float(scale)
        self.factor = int(round(1 / self.scale))        # 1 or 2
        self.params = {**MATCHER_PARAMS[matcher], **(params or {})}

        # Disparity range is given in full-resolution pixels; the matcher sees the scaled range
        scaled = {**self.params,
                  'min_disparity': self.params['min_disparity'] // self.factor,
                  'num_disparities': self.params['num_disparities'] // self.factor}
        init = init_stereo_bm if matcher == 'bm' else init_stereo_sgbm
        self._matcher = init(scaled)
        self.max_disparity = max_raw_disparity(self._matcher) * self.factor

    def __repr__(self):
        return f"DisparityEngine(matcher={self.matcher!r}, scale={self.scale})"

    def compute(self, left_gray, right_gray, prescaled=False):
        """
        Rectified grayscale pair -> full-resolution raw disparity (int16, x16, < 0 invalid).

        prescaled=True: the pair is already at the matching resolution (full size / factor).
        """
        if self.factor == 1:
            return self._matcher.compute(left_gray, right_gray)
        height, width = left_gray.shape
        if prescaled:
            small = (left_gray, right_gray)
            height, width = height * self.factor, width * self.factor
        else:
            small = [cv2.resize(img, (width // self.factor, height // self.factor),
                                interpolation=cv2.INTER_AREA) for img in (left_gray, right_gray)]
        disparity = self._matcher.compute(*small)
        disparity = cv2.resize(disparity, (width, height), interpolation=cv2.INTER_NEAREST)
        return disparity * np.int16(self.factor)


class Rectifier:
    """
    Fast rectification from a StereoVision calibration folder.

    Loads the exported undistortion/rectification maps directly (StereoVision itself is only
    needed to *create* them), converts them once to fixed-point CV_16SC2 maps (faster remap,
    less memory) and uses bilinear interpolation (StereoVision's own rectify uses nearest
    neighbour, which adds up to 0.5 px of jitter to the matched edges). `rows` remaps only a
    band of output rows; `factor` rectifies straight to 1/factor resolution.
    """

    def __init__(self, calib_folder=CALIB_FOLDER):
        folder = Path(calib_folder)
        self._float_maps = []     # full-resolution float maps, kept to derive scaled maps
        for side in ("left", "right"):
            try:
                map_x = np.load(folder / f"undistortion_map_{side}.npy")
                map_y = np.load(folder / f"rectification_map_{side}.npy")
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"No stereo calibration in '{folder}' ({exc.filename} missing). "
                    f"Run: python -m stereo_vision.calibrate calibrate <photos> --square <cm>"
                ) from exc
            self._float_maps.append((map_x.astype(np.float32), map_y.astype(np.float32)))
        self._maps = {}           # factor -> [(fixed, frac) left, right], built on first use

    def maps(self, factor=1):
        """Fixed-point remap maps producing a 1/factor-resolution rectified image."""
        if factor not in self._maps:
            scaled = []
            for map_x, map_y in self._float_maps:
                if factor > 1:
                    # Output pixel i at 1/factor covers full-res pixels [f*i, f*i+f): average the
                    # map over that block (INTER_AREA), then express it in the downsampled
                    # source's coordinates (centre of source block j is at full-res f*j+(f-1)/2)
                    size = (map_x.shape[1] // factor, map_x.shape[0] // factor)
                    map_x, map_y = ((cv2.resize(m, size, interpolation=cv2.INTER_AREA)
                                     - (factor - 1) / 2) / factor for m in (map_x, map_y))
                scaled.append(cv2.convertMaps(map_x, map_y, cv2.CV_16SC2))
            self._maps[factor] = scaled
        return self._maps[factor]

    def rectify(self, left_gray, right_gray, rows=None, factor=1):
        """
        Rectify a grayscale pair.

        rows=(start, stop) in FULL-resolution rows (multiples of factor) returns only that band.
        factor=2 area-downsamples the source and rectifies at half resolution directly: ~3x
        cheaper than rectifying full size and shrinking, same distances within ~0.4 px.
        """
        start, stop = rows or (0, left_gray.shape[0])
        start, stop = start // factor, stop // factor
        if factor > 1:
            height, width = left_gray.shape
            left_gray, right_gray = (cv2.resize(img, (width // factor, height // factor),
                                                interpolation=cv2.INTER_AREA)
                                     for img in (left_gray, right_gray))
        return tuple(cv2.remap(img, fixed[start:stop], frac[start:stop], cv2.INTER_LINEAR)
                     for img, (fixed, frac) in zip((left_gray, right_gray), self.maps(factor)))


@lru_cache(maxsize=None)
def load_rectifier(calib_folder=CALIB_FOLDER):
    """Load (once per folder) the Rectifier; call load_rectifier.cache_clear() after recalibrating."""
    return Rectifier(calib_folder)


def split_stereo_image(pair_img):
    """Split a side-by-side stereo photo into (left, right) BGR frames, validating its size."""
    height, width = pair_img.shape[:2]
    if (height, width) != (IMG_HEIGHT, PHOTO_WIDTH):
        raise ValueError(
            f"Expected a {PHOTO_WIDTH}x{IMG_HEIGHT} side-by-side stereo image, got {width}x{height}"
        )
    return pair_img[:, :IMG_WIDTH], pair_img[:, IMG_WIDTH:PHOTO_WIDTH]


def colorize_disparity(disparity):
    """JET colour image of a raw disparity map (min-max stretched), for display only."""
    normalized = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)


def detection_rows(downward=False):
    """(first, last+1) image rows scanned by the obstacle detector."""
    return (Y_MIN_DOWNWARD if downward else Y_MIN_FORWARD), DETECT_Y_MAX


def match_rows(rows, factor=1):
    """Detection rows widened by CROP_MARGIN and aligned to the engine's downscale factor."""
    start = max(0, rows[0] - CROP_MARGIN) // factor * factor
    stop = min(IMG_HEIGHT, -(-(rows[1] + CROP_MARGIN) // factor) * factor)
    return start, stop


def compute_depth(image_path, calib_folder=CALIB_FOLDER, engine=None, rows=None):
    """Load a stereo photo, rectify it and compute its disparity map (one pass)."""
    pair_img = cv2.imread(str(image_path))
    if pair_img is None:
        raise ValueError(f"Failed to load image from {image_path}")
    return compute_depth_from_frame(pair_img, load_rectifier(calib_folder), engine, rows)


def compute_depth_from_frame(pair_img, rectifier, engine=None, rows=None):
    """
    Rectify one side-by-side BGR frame and compute its disparity map.

    Shared by the image-file path (compute_depth) and the live camera loop (run_live), so both
    use exactly the same processing. rows=(start, stop), e.g. detection_rows(), matches only
    that band (+ CROP_MARGIN); the other rows of the returned map are INVALID_DISPARITY. Leave
    it None when the full map is wanted (display, saving).
    """
    left_frame, right_frame = split_stereo_image(pair_img)
    left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
    engine = engine or default_engine()

    start_time = time.time()
    # Rectify straight to the engine's matching resolution (no full-size rectify + shrink)
    start, stop = (0, IMG_HEIGHT) if rows is None else match_rows(rows, engine.factor)
    band = engine.compute(*rectifier.rectify(left_gray, right_gray, (start, stop), engine.factor),
                          prescaled=True)
    if rows is None:
        disparity = band
    else:
        disparity = np.full((IMG_HEIGHT, IMG_WIDTH), INVALID_DISPARITY, np.int16)
        disparity[start:stop] = band
    log.info("Rectification + stereo matching (%s%s): %.4f seconds", engine,
             "" if rows is None else f", rows {rows[0]}-{rows[1]}", time.time() - start_time)

    return DepthResult(left_frame, right_frame, disparity, engine.max_disparity)


@lru_cache(maxsize=8)
def detection_roi(shape, y_min, y_max=DETECT_Y_MAX):
    """
    Boolean mask of the pixels scanned for obstacles.

    Rows [y_min, y_max), columns [DETECT_X_MIN, DETECT_X_MAX); in the upper rows
    (y < UPPER_ROWS_END) the centre columns CENTER_GAP_X are excluded, so only the
    left and right sides are checked there.
    """
    roi = np.zeros(shape[:2], dtype=bool)
    roi[y_min:y_max, DETECT_X_MIN:DETECT_X_MAX] = True
    roi[y_min:UPPER_ROWS_END, CENTER_GAP_X[0]:CENTER_GAP_X[1]] = False
    roi.flags.writeable = False  # cached and shared between frames: must never be modified
    return roi


def remove_small_blobs(mask, min_area=MIN_BLOB_AREA):
    """Drop 8-connected regions of `mask` smaller than `min_area` pixels (0 = keep everything)."""
    if min_area <= 0 or not mask.any():
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False  # label 0 is the background
    return keep[labels]


def create_block_map(disparity_map, distance_cm, downward=False, min_blob_area=MIN_BLOB_AREA,
                     model=DEFAULT_DISTANCE_MODEL):
    """
    Find every pixel in the detection region that is closer than `distance_cm`.

    Vectorised with NumPy: replaces the previous 4-thread per-pixel Python loop, which got
    no real parallelism under the GIL. With min_blob_area=0 it returns exactly the same points
    in the same (row-major) order as that loop; by default small noise blobs are removed first.

    Returns:
        (block_list_x, block_list_y, block_list_distance) as NumPy arrays
    """
    start_time = time.time()

    if disparity_map.shape[0] < DETECT_Y_MAX or disparity_map.shape[1] < DETECT_X_MAX:
        raise ValueError(
            f"Disparity map {disparity_map.shape[1]}x{disparity_map.shape[0]} is smaller than "
            f"the detection region {DETECT_X_MAX}x{DETECT_Y_MAX}"
        )

    distance_limit = cm_to_disparity(distance_cm, downward, model)
    y_min = detection_rows(downward)[0]
    log.info("Distance limit: %d", distance_limit)

    # Work on the ROI's bounding box only: pixels outside it are never hits, so blobs, points
    # and their row-major order are identical to the full-frame computation (~2x less work)
    box = (slice(y_min, DETECT_Y_MAX), slice(DETECT_X_MIN, DETECT_X_MAX))
    roi = detection_roi(disparity_map.shape, y_min)[box]
    hits = roi & (disparity_map[box] >= distance_limit)
    raw_count = int(hits.sum())
    hits = remove_small_blobs(hits, min_blob_area)
    block_list_y, block_list_x = np.nonzero(hits)
    block_list_distance = disparity_map[box][block_list_y, block_list_x]
    block_list_y += y_min
    block_list_x += DETECT_X_MIN

    log.info("Found %d blocks (%d before noise filter)", len(block_list_y), raw_count)
    log.info("Block map creation time: %.4f seconds", time.time() - start_time)

    return block_list_x, block_list_y, block_list_distance


def save_block_map(image_path, block_map, block_list_x, block_list_y):
    """Paint the detected obstacle pixels red on `block_map` and save it next to the image."""
    block_map = block_map.copy()  # don't mutate the caller's image
    block_map[np.asarray(block_list_y, dtype=int), np.asarray(block_list_x, dtype=int)] = (0, 0, 255)

    # Path handling via pathlib instead of slicing off 4 chars (broke on .jpeg/.tiff)
    image_path = Path(image_path)
    output_path = image_path.with_name(f"{image_path.stem}_BlockMap.jpg")
    cv2.imwrite(str(output_path), block_map)
    return str(output_path)


def analyze_block_list(block_list_x, block_list_y, block_list_distance,
                       model=DEFAULT_DISTANCE_MODEL):
    """
    Analyze detected blocks to determine navigation direction.

    Accepts lists or NumPy arrays. Larger disparity means a closer obstacle.

    Returns:
        (result, angle): angle > 0 is a left turn, < 0 a right turn.
    """
    if len(block_list_y) == 0:
        return RESULT_PASS, 0  # No obstacles detected

    # Calculate statistics for detected blocks
    x_min, x_max = int(np.min(block_list_x)), int(np.max(block_list_x))
    y_min, y_max = int(np.min(block_list_y)), int(np.max(block_list_y))
    distance_max = int(np.max(block_list_distance))  # nearest obstacle (largest disparity)

    log.info("X range: %d to %d", x_min, x_max)
    log.info("Y range: %d to %d", y_min, y_max)
    log.info("Nearest obstacle: ~%.0f cm", disparity_to_cm(distance_max, model))

    # NEAR_CM / MID_CM converted with the active model (float, so no rounding shifts them)
    near_disparity = model.disparity_at(NEAR_CM)
    mid_disparity = model.disparity_at(MID_CM)

    # Determine navigation direction based on obstacle position.
    # Order matters: the closest (NEAR) cases win before the MID/far ones.
    if x_min > MID_POINT + 150 and distance_max > near_disparity:
        return RESULT_LEFT_TURN, 10   # Near obstacle at the far right edge
    elif x_max < MID_POINT - 150 and distance_max > near_disparity:
        return RESULT_RIGHT_TURN, -10  # Near obstacle at the far left edge
    elif x_min > MID_POINT and distance_max > near_disparity:
        return RESULT_LEFT_TURN, 20   # Near obstacle right of centre
    elif x_max < MID_POINT and distance_max > near_disparity:
        return RESULT_RIGHT_TURN, -20  # Near obstacle left of centre
    elif MID_POINT < x_min < MID_POINT + 200 and distance_max > mid_disparity:
        return RESULT_LEFT_TURN, 10   # Mid-range obstacle right of centre
    elif MID_POINT - 200 < x_max < MID_POINT and distance_max > mid_disparity:
        return RESULT_RIGHT_TURN, -10  # Mid-range obstacle left of centre
    elif x_min > MID_POINT:
        return RESULT_LEFT_TURN, 5    # Distant obstacle on the right
    elif x_max < MID_POINT:
        return RESULT_RIGHT_TURN, -5  # Distant obstacle on the left
    else:
        return RESULT_BLOCKED, 0      # Obstacle spans the centre


def navigate(disparity, distance_cm, downward=False, max_disparity=None,
             min_blob_area=MIN_BLOB_AREA, model=DEFAULT_DISTANCE_MODEL):
    """
    Detect obstacles in a raw disparity map and decide how to steer.

    Returns:
        (result, angle, blocks) where blocks = (block_list_x, block_list_y, block_list_distance)
    """
    # Warn when the requested distance needs a disparity the matcher can never produce:
    # detection would then silently always report "no obstacles".
    distance_limit = cm_to_disparity(distance_cm, downward, model)
    if max_disparity is not None and distance_limit > max_disparity:
        warnings.warn(
            f"Detection limit {distance_limit} exceeds the matcher's max raw disparity "
            f"{max_disparity}; nothing closer than ~{disparity_to_cm(max_disparity, model):.0f} cm can be "
            f"detected. Increase num_disparities or the detection distance.",
            stacklevel=2,
        )

    blocks = create_block_map(disparity, distance_cm, downward, min_blob_area, model)

    start_time = time.time()
    result, angle = analyze_block_list(*blocks, model=model)
    log.info("Analysis time: %.4f seconds", time.time() - start_time)

    return result, angle, blocks


def setup_logging(verbose=True):
    """CLI helper: show this module's INFO progress lines as plain text (like the old prints)."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")


def describe_result(result, angle):
    """Human-readable navigation decision."""
    if result == RESULT_LEFT_TURN:
        return f"Left turn: {angle} degrees"
    if result == RESULT_RIGHT_TURN:
        return f"Right turn: {angle} degrees"
    if result == RESULT_PASS:
        return "No obstacles - continue"
    return "Blocked - stop"


def process_stereo_image(image_path, distance_cm, downward=False, calib_folder=CALIB_FOLDER,
                         min_blob_area=MIN_BLOB_AREA, engine=None):
    """
    Process a stereo image to detect obstacles and determine navigation.

    Args:
        image_path: Path to the 1280x480 side-by-side stereo image file
        distance_cm: Detection distance in centimeters
        downward: Whether to look downward (changes detection parameters)
        calib_folder: Folder with the StereoVision calibration results
        min_blob_area: Noise filter, minimum obstacle region size in pixels (0 = off)
        engine: DisparityEngine (default: default_engine(), SGBM at half resolution)

    Returns:
        tuple: (result, angle) where result indicates navigation action
    """
    log.info("Processing with detection distance: %s cm", distance_cm)

    # Only the detector's rows are needed here (nothing is displayed): match just that band
    depth = compute_depth(image_path, calib_folder, engine, rows=detection_rows(downward))
    result, angle, _ = navigate(depth.disparity, distance_cm, downward, depth.max_disparity,
                                min_blob_area, load_distance_model(calib_folder))

    log.info(describe_result(result, angle))
    return result, angle


class DecisionSmoother:
    """
    Steady the per-frame decisions of a live camera.

    Single frames flicker (noise, motion blur), so turns and "clear" only take effect once they
    win a majority of the last `window` frames. Safety first: RESULT_BLOCKED takes effect
    immediately, and because blocked frames stay in the history, the robot only leaves "stop"
    once most recent frames agree the way is open (hysteresis).
    """

    def __init__(self, window=5):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.history = deque(maxlen=window)
        self.current = (RESULT_PASS, 0)

    def update(self, result, angle):
        """Add one frame's (result, angle) and return the smoothed (result, angle)."""
        self.history.append((result, angle))
        if result == RESULT_BLOCKED:
            self.current = (RESULT_BLOCKED, 0)   # never delay a stop
            return self.current

        top, votes = Counter(r for r, _ in self.history).most_common(1)[0]
        if votes > len(self.history) // 2:       # strict majority, otherwise keep the last decision
            # Angle: median of the winning result's angles, so one extreme frame can't dominate
            angles = [a for r, a in self.history if r == top]
            self.current = (top, int(np.median(angles)))
        return self.current


def open_stereo_camera(camera=0):
    """Open a side-by-side stereo camera and request the 1280x480 frame size this module expects."""
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, PHOTO_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the driver queue short (ignored by some backends)
    return cap


FIRST_FRAME_TIMEOUT = 10.0   # s to wait for a camera's first frame (slow USB start-up)
FRAME_TIMEOUT = 2.0          # s to wait for each later frame before giving up


class LatestFrameReader:
    """
    Read a live camera in a background thread and hand out only the newest frame.

    VideoCapture queues frames; when processing is slower than the camera, cap.read() returns
    frames that are already old, so the robot reacts to the past. This thread keeps reading and
    read() returns the most recent frame (each frame at most once, older ones are dropped).
    Use it for live devices only: on a video file it would skip frames.
    """

    def __init__(self, cap):
        self.cap = cap
        self._cond = threading.Condition()
        self._frame, self._ok, self._fresh = None, True, False
        self.ended = False          # True once the camera stopped delivering (vs. a slow frame)
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="stereo-camera", daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            with self._cond:
                self._ok, self._frame, self._fresh = ok, frame, True
                self.ended = not ok
                self._cond.notify()
            if not ok:
                break

    def read(self, timeout=2.0):
        """Newest unread (ok, frame); (False, None) if the camera stopped or timed out
        (check `ended` to tell them apart)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._fresh, timeout):
                return False, None
            self._fresh = False
            return self._ok, self._frame

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def run_live(camera=0, distance_cm=30, downward=False, calib_folder=CALIB_FOLDER,
             min_blob_area=MIN_BLOB_AREA, window=5, show=True, max_frames=None, on_decision=None,
             engine=None, low_latency=True):
    """
    Run obstacle detection continuously on a stereo camera.

    Args:
        camera: OpenCV camera index (or video file / stream URL with side-by-side frames)
        window: DecisionSmoother window in frames (1 = no smoothing)
        show: draw the disparity overlay + decision in a window ('q' quits)
        max_frames: stop after this many frames (None = until 'q' or the stream ends)
        on_decision: optional callback(result, angle) per frame with the SMOOTHED decision,
                     e.g. to drive the motors
        engine: DisparityEngine (default: default_engine(), SGBM at half resolution)
        low_latency: read the camera in a background thread and always process the newest
                     frame (LatestFrameReader); turn off for video files so no frame is skipped

    Returns:
        The last smoothed (result, angle).
    """
    rectifier = load_rectifier(calib_folder)   # loaded once, reused every frame
    model = load_distance_model(calib_folder)
    engine = engine or default_engine()
    smoother = DecisionSmoother(window)
    cap = open_stereo_camera(camera)
    if low_latency:
        cap = LatestFrameReader(cap)
    # Without a preview only the detector's rows are needed: match just that band (faster)
    rows = None if show else detection_rows(downward)
    frames = 0
    try:
        while max_frames is None or frames < max_frames:
            if low_latency:
                # Cameras can take several seconds to deliver the first frame after opening
                ok, pair_img = cap.read(timeout=FIRST_FRAME_TIMEOUT if frames == 0 else FRAME_TIMEOUT)
            else:
                ok, pair_img = cap.read()
            if not ok:
                if low_latency and not cap.ended:
                    log.warning("No camera frame within %.0f s - stopping",
                                FIRST_FRAME_TIMEOUT if frames == 0 else FRAME_TIMEOUT)
                else:
                    log.info("Camera stream ended")
                break
            frames += 1

            depth = compute_depth_from_frame(pair_img, rectifier, engine, rows)
            raw = navigate(depth.disparity, distance_cm, downward, depth.max_disparity,
                           min_blob_area, model)[:2]
            result, angle = smoother.update(*raw)
            log.info("Frame %d: %s (raw: %s)", frames, describe_result(result, angle),
                     describe_result(*raw))
            if on_decision:
                on_decision(result, angle)

            if show:
                overlay = cv2.addWeighted(depth.left_frame, 0.5, depth.disparity_color, 0.5, 0.0)
                cv2.putText(overlay, describe_result(result, angle), (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow("Stereo navigation (q to quit)", overlay)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
    return smoother.current


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stereo vision depth mapping for navigation")
    parser.add_argument("image", nargs="?", help="Path to stereo image file (omit with --camera)")
    parser.add_argument("--camera", type=int, help="Run live on this stereo camera index instead")
    parser.add_argument("--smooth", type=int, default=5,
                        help="Live mode: decision smoothing window in frames (1 = off)")
    parser.add_argument("--no-show", action="store_true", help="Live mode: no preview window")
    parser.add_argument("--distance", type=int, default=30, help="Detection distance in cm")
    parser.add_argument("--downward", action="store_true", help="Look downward for obstacles")
    parser.add_argument("--calib", default=CALIB_FOLDER, help="Calibration results folder")
    parser.add_argument("--min-blob", type=int, default=MIN_BLOB_AREA,
                        help="Noise filter: min obstacle region size in pixels (0 = off)")
    parser.add_argument("--quiet", action="store_true", help="Only print the final decision")
    parser.add_argument("--matcher", choices=sorted(MATCHER_PARAMS), default=DEFAULT_MATCHER,
                        help="Stereo matcher: sgbm (best quality) or bm (original StereoBM)")
    parser.add_argument("--scale", type=float, choices=(1, 0.5), default=DEFAULT_SCALE,
                        help="Matching resolution: 0.5 = half (fast, default) or 1 = full")

    args = parser.parse_args()
    if (args.image is None) == (args.camera is None):
        parser.error("give either an image path or --camera N")
    setup_logging(not args.quiet)
    cli_engine = DisparityEngine(args.matcher, args.scale)

    if args.camera is not None:
        result, angle = run_live(args.camera, args.distance, args.downward, args.calib,
                                 args.min_blob, args.smooth, show=not args.no_show,
                                 engine=cli_engine)
    else:
        result, angle = process_stereo_image(args.image, args.distance, args.downward,
                                             args.calib, args.min_blob, cli_engine)
    if args.quiet:
        print(describe_result(result, angle))
