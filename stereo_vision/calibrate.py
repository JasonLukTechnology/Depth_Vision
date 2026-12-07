"""
Calibration tools for the stereo navigation pipeline (see README "Calibration guide").

Three steps, each a sub-command:

    capture       save chessboard photo pairs from the stereo camera
    calibrate     compute the stereo calibration (rectification maps) from those photos
                  and export it to the calibration folder (calib_result/ by default)
    fit-distance  fit the cm <-> raw-disparity curve from photos of an object at known
                  distances, saved as <calib folder>/distance_model.json

    python -m stereo_vision.calibrate capture     --camera 0 --out calib_photos
    python -m stereo_vision.calibrate calibrate   calib_photos --rows 9 --columns 6 --square 2.5
    python -m stereo_vision.calibrate fit-distance distance_photos

All photos are 1280x480 side-by-side stereo frames, exactly like the navigation input.
"""
import json
import logging
import re
from pathlib import Path

import cv2
import numpy as np

from .stereo_depth_map import (
    CALIB_FOLDER,
    DISTANCE_MODEL_FILE,
    IMG_HEIGHT,
    IMG_WIDTH,
    MID_POINT,
    DEFAULT_MATCHER,
    DEFAULT_SCALE,
    MATCHER_PARAMS,
    DisparityEngine,
    DistanceModel,
    compute_depth_from_frame,
    load_rectifier,
    open_stereo_camera,
    setup_logging,
    split_stereo_image,
)

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
MIN_CALIB_PAIRS = 10          # fewer usable pairs gives an unreliable calibration
# Default fit-distance measuring patch (x, y, w, h): centre of the robot's path, mid-height
DEFAULT_FIT_ROI = (MID_POINT - 40, 200, 80, 80)
MIN_VALID_FRACTION = 0.2      # a patch needs >= 20% valid disparity pixels to be measured


def list_images(folder):
    """Image files in `folder`, sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def find_chessboard(image, rows, columns):
    """True if the (rows x columns inner corners) chessboard is visible in a BGR frame.

    Uses the same call as StereoVision's StereoCalibrator, so a pair that passes here is a pair
    the calibrator can use.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, _ = cv2.findChessboardCorners(gray, (rows, columns))
    return found


# --------------------------------------------------------------------------- capture
def capture_pairs(camera, output_folder, rows, columns, count=20):
    """
    Live preview; press SPACE to save a pair (only when the board is found in BOTH halves),
    'q' to stop. Saves up to `count` pairs as output_folder/pair_NN.png. Returns saved paths.
    """
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    cap = open_stereo_camera(camera)
    saved = []
    try:
        while len(saved) < count:
            ok, pair_img = cap.read()
            if not ok:
                break
            left, right = split_stereo_image(pair_img)
            both = find_chessboard(left, rows, columns) and find_chessboard(right, rows, columns)

            preview = pair_img.copy()
            status = (f"board OK - SPACE to save ({len(saved)}/{count})" if both
                      else "board not found in both halves")
            cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if both else (0, 0, 255), 2)
            cv2.imshow("Calibration capture (SPACE save, q quit)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord(' ') and both:
                path = output_folder / f"pair_{len(saved):02d}.png"  # PNG: lossless corners
                cv2.imwrite(str(path), pair_img)
                saved.append(path)
                log.info("Saved %s", path)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return saved


# --------------------------------------------------------------------------- calibrate
def epipolar_error(calibrator, calibration):
    """
    Mean distance (pixels) between each undistorted corner and the epipolar line of its match.

    Replaces StereoCalibrator.check_calibration, whose average divides by
    image_count * len(object_points) (= 2 * N^2) instead of the number of points, so its value
    shrinks as you add photos and can't be compared against a threshold. ~<1 px is good.
    """
    sides = ("left", "right")
    undistorted, lines = {}, {}
    for which, side in enumerate(sides, start=1):
        points = np.concatenate(calibrator.image_points[side]).reshape(-1, 1, 2)
        undistorted[side] = cv2.undistortPoints(points, calibration.cam_mats[side],
                                                calibration.dist_coefs[side],
                                                P=calibration.cam_mats[side]).reshape(-1, 2)
        lines[side] = cv2.computeCorrespondEpilines(undistorted[side].reshape(-1, 1, 2), which,
                                                    calibration.f_mat).reshape(-1, 3)
    errors = [np.abs(np.sum(undistorted[this][:, :2] * lines[other][:, :2], axis=1) + lines[other][:, 2])
              for this, other in (("left", "right"), ("right", "left"))]
    return float(np.mean(np.concatenate(errors)))


def calibrate_from_folder(image_folder, rows, columns, square_cm, output_folder=CALIB_FOLDER):
    """
    Compute and export the stereo calibration from chessboard photo pairs.

    Args:
        rows, columns: inner-corner counts of the chessboard (a 10x7-square board has 9x6)
        square_cm: printed square size in cm (sets the unit of the reported baseline)

    Returns:
        dict with error (px), baseline_cm, used and skipped [(path, reason)] files
    """
    from stereovision.calibration import StereoCalibrator  # lazy: only needed here

    calibrator = StereoCalibrator(rows, columns, square_cm, (IMG_WIDTH, IMG_HEIGHT))
    used, skipped = [], []
    for path in list_images(image_folder):
        pair_img = cv2.imread(str(path))
        if pair_img is None:
            skipped.append((path, "unreadable"))
            continue
        try:
            left, right = split_stereo_image(pair_img)
        except ValueError as exc:
            skipped.append((path, str(exc)))
            continue
        # Pre-check both halves: StereoCalibrator.add_corners appends the object points BEFORE
        # searching, so a failed half would leave its point lists out of step.
        if not (find_chessboard(left, rows, columns) and find_chessboard(right, rows, columns)):
            skipped.append((path, "chessboard not found in both halves"))
            continue
        calibrator.add_corners((left, right))
        used.append(path)

    for path, reason in skipped:
        log.warning("Skipped %s: %s", path.name, reason)
    if len(used) < MIN_CALIB_PAIRS:
        raise ValueError(f"Only {len(used)} usable pairs; need at least {MIN_CALIB_PAIRS}")

    calibration = calibrator.calibrate_cameras()
    error = epipolar_error(calibrator, calibration)
    baseline_cm = float(np.linalg.norm(calibration.trans_vec))

    Path(output_folder).mkdir(parents=True, exist_ok=True)
    calibration.export(str(output_folder))
    load_rectifier.cache_clear()  # a running process must not keep the old calibration

    log.info("Calibrated from %d pairs (%d skipped): epipolar error %.3f px, baseline %.2f cm",
             len(used), len(skipped), error, baseline_cm)
    log.info("Exported to %s", output_folder)
    return {"error": error, "baseline_cm": baseline_cm, "used": used, "skipped": skipped}


# --------------------------------------------------------------------------- fit-distance
def distance_from_filename(path):
    """Leading number of the file name = distance in cm ('45cm.png', '45_box.jpg' -> 45.0)."""
    match = re.match(r"(\d+(?:\.\d+)?)", Path(path).stem)
    return float(match.group(1)) if match else None


def measure_disparity(pair_img, rectifier, engine, roi=DEFAULT_FIT_ROI):
    """Median raw disparity of the valid pixels inside roi=(x, y, w, h), or None if too sparse."""
    x, y, w, h = roi
    # Match only the ROI's rows: same engine and crop logic as navigation, less work
    depth = compute_depth_from_frame(pair_img, rectifier, engine, rows=(y, y + h))
    patch = depth.disparity[y:y + h, x:x + w]
    valid = patch[patch > 0]
    if valid.size < MIN_VALID_FRACTION * patch.size:
        return None
    return float(np.median(valid))


def fit_distance_model(samples):
    """
    Least-squares fit of raw_disparity = scale / cm + offset from [(distance_cm, raw_disparity), ...].

    The model is linear in 1/cm, so an ordinary straight-line fit against 1/cm is exact
    least squares (in disparity units).

    Returns:
        (DistanceModel, residuals_cm) where residuals are true - predicted distance per sample
    """
    cms = np.array([cm for cm, _ in samples], float)
    disparities = np.array([d for _, d in samples], float)
    if len(np.unique(cms)) < 2:
        raise ValueError("Need samples at 2+ different distances to fit the model")
    scale, offset = np.polyfit(1.0 / cms, disparities, 1)
    if scale <= 0:
        raise ValueError("Disparity did not decrease with distance; check the samples/ROI")
    model = DistanceModel(float(scale), float(offset))
    predicted = np.array([model.distance_at(d) for d in disparities])
    return model, cms - predicted


def fit_from_folder(sample_folder, calib_folder=CALIB_FOLDER, roi=DEFAULT_FIT_ROI, engine=None):
    """
    Measure every '<cm>...' photo in sample_folder, fit the model and save it to calib_folder.

    Use the same engine (matcher + scale) you navigate with, so the fit matches what runs.
    """
    rectifier = load_rectifier(str(calib_folder))
    engine = engine or DisparityEngine()
    samples = []
    for path in list_images(sample_folder):
        cm = distance_from_filename(path)
        pair_img = cv2.imread(str(path))
        if cm is None or pair_img is None:
            log.warning("Skipped %s: name must start with the distance in cm", path.name)
            continue
        disparity = measure_disparity(pair_img, rectifier, engine, roi)
        if disparity is None:
            log.warning("Skipped %s: too few valid disparity pixels in the ROI", path.name)
            continue
        samples.append((cm, disparity))

    model, residuals = fit_distance_model(samples)
    for (cm, disparity), res in zip(samples, residuals):
        log.info("  %6.1f cm  disparity %7.1f  residual %+.1f cm", cm, disparity, res)
    log.info("Fitted %s from %d samples (%.0f-%.0f cm); max |residual| %.1f cm",
             model, len(samples), min(c for c, _ in samples), max(c for c, _ in samples),
             float(np.max(np.abs(residuals))))

    path = Path(calib_folder) / DISTANCE_MODEL_FILE
    path.write_text(json.dumps(model._asdict(), indent=2))
    log.info("Saved %s", path)
    return model, residuals


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Stereo camera calibration tools")
    sub = parser.add_subparsers(dest="command", required=True)

    def board_args(p):
        p.add_argument("--rows", type=int, default=9, help="Inner corners along one side")
        p.add_argument("--columns", type=int, default=6, help="Inner corners along the other side")

    cap = sub.add_parser("capture", help="Save chessboard photo pairs from the camera")
    cap.add_argument("--camera", type=int, default=0)
    cap.add_argument("--out", default="calib_photos", help="Folder for the saved pairs")
    cap.add_argument("--count", type=int, default=20, help="Pairs to capture")
    board_args(cap)

    cal = sub.add_parser("calibrate", help="Compute the calibration from photo pairs")
    cal.add_argument("photos", help="Folder of chessboard photo pairs")
    cal.add_argument("--square", type=float, required=True, help="Square size in cm")
    cal.add_argument("--calib", default=CALIB_FOLDER, help="Output calibration folder")
    board_args(cal)

    fit = sub.add_parser("fit-distance", help="Fit the cm <-> disparity curve")
    fit.add_argument("photos", help="Folder of photos named by distance, e.g. 40cm.png")
    fit.add_argument("--calib", default=CALIB_FOLDER, help="Calibration folder (model saved here)")
    fit.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                     default=DEFAULT_FIT_ROI, help="Patch (left-frame pixels) covering the object")
    fit.add_argument("--matcher", choices=sorted(MATCHER_PARAMS), default=DEFAULT_MATCHER,
                     help="Same matcher you navigate with")
    fit.add_argument("--scale", type=float, choices=(1, 0.5), default=DEFAULT_SCALE,
                     help="Same matching resolution you navigate with")

    args = parser.parse_args(argv)
    setup_logging()
    if args.command == "capture":
        capture_pairs(args.camera, args.out, args.rows, args.columns, args.count)
    elif args.command == "calibrate":
        calibrate_from_folder(args.photos, args.rows, args.columns, args.square, args.calib)
    else:
        fit_from_folder(args.photos, args.calib, tuple(args.roi), DisparityEngine(args.matcher, args.scale))


if __name__ == "__main__":
    main()
