#!/usr/bin/env python3
"""
Unit tests for stereo depth mapping module.
"""
import unittest
import numpy as np
from unittest.mock import MagicMock, patch
import sys
from pathlib import Path

# Add the parent directory to the path so we can import the package
sys.path.insert(0, str(Path(__file__).parent.parent))

import tempfile
import warnings

import cv2

from stereo_vision.stereo_depth_map import (
    init_stereo_bm,
    analyze_block_list,
    cm_to_disparity,
    create_block_map,
    disparity_to_cm,
    max_raw_disparity,
    navigate,
    remove_small_blobs,
    save_block_map,
    split_stereo_image,
    IMG_HEIGHT,
    PHOTO_WIDTH,
    RESULT_PASS,
    RESULT_LEFT_TURN,
    RESULT_RIGHT_TURN,
    RESULT_BLOCKED,
    DecisionSmoother,
    DistanceModel,
    DEFAULT_DISTANCE_MODEL,
    DISTANCE_MODEL_FILE,
    load_distance_model,
    run_live,
    DisparityEngine,
    LatestFrameReader,
    Rectifier,
    compute_depth_from_frame,
    detection_rows,
)
from stereo_vision.stereo_depth_map import MID_CM, NEAR_CM
from stereo_vision import stereo_depth_map as sdm
from stereo_vision.calibrate import distance_from_filename, fit_distance_model


class TestStereoDepthmapFunctions(unittest.TestCase):
    """Test case for stereo depth map module functions."""
    
    def test_init_stereo_bm(self):
        """Test initialization of StereoBM object."""
        # Test with default parameters
        sbm = init_stereo_bm()
        self.assertEqual(sbm.getBlockSize(), 23)
        self.assertEqual(sbm.getPreFilterSize(), 255)
        self.assertEqual(sbm.getPreFilterCap(), 55)
        
        # Test with custom parameters
        custom_params = {
            'sad_window_size': 15,
            'pre_filter_size': 101,
            'pre_filter_cap': 31,
            'min_disparity': 0,
            'num_disparities': 32,
            'texture_threshold': 10,
            'uniqueness_ratio': 10,
            'speckle_range': 20,
            'speckle_window_size': 100
        }
        sbm = init_stereo_bm(custom_params)
        self.assertEqual(sbm.getBlockSize(), 15)
        self.assertEqual(sbm.getPreFilterSize(), 101)
        self.assertEqual(sbm.getPreFilterCap(), 31)
    
    def test_analyze_block_list_empty(self):
        """Test block list analysis with empty input."""
        result, angle = analyze_block_list([], [], [])
        self.assertEqual(result, RESULT_PASS)
        self.assertEqual(angle, 0)
    
    def test_analyze_block_list_right_obstacle(self):
        """Test block list analysis with obstacle on the right."""
        # Create a simulated obstacle on the right side
        # MID_POINT is 315
        block_list_x = [400, 410, 420]  # All points to the right of mid point
        block_list_y = [200, 210, 220]
        block_list_distance = [1300, 1350, 1400]  # Greater than 1220 threshold
        
        result, angle = analyze_block_list(block_list_x, block_list_y, block_list_distance)
        self.assertEqual(result, RESULT_LEFT_TURN)
        self.assertGreater(angle, 0)  # Positive angle for left turn
    
    def test_analyze_block_list_left_obstacle(self):
        """Test block list analysis with obstacle on the left."""
        # Create a simulated obstacle on the left side
        # MID_POINT is 315
        block_list_x = [200, 210, 220]  # All points to the left of mid point
        block_list_y = [200, 210, 220]
        block_list_distance = [1300, 1350, 1400]  # Greater than 1220 threshold
        
        result, angle = analyze_block_list(block_list_x, block_list_y, block_list_distance)
        self.assertEqual(result, RESULT_RIGHT_TURN)
        self.assertLess(angle, 0)  # Negative angle for right turn
    
    def test_analyze_block_list_center_obstacle(self):
        """Test block list analysis with obstacle in center."""
        # Create a simulated obstacle in the center
        block_list_x = [300, 315, 330]  # Points around mid point (315)
        block_list_y = [200, 210, 220]
        block_list_distance = [1300, 1350, 1400]
        
        result, angle = analyze_block_list(block_list_x, block_list_y, block_list_distance)
        self.assertEqual(result, RESULT_BLOCKED)
        self.assertEqual(angle, 0)

    def test_init_stereo_bm_partial_and_invalid_params(self):
        """Partial params fall back to defaults; invalid ones fail early with ValueError."""
        sbm = init_stereo_bm({'num_disparities': 128})
        self.assertEqual(sbm.getNumDisparities(), 128)
        self.assertEqual(sbm.getBlockSize(), 23)  # default kept
        self.assertEqual(max_raw_disparity(sbm), 127 * 16)
        with self.assertRaises(ValueError):
            init_stereo_bm({'num_disparities': 50})
        with self.assertRaises(ValueError):
            init_stereo_bm({'sad_window_size': 8})

    def test_default_matcher_reaches_detection_thresholds(self):
        """Default preset can output the disparities the 30 cm default and NEAR branches need."""
        max_disp = max_raw_disparity(init_stereo_bm())
        self.assertLess(disparity_to_cm(max_disp), 20)        # obstacles down to ~18 cm visible
        self.assertGreater(max_disp, cm_to_disparity(30))
        self.assertGreater(max_disp, DEFAULT_DISTANCE_MODEL.disparity_at(NEAR_CM))

    def test_distance_conversion_round_trip(self):
        """cm -> disparity -> cm uses the same constants both ways."""
        for cm in (20, 30, 60, 100):
            self.assertAlmostEqual(disparity_to_cm(cm_to_disparity(cm)), cm, delta=1)
        # Downward detection is the forward formula shifted by 10 cm (so it must exceed 10 cm)
        self.assertEqual(cm_to_disparity(40, downward=True), cm_to_disparity(30))
        with self.assertRaises(ValueError):
            cm_to_disparity(10, downward=True)
        self.assertEqual(disparity_to_cm(0), float("inf"))   # at/below the offset = infinitely far

    def test_split_stereo_image_validates_size(self):
        """Wrong-sized photos raise a clear error instead of an IndexError later."""
        left, right = split_stereo_image(np.zeros((IMG_HEIGHT, PHOTO_WIDTH, 3), np.uint8))
        self.assertEqual(left.shape, right.shape)
        with self.assertRaises(ValueError):
            split_stereo_image(np.zeros((720, 1280, 3), np.uint8))

    def test_create_block_map_region(self):
        """Only pixels inside the detection ROI count; upper-centre columns are skipped."""
        disparity = np.zeros((IMG_HEIGHT, 640), np.int16)
        near = cm_to_disparity(30) + 1
        disparity[200, 300] = near   # upper rows, centre gap -> ignored
        disparity[200, 100] = near   # upper rows, left side -> detected
        disparity[350, 300] = near   # lower rows, centre -> detected
        disparity[100, 100] = near   # above y_min (150) when looking forward -> ignored
        disparity[400, 50] = near    # left of DETECT_X_MIN -> ignored
        # Single-pixel hits: noise filter off so only the ROI geometry is under test
        xs, ys, ds = create_block_map(disparity, 30, min_blob_area=0)
        self.assertEqual(list(zip(xs.tolist(), ys.tolist())), [(100, 200), (300, 350)])
        self.assertTrue((ds == near).all())
        # Downward starts scanning at row 100
        xs, ys, _ = create_block_map(disparity, 40, downward=True, min_blob_area=0)
        self.assertIn((100, 100), list(zip(xs.tolist(), ys.tolist())))

    def test_noise_filter_drops_specks_keeps_obstacles(self):
        """A stray pixel no longer flips the decision; a real obstacle region survives."""
        near = cm_to_disparity(30) + 50
        disparity = np.zeros((IMG_HEIGHT, 640), np.int16)
        disparity[300:360, 400:460] = near   # 60x60 obstacle right of centre
        disparity[320, 150] = near           # single noisy pixel left of centre
        # Without the filter the speck makes the hits span the centre -> BLOCKED
        result, _, _ = navigate(disparity, 30, min_blob_area=0)
        self.assertEqual(result, RESULT_BLOCKED)
        # With it, only the real obstacle remains -> turn left away from it
        result, angle, (xs, _, _) = navigate(disparity, 30)
        self.assertEqual(result, RESULT_LEFT_TURN)
        self.assertGreaterEqual(int(xs.min()), 400)

    def test_remove_small_blobs(self):
        """Blobs below min_area vanish, larger ones are kept intact, 0 disables the filter."""
        mask = np.zeros((20, 20), bool)
        mask[2:4, 2:4] = True        # 4 px
        mask[10:18, 10:18] = True    # 64 px
        out = remove_small_blobs(mask, 10)
        self.assertFalse(out[2:4, 2:4].any())
        self.assertTrue(out[10:18, 10:18].all())
        self.assertTrue((remove_small_blobs(mask, 0) == mask).all())

    def test_navigate_warns_when_limit_unreachable(self):
        """A detection distance needing more disparity than the matcher can output warns."""
        disparity = np.zeros((IMG_HEIGHT, 640), np.int16)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result, angle, _ = navigate(disparity, 30, max_disparity=63 * 16)
        self.assertEqual((result, angle), (RESULT_PASS, 0))
        self.assertTrue(any("exceeds" in str(w.message) for w in caught))

    def test_save_block_map(self):
        """Block map is written next to the image with obstacle pixels painted red."""
        image = np.zeros((IMG_HEIGHT, 640, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_block_map(Path(tmp) / "frame.jpeg", image, [10, 20], [30, 40])
            self.assertTrue(path.endswith("frame_BlockMap.jpg"))
            self.assertIsNotNone(cv2.imread(path))
        self.assertFalse(image.any())  # caller's image untouched


class TestDistanceModel(unittest.TestCase):
    """Fitted distance model: defaults unchanged, loading, fitting."""

    def test_default_thresholds_match_original_raw_values(self):
        """Default 1/distance curve reproduces the original '> 1220' and '> 950' comparisons."""
        self.assertEqual(DEFAULT_DISTANCE_MODEL.disparity_at(NEAR_CM), 1220.0)
        self.assertEqual(DEFAULT_DISTANCE_MODEL.disparity_at(MID_CM), 950.0)
        x, y = [400], [200]  # right of centre, inside MID_POINT+200
        self.assertEqual(analyze_block_list(x, y, [1221]), (RESULT_LEFT_TURN, 20))
        self.assertEqual(analyze_block_list(x, y, [1220]), (RESULT_LEFT_TURN, 10))
        self.assertEqual(analyze_block_list(x, y, [951]), (RESULT_LEFT_TURN, 10))
        self.assertEqual(analyze_block_list(x, y, [950]), (RESULT_LEFT_TURN, 5))

    def test_load_distance_model(self):
        """Missing file -> default; JSON file -> fitted model used by the thresholds."""
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_distance_model(tmp), DEFAULT_DISTANCE_MODEL)
            (Path(tmp) / DISTANCE_MODEL_FILE).write_text(
                '{"disparity_scale": 30000, "disparity_offset": 300}')
            model = load_distance_model(tmp)
        self.assertEqual(model, DistanceModel(30000, 300))
        # With this model NEAR (28.85 cm) is raw ~1340: 1300 is no longer "near"
        self.assertEqual(analyze_block_list([400], [200], [1300], model=model), (RESULT_LEFT_TURN, 10))
        self.assertEqual(cm_to_disparity(30, model=model), 1300)

    def test_fit_distance_model(self):
        """Exact 1/distance samples are recovered with ~zero residuals; bad input is rejected."""
        truth = DistanceModel(48000, 20)   # f=500 px, 6 cm baseline: 500*6*16 = 48000
        samples = [(cm, truth.disparity_at(cm)) for cm in (30, 50, 70, 90)]
        model, residuals = fit_distance_model(samples)
        self.assertAlmostEqual(model.disparity_scale, 48000, places=3)
        self.assertAlmostEqual(model.disparity_offset, 20, places=3)
        self.assertLess(float(np.max(np.abs(residuals))), 1e-4)
        # DistanceModel.through hits both points exactly
        through = DistanceModel.through((30, 1000.0), (60, 600.0))
        self.assertAlmostEqual(through.disparity_at(30), 1000.0)
        self.assertAlmostEqual(through.distance_at(600.0), 60.0)
        with self.assertRaises(ValueError):
            fit_distance_model([(30, 1000), (30, 1010)])        # one distance only
        with self.assertRaises(ValueError):
            fit_distance_model([(30, 500), (60, 900)])          # disparity rising with distance

    def test_distance_from_filename(self):
        self.assertEqual(distance_from_filename("40cm.png"), 40.0)
        self.assertEqual(distance_from_filename("dir/62.5_box.jpg"), 62.5)
        self.assertIsNone(distance_from_filename("box.jpg"))


class TestLiveMode(unittest.TestCase):
    """Decision smoothing and the live camera loop (with a fake camera)."""

    def test_smoother_blocks_immediately_and_needs_majority_to_clear(self):
        s = DecisionSmoother(window=5)
        self.assertEqual(s.update(RESULT_LEFT_TURN, 10), (RESULT_LEFT_TURN, 10))
        self.assertEqual(s.update(RESULT_BLOCKED, 0), (RESULT_BLOCKED, 0))     # stop at once
        self.assertEqual(s.update(RESULT_PASS, 0), (RESULT_BLOCKED, 0))        # 1 pass vs 1 block
        self.assertEqual(s.update(RESULT_PASS, 0), (RESULT_BLOCKED, 0))        # 2/4: no majority
        self.assertEqual(s.update(RESULT_PASS, 0), (RESULT_PASS, 0))           # 3/5: clear

    def test_smoother_ignores_single_frame_flicker(self):
        s = DecisionSmoother(window=3)
        for _ in range(3):
            s.update(RESULT_RIGHT_TURN, -10)
        self.assertEqual(s.update(RESULT_LEFT_TURN, 20), (RESULT_RIGHT_TURN, -10))
        self.assertEqual(DecisionSmoother(1).update(RESULT_LEFT_TURN, 5), (RESULT_LEFT_TURN, 5))

    def test_run_live_with_fake_camera(self):
        """3 frames of a close object on the right -> smoothed left turn, callback per frame."""
        rng = np.random.default_rng(1)
        left = cv2.GaussianBlur(rng.integers(0, 255, (IMG_HEIGHT, 640), np.uint8), (3, 3), 0)
        right = np.roll(left, -20, axis=1)
        right[150:470, 420:600] = np.roll(left, -80, axis=1)[150:470, 420:600]
        frame = cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_GRAY2BGR)

        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.side_effect = [(True, frame)] * 3 + [(False, None)]
        identity = IdentityRectifier()
        decisions = []
        with patch.object(sdm.cv2, "VideoCapture", return_value=camera), \
                patch.object(sdm, "load_rectifier", return_value=identity), \
                patch.object(sdm, "load_distance_model", return_value=DEFAULT_DISTANCE_MODEL):
            # low_latency=False: read every fake frame in order (the threaded reader may skip)
            result = run_live(0, 30, show=False, window=3, low_latency=False,
                              on_decision=lambda *d: decisions.append(d))
        self.assertEqual(result, (RESULT_LEFT_TURN, 10))
        self.assertEqual(len(decisions), 3)
        camera.release.assert_called_once()

    def test_run_live_waits_for_slow_first_frame(self):
        """Low-latency live mode tolerates a camera whose first frame is slower than FRAME_TIMEOUT."""
        import time as _time
        left, right = synthetic_pair()
        frame = cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_GRAY2BGR)
        reads = iter([(True, frame), (False, None)])

        def slow_read():
            _time.sleep(0.3 if not decisions else 0)   # slow start-up, then normal
            return next(reads, (False, None))

        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.side_effect = slow_read
        decisions = []
        with patch.object(sdm.cv2, "VideoCapture", return_value=camera), \
                patch.object(sdm, "load_rectifier", return_value=IdentityRectifier()), \
                patch.object(sdm, "load_distance_model", return_value=DEFAULT_DISTANCE_MODEL), \
                patch.object(sdm, "FRAME_TIMEOUT", 0.1), patch.object(sdm, "FIRST_FRAME_TIMEOUT", 3.0):
            run_live(0, 30, show=False, window=1, on_decision=lambda *d: decisions.append(d))
        self.assertEqual(decisions, [(RESULT_LEFT_TURN, 10)])

    def test_latest_frame_reader_returns_newest_frame(self):
        """The background reader drops queued frames and hands out the newest one once."""
        import threading
        delivered, stop = threading.Event(), threading.Event()
        frames = iter(range(5))

        def fake_read():
            """5 frames immediately, then block like a camera waiting for its next exposure."""
            for i in frames:
                return True, np.full((2, 2), i, np.uint8)
            delivered.set()
            stop.wait(5)
            return False, None

        camera = MagicMock()
        camera.read.side_effect = fake_read
        reader = LatestFrameReader(camera)
        self.assertTrue(delivered.wait(2))
        ok, frame = reader.read(timeout=1)
        self.assertTrue(ok)
        self.assertEqual(int(frame[0, 0]), 4)       # frames 0-3 were dropped, newest returned
        self.assertEqual(reader.read(timeout=0.05), (False, None))  # nothing fresh: no repeats
        stop.set()
        reader.release()
        camera.release.assert_called_once()


def synthetic_pair(near_px=80, far_px=20, seed=1):
    """Grayscale rectified pair: background shifted far_px, an object right of centre near_px."""
    rng = np.random.default_rng(seed)
    left = cv2.GaussianBlur(rng.integers(0, 255, (IMG_HEIGHT, 640), np.uint8), (3, 3), 0)
    right = np.roll(left, -far_px, axis=1)
    right[150:470, 420:600] = np.roll(left, -near_px, axis=1)[150:470, 420:600]
    return left, right


class IdentityRectifier:
    """Stand-in for an already-rectified camera (supports rows and factor like Rectifier)."""
    def rectify(self, left, right, rows=None, factor=1):
        start, stop = rows or (0, left.shape[0])
        if factor > 1:
            size = (left.shape[1] // factor, left.shape[0] // factor)
            left, right = (cv2.resize(i, size, interpolation=cv2.INTER_AREA) for i in (left, right))
        return left[start // factor:stop // factor], right[start // factor:stop // factor]


class TestEngineAndSpeedups(unittest.TestCase):
    """DisparityEngine scaling, row cropping, fast rectifier, lazy colour map."""

    def test_engine_returns_full_resolution_raw_disparity(self):
        """Every engine reports full-res disparity in the same units (40 px shift -> raw 640)."""
        left, right = synthetic_pair(near_px=40, far_px=40)
        for matcher, scale in (('sgbm', 0.5), ('sgbm', 1), ('bm', 1), ('bm', 0.5)):
            params = {'sad_window_size': 11} if (matcher, scale) == ('bm', 0.5) else None
            engine = DisparityEngine(matcher, scale, params)
            d = engine.compute(left, right)
            self.assertEqual(d.shape, (IMG_HEIGHT, 640))
            self.assertAlmostEqual(float(np.median(d[d > 0])), 640, delta=32, msg=engine)
        self.assertEqual(DisparityEngine('sgbm', 0.5).max_disparity, 47 * 16 * 2)
        self.assertEqual(DisparityEngine('bm', 1).max_disparity, 95 * 16)
        with self.assertRaises(ValueError):
            DisparityEngine('sgbm', 0.25)
        with self.assertRaises(ValueError):
            DisparityEngine('sgbm', 0.5, {'num_disparities': 80})  # 40 at half: not x16

    def test_row_cropping_matches_full_frame_detection(self):
        """
        Matching only the detector rows gives the same decision.

        StereoBM is purely local, so with CROP_MARGIN its obstacle pixels are bit-identical.
        SGBM's top-down pass carries information from rows above the crop, so ~1% of edge
        pixels differ (measured against ground truth: no accuracy loss), never the decision.
        """
        left, right = synthetic_pair()
        pair = cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_GRAY2BGR)
        for engine in (DisparityEngine(), DisparityEngine('bm', 1)):
            for downward, distance in ((False, 30), (True, 40)):
                full = compute_depth_from_frame(pair, IdentityRectifier(), engine)
                crop = compute_depth_from_frame(pair, IdentityRectifier(), engine,
                                                rows=detection_rows(downward))
                a = navigate(full.disparity, distance, downward)
                b = navigate(crop.disparity, distance, downward)
                self.assertEqual(a[:2], b[:2], msg=engine)
                hits_full = set(zip(a[2][0].tolist(), a[2][1].tolist()))
                hits_crop = set(zip(b[2][0].tolist(), b[2][1].tolist()))
                if engine.matcher == 'bm':
                    self.assertEqual(hits_crop, hits_full)
                else:
                    self.assertLess(len(hits_crop ^ hits_full), 0.02 * len(hits_full))

    def test_rectifier_loads_maps_and_crops_rows(self):
        """Identity maps reproduce the input; rows returns just that band; missing files explain."""
        image = np.random.default_rng(0).integers(0, 255, (IMG_HEIGHT, 640), np.uint8)
        xs, ys = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(IMG_HEIGHT, dtype=np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            for side in ("left", "right"):
                np.save(Path(tmp) / f"undistortion_map_{side}.npy", xs)
                np.save(Path(tmp) / f"rectification_map_{side}.npy", ys)
            rect = Rectifier(tmp)
            left, right = rect.rectify(image, image)
            np.testing.assert_array_equal(left, image)
            band, _ = rect.rectify(image, image, rows=(100, 200))
            np.testing.assert_array_equal(band, image[100:200])
            # factor=2: identity maps give exactly the area-downsampled image (and its row band)
            half = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
            small, _ = rect.rectify(image, image, factor=2)
            self.assertLessEqual(int(np.abs(small.astype(int) - half).max()), 1)
            small_band, _ = rect.rectify(image, image, rows=(100, 200), factor=2)
            np.testing.assert_array_equal(small_band, small[50:100])
            with self.assertRaises(FileNotFoundError) as ctx:
                Rectifier(Path(tmp) / "missing")
            self.assertIn("calibrate", str(ctx.exception))

    def test_cropped_detection_equals_full_frame(self):
        """Detection on the ROI bounding box returns the same points, order and values."""
        rng = np.random.default_rng(5)
        disparity = rng.integers(-16, 1400, (IMG_HEIGHT, 640)).astype(np.int16)
        disparity[200:300, 300:400] = 1300   # one solid blob
        for downward, distance, blob in ((False, 30, 0), (True, 40, 0), (False, 30, 50)):
            limit = cm_to_disparity(distance, downward)
            y_min = detection_rows(downward)[0]
            full = remove_small_blobs(sdm.detection_roi(disparity.shape, y_min) & (disparity >= limit), blob)
            ys, xs = np.nonzero(full)
            got = create_block_map(disparity, distance, downward, min_blob_area=blob)
            np.testing.assert_array_equal(got[0], xs)
            np.testing.assert_array_equal(got[1], ys)
            np.testing.assert_array_equal(got[2], disparity[ys, xs])

    def test_engine_prescaled_input(self):
        """prescaled=True skips the internal downsample but gives full-size, doubled output."""
        left, right = synthetic_pair(near_px=40, far_px=40)
        engine = DisparityEngine()
        small = [cv2.resize(i, (320, 240), interpolation=cv2.INTER_AREA) for i in (left, right)]
        np.testing.assert_array_equal(engine.compute(*small, prescaled=True), engine.compute(left, right))

    def test_colour_map_is_lazy(self):
        """disparity_color is only computed when accessed."""
        left, right = synthetic_pair()
        pair = cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_GRAY2BGR)
        depth = compute_depth_from_frame(pair, IdentityRectifier())
        self.assertNotIn("disparity_color", vars(depth))
        self.assertEqual(depth.disparity_color.shape, (IMG_HEIGHT, 640, 3))
        self.assertIn("disparity_color", vars(depth))


if __name__ == '__main__':
    unittest.main()
