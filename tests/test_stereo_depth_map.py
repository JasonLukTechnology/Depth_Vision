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
    DISPARITY_AT_0CM,
    IMG_HEIGHT,
    NEAR_DISPARITY,
    PHOTO_WIDTH,
    RESULT_PASS,
    RESULT_LEFT_TURN,
    RESULT_RIGHT_TURN,
    RESULT_BLOCKED
)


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
        self.assertGreaterEqual(max_disp, DISPARITY_AT_0CM)   # any distance >= 0 cm is reachable
        self.assertGreater(max_disp, cm_to_disparity(30))
        self.assertGreater(max_disp, NEAR_DISPARITY)

    def test_distance_conversion_round_trip(self):
        """cm -> disparity -> cm uses the same constants both ways."""
        for cm in (20, 30, 60, 100):
            self.assertAlmostEqual(disparity_to_cm(cm_to_disparity(cm)), cm, delta=1)
        # Downward detection is the forward formula shifted by 10 cm
        self.assertEqual(cm_to_disparity(40, downward=True), cm_to_disparity(30))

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


if __name__ == '__main__':
    unittest.main()
