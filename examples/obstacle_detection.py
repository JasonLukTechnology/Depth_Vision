#!/usr/bin/env python3
"""
Example script for using stereo vision navigation system.

This script demonstrates how to use the stereo vision package
to detect obstacles and make navigation decisions, and saves/shows
the intermediate images (frames, disparity map, block map).
"""
import sys
from pathlib import Path

import cv2

# Add the parent directory to the path so we can import the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from stereo_vision.stereo_depth_map import (
    CALIB_FOLDER,
    DEFAULT_MATCHER,
    DEFAULT_SCALE,
    MATCHER_PARAMS,
    MIN_BLOB_AREA,
    DisparityEngine,
    compute_depth,
    describe_result,
    load_distance_model,
    navigate,
    save_block_map,
    setup_logging,
)


def visualize_detection(image_path, distance_cm=30, downward=False,
                        calib_folder=CALIB_FOLDER, output_dir="output", show=True,
                        min_blob_area=MIN_BLOB_AREA, engine=None):
    """Process a stereo image once and save/visualize every stage of the result."""
    # Depth stage runs exactly once; navigation reuses its disparity map
    # (previously the whole pipeline ran twice: here and again inside process_stereo_image)
    print("Rectifying and computing disparity map...")
    # Full frame (rows=None): the whole disparity map is saved and shown, not just detector rows
    depth = compute_depth(image_path, calib_folder, engine)

    print(f"Processing for navigation with distance: {distance_cm}cm...")
    result, angle, (block_x, block_y, _) = navigate(
        depth.disparity, distance_cm, downward, depth.max_disparity, min_blob_area,
        load_distance_model(calib_folder),  # fitted model if present (was always the default)
    )
    print(f"\nNavigation Result: {describe_result(result, angle)}\n")

    # Save visualization images into output_dir
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    base_name = Path(image_path).stem
    cv2.imwrite(str(output_dir / f"{base_name}_disparity.jpg"), depth.disparity_color)
    cv2.imwrite(str(output_dir / f"{base_name}_left.jpg"), depth.left_frame)
    cv2.imwrite(str(output_dir / f"{base_name}_right.jpg"), depth.right_frame)
    # Detected obstacle pixels painted red over the left frame -> <name>_BlockMap.jpg
    save_block_map(output_dir / f"{base_name}.jpg", depth.left_frame, block_x, block_y)

    print(f"Visualization images saved to {output_dir}/{base_name}_*.jpg")

    # Show images unless --no-show (the old $DISPLAY check never fired on Windows)
    if show:
        overlay = cv2.addWeighted(depth.left_frame, 0.5, depth.disparity_color, 0.5, 0.0)
        cv2.imshow("Left Image", depth.left_frame)
        cv2.imshow("Disparity Overlay", overlay)
        print("Press any key to exit...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result, angle


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize stereo obstacle detection")
    parser.add_argument("image", help="Path to stereo image file")
    parser.add_argument("--distance", type=int, default=30, help="Detection distance in cm")
    parser.add_argument("--downward", action="store_true", help="Look downward for obstacles")
    parser.add_argument("--calib", default=CALIB_FOLDER, help="Calibration results folder")
    parser.add_argument("--output", default="output", help="Folder for the saved images")
    parser.add_argument("--no-show", action="store_true", help="Don't open image windows (headless)")
    parser.add_argument("--min-blob", type=int, default=MIN_BLOB_AREA,
                        help="Noise filter: min obstacle region size in pixels (0 = off)")
    parser.add_argument("--matcher", choices=sorted(MATCHER_PARAMS), default=DEFAULT_MATCHER,
                        help="Stereo matcher: sgbm (best quality) or bm (original StereoBM)")
    parser.add_argument("--scale", type=float, choices=(1, 0.5), default=DEFAULT_SCALE,
                        help="Matching resolution: 0.5 = half (fast, default) or 1 = full")

    args = parser.parse_args()
    setup_logging()  # show the library's progress lines (it logs instead of printing)

    visualize_detection(args.image, args.distance, args.downward,
                        args.calib, args.output, show=not args.no_show,
                        min_blob_area=args.min_blob,
                        engine=DisparityEngine(args.matcher, args.scale))
