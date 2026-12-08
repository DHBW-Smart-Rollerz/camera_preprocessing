# Copyright (c) 2026 Smart Rollerz e.V. All rights reserved.
"""Creates the calibration file of an additional bird's eye view (e.g. parking).

Computes intrinsics and extrinsics in full resolution (bev_calibration) and writes a
file in the format of calib.bin. The regular calibration (config/calib.bin of the
share directory, /camera/image/bev) is not touched.

Usage (after sourcing the workspace):

    ros2 run camera_preprocessing calibrate_bev_view \
        --chessboard src/camera_preprocessing/img/position/chessboard_2026-11-26.png \
        --output src/camera_preprocessing/config/parking_bev/calib_2026-11-26.bin \
        [--intrinsic-dir src/camera_preprocessing/img/calib/new_lens] \
        [--preview /tmp/bev.png --x-range -150 2000 --y-range -1200 1200 \
         --resolution 3]

The chessboard image is a raw camera image (full resolution) of the board lying at
the position_board.world_points of config.yaml. Take it with all four wheels on the
same level as the board (not standing on a calibration plate), otherwise the pitch of
the vehicle during the calibration ends up in the bird's eye view.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ament_index_python.packages import (
    PackageNotFoundError,
    get_package_share_directory,
)

from camera_preprocessing.transformation.bev_calibration import (
    calibrate_extrinsics,
    calibrate_intrinsics,
    to_calibration,
    world_points_from_config,
)
from camera_preprocessing.transformation.calibration import Calibration
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from camera_preprocessing.transformation.region_birdseye import RegionBirdseye

SOURCE_DIR = Path(__file__).resolve().parents[1]


def _default(relative: str) -> Path:
    """Return a file of the package (source tree first, then share directory)."""
    source = SOURCE_DIR / relative
    if source.exists():
        return source
    try:
        return Path(get_package_share_directory("camera_preprocessing")) / relative
    except PackageNotFoundError:
        return source


def main() -> None:
    """Calibrate and write the calibration file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chessboard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--intrinsic-dir", type=Path, default=_default("img/calib/new_lens")
    )
    parser.add_argument("--config", type=Path, default=_default("config/config.yaml"))
    parser.add_argument("--preview", type=Path, help="Write the view of the board")
    parser.add_argument("--x-range", type=float, nargs=2, default=(-150.0, 2000.0))
    parser.add_argument("--y-range", type=float, nargs=2, default=(-1200.0, 1200.0))
    parser.add_argument("--resolution", type=float, default=3.0)
    args = parser.parse_args()

    calibration = Calibration(
        calibration_path=str(args.output),
        config_path=str(args.config),
        distortion_calibration_dir=str(args.intrinsic_dir),
        extrinsic_chessboard_file=str(args.chessboard),
    )
    calibration.load_config(str(args.config))
    intrinsic_board = calibration.config["calibration_board"]

    images = sorted(
        p
        for p in args.intrinsic_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    intrinsics = calibrate_intrinsics(
        images,
        tuple(intrinsic_board["board_size"]),
        float(intrinsic_board["square_size"]),
    )
    print(
        f"Intrinsics: {intrinsics.num_images} images, RMS {intrinsics.rms:.3f} px, "
        f"fx {intrinsics.camera_matrix[0, 0]:.1f} fy "
        f"{intrinsics.camera_matrix[1, 1]:.1f} px ({intrinsics.image_size[0]}x"
        f"{intrinsics.image_size[1]})"
    )

    board_size, world_points = world_points_from_config(args.config)
    image = cv2.imread(str(args.chessboard), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(args.chessboard)
    extrinsics = calibrate_extrinsics(image, intrinsics, board_size, world_points)
    position = extrinsics.camera_position * 1000
    print(
        f"Extrinsics: reprojection {extrinsics.reprojection_error:.3f} px, camera at "
        f"x {position[0]:.0f} y {position[1]:.0f} z {position[2]:.0f} mm, tilt "
        f"{extrinsics.tilt_deg:.2f} deg, yaw {extrinsics.yaw_deg:.2f} deg"
    )

    to_calibration(calibration, intrinsics, extrinsics)
    if not calibration.all_calibrated:
        raise RuntimeError("Calibration incomplete, nothing written")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calibration.save_calibration(str(args.output))
    print(f"Written {args.output}")

    if args.preview:
        view = RegionBirdseye(
            CoordinateTransform(calib=calibration),
            x_range=tuple(args.x_range),
            y_range=tuple(args.y_range),
            resolution=args.resolution,
        )
        maps = view.raw_maps(
            calibration._calib_distortion["new_camera_matrix"],
            calibration._calib_distortion["dist_coeffs"],
            tuple(int(v) for v in calibration.config["target_size"]),
            intrinsics.image_size,
        )
        preview = cv2.cvtColor(view.warp_raw(image, maps), cv2.COLOR_GRAY2BGR)
        corners = view.world_to_pixel(np.asarray(world_points)[:, :2] * 1000)
        for u, v in corners:
            cv2.circle(preview, (round(u), round(v)), 3, (0, 0, 255), -1)
        cv2.imwrite(str(args.preview), preview)
        print(f"Preview (red: nominal corners) {args.preview}")


if __name__ == "__main__":
    main()
