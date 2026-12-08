# Copyright (c) 2026 Smart Rollerz e.V. All rights reserved.
"""Calibration of an additional bird's eye view (RegionBirdseye) in full resolution.

The regular calibration (Calibration.setup) finds the chessboard corners in the image
downscaled to target_size, after an adaptive threshold and a morphological closing.
This module computes a calibration of the same file format (cv2.FileStorage, readable
by Calibration.load_calibration) from the full resolution image:

1. Intrinsics from the chessboard images of the distortion calibration
   (findChessboardCornersSB with sub-pixel accuracy, raw image size).
2. Extrinsics from the chessboard on the ground (solvePnP IPPE + Levenberg-Marquardt),
   world points of config.yaml (position_board).
3. The camera matrix is scaled to target_size, so CoordinateTransform and the
   undistortion of the regular pipeline work with the file unchanged.

A view with its own calibration file is used e.g. for the parking bird's eye view, the
regular calibration (calib.bin, /camera/image/bev) is not changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import yaml

from camera_preprocessing.transformation.calibration import Calibration

if TYPE_CHECKING:
    from collections.abc import Iterable

# Minimum number of images with a detected board for the intrinsics
MIN_IMAGES = 3
# Flags of the sector based chessboard detector (sub-pixel accurate corners)
SB_FLAGS = (
    cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
)


@dataclass
class Intrinsics:
    """Intrinsic calibration in the resolution of the raw camera image."""

    camera_matrix: np.ndarray  # (3, 3)
    dist_coeffs: np.ndarray  # (1, N)
    image_size: tuple[int, int]  # Width, height of the raw image
    rms: float  # Reprojection error in px
    num_images: int


@dataclass
class Extrinsics:
    """Pose of the camera relative to the ground (vehicle frame, m)."""

    rvec: np.ndarray  # (3,), world -> camera
    tvec: np.ndarray  # (3,), world -> camera, m
    corners: np.ndarray  # (N, 2) detected corners in px of the raw image
    reprojection_error: float  # Mean distance in px of the raw image

    @property
    def rotation(self) -> np.ndarray:
        """Return the rotation world -> camera (3, 3)."""
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def camera_position(self) -> np.ndarray:
        """Return the position of the camera in the vehicle frame (m)."""
        return -self.rotation.T @ self.tvec

    @property
    def tilt_deg(self) -> float:
        """Return the angle of the optical axis below the horizontal (deg)."""
        axis = self.rotation.T @ np.array([0.0, 0.0, 1.0])
        return float(np.degrees(np.arcsin(-axis[2])))

    @property
    def yaw_deg(self) -> float:
        """Return the yaw of the optical axis (deg, positive to the left)."""
        axis = self.rotation.T @ np.array([0.0, 0.0, 1.0])
        return float(np.degrees(np.arctan2(axis[1], axis[0])))


def find_chessboard(
    image: np.ndarray, board_size: tuple[int, int]
) -> np.ndarray | None:
    """Find the inner chessboard corners with sub-pixel accuracy.

    Args:
        image: Grayscale image in full resolution.
        board_size: Inner corners (columns, rows).

    Returns:
        Corners (N, 2) in px or None if the board was not found.
    """
    found, corners = cv2.findChessboardCornersSB(image, board_size, SB_FLAGS)
    if not found:
        return None
    return corners.reshape(-1, 2).astype(np.float64)


def calibrate_intrinsics(
    image_paths: Iterable[str | Path],
    board_size: tuple[int, int],
    square_size: float,
) -> Intrinsics:
    """Calibrate the camera matrix and the distortion in full resolution.

    Args:
        image_paths: Images of the calibration chessboard.
        board_size: Inner corners (columns, rows).
        square_size: Size of a square in m (does not change the intrinsics).

    Returns:
        The intrinsic calibration.

    Raises:
        RuntimeError: If the board is found in less than 3 images.
    """
    grid = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    grid *= square_size

    object_points, image_points = [], []
    image_size: tuple[int, int] | None = None
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        image_size = (image.shape[1], image.shape[0])
        corners = find_chessboard(image, board_size)
        if corners is not None:
            object_points.append(grid)
            image_points.append(corners.astype(np.float32))
    if len(image_points) < MIN_IMAGES or image_size is None:
        raise RuntimeError(
            f"Chessboard {board_size} found in {len(image_points)} images, "
            f"need {MIN_IMAGES}"
        )

    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    return Intrinsics(camera_matrix, dist_coeffs, image_size, rms, len(image_points))


def calibrate_extrinsics(
    image: np.ndarray,
    intrinsics: Intrinsics,
    board_size: tuple[int, int],
    world_points: np.ndarray,
) -> Extrinsics:
    """Calibrate the pose of the camera from a chessboard on the ground.

    The corner order of the detector can be reversed relative to the world points
    (board rotated by 180 deg in the image), the order with the smaller reprojection
    error is used.

    Args:
        image: Grayscale image of the chessboard in full resolution.
        intrinsics: Intrinsic calibration of the same resolution.
        board_size: Inner corners (columns, rows).
        world_points: Positions of the corners on the ground (N, 3) in m.

    Returns:
        The extrinsic calibration.

    Raises:
        RuntimeError: If the board is not found.
    """
    if (image.shape[1], image.shape[0]) != intrinsics.image_size:
        raise RuntimeError(
            f"Chessboard image {image.shape[1]}x{image.shape[0]} px, intrinsics "
            f"{intrinsics.image_size[0]}x{intrinsics.image_size[1]} px"
        )
    corners = find_chessboard(image, board_size)
    if corners is None:
        raise RuntimeError(f"Chessboard {board_size} not found")
    world_points = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    k, d = intrinsics.camera_matrix, intrinsics.dist_coeffs

    best: Extrinsics | None = None
    for candidate in (corners, corners[::-1].copy()):
        _, rvec, tvec = cv2.solvePnP(
            world_points, candidate, k, d, flags=cv2.SOLVEPNP_IPPE
        )
        rvec, tvec = cv2.solvePnPRefineLM(world_points, candidate, k, d, rvec, tvec)
        projected, _ = cv2.projectPoints(world_points, rvec, tvec, k, d)
        error = float(
            np.linalg.norm(projected.reshape(-1, 2) - candidate, axis=1).mean()
        )
        if best is None or error < best.reprojection_error:
            best = Extrinsics(rvec.ravel(), tvec.ravel(), candidate, error)
    return best


def scale_camera_matrix(
    camera_matrix: np.ndarray,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    """Scale a camera matrix to another image size (cv2.resize, pixel centers).

    Args:
        camera_matrix: Camera matrix (3, 3) of the source size.
        source_size: Width, height of the source image.
        target_size: Width, height of the target image.

    Returns:
        Camera matrix (3, 3) of the target size.
    """
    sx = target_size[0] / source_size[0]
    sy = target_size[1] / source_size[1]
    scaled = np.array(camera_matrix, dtype=np.float64)
    scaled[0, 0] *= sx
    scaled[1, 1] *= sy
    scaled[0, 1] *= sx
    scaled[0, 2] = (scaled[0, 2] + 0.5) * sx - 0.5
    scaled[1, 2] = (scaled[1, 2] + 0.5) * sy - 0.5
    return scaled


def to_calibration(
    calibration: Calibration,
    intrinsics: Intrinsics,
    extrinsics: Extrinsics,
) -> None:
    """Store the calibration in a Calibration object (format of calib.bin).

    The camera matrix is stored for target_size of the config (undistorted image of
    the regular pipeline). The bird's eye view homography of the regular view is
    computed from the chessboard like Calibration.calibrate_birds_eye, so the file is
    complete (all_calibrated).

    Args:
        calibration: Calibration with loaded config, its data is replaced.
        intrinsics: Intrinsic calibration (raw image size).
        extrinsics: Extrinsic calibration.
    """
    target_size = tuple(int(v) for v in calibration.config["target_size"])
    camera_matrix = scale_camera_matrix(
        intrinsics.camera_matrix, intrinsics.image_size, target_size
    )
    stamp = float(Path(calibration._extrinsic_chessboard_file).stat().st_mtime)
    calibration._calib_distortion = {
        "internal_camera_matrix": camera_matrix.copy(),
        "new_camera_matrix": camera_matrix,
        "new_camera_matrix_inv": np.linalg.inv(camera_matrix),
        "dist_coeffs": np.asarray(intrinsics.dist_coeffs, dtype=np.float64),
        "error": float(intrinsics.rms),
        "target_size": np.array(target_size),
    }
    w_t_c = np.eye(4)
    w_t_c[:3, :3] = extrinsics.rotation
    w_t_c[:3, 3] = extrinsics.tvec
    calibration._calib_extrinsic = {
        "wTc": w_t_c,
        "cTw": np.linalg.inv(w_t_c),
        "target_size": np.array(target_size),
    }
    calibration._timestamps = dict.fromkeys(calibration._timestamps, stamp)
    calibration.is_distortion_calibrated = True
    calibration.is_extrinsic_calibrated = True

    # Corners in the undistorted image of target_size for the regular bird's eye view
    corners = cv2.undistortPoints(
        extrinsics.corners.reshape(-1, 1, 2),
        intrinsics.camera_matrix,
        intrinsics.dist_coeffs,
        P=camera_matrix,
    ).astype(np.float32)
    calibration.calibrate_birds_eye(corners)


def load_calibration_file(path: str | Path, config_path: str | Path) -> Calibration:
    """Load a calibration file without recalibrating if it is incomplete.

    Calibration.setup() calibrates again (and overwrites the file) if the file is
    missing. A view with its own calibration file must never do that.

    Args:
        path: Calibration file (format of calib.bin).
        config_path: config.yaml of camera_preprocessing.

    Returns:
        The loaded calibration.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: If the file is incomplete.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Calibration file {path} not found")
    calibration = Calibration(calibration_path=str(path), config_path=str(config_path))
    calibration.load_config(str(config_path))
    calibration.load_calibration(str(path))
    if not calibration.all_calibrated:
        raise RuntimeError(f"Calibration file {path} is incomplete")
    # Read only: CoordinateTransform calls setup(), which saves the calibration again
    calibration.save_calibration = lambda _path: None
    return calibration


def world_points_from_config(
    config_path: str | Path,
) -> tuple[tuple[int, int], np.ndarray]:
    """Read the chessboard on the ground from config.yaml (position_board).

    Args:
        config_path: config.yaml of camera_preprocessing.

    Returns:
        Board size (inner corners) and the world points (N, 3) in m.
    """
    with Path(config_path).open() as file:
        board = yaml.safe_load(file)["position_board"]
    return tuple(board["board_size"]), np.asarray(board["world_points"], float)
