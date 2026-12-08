# Copyright (c) 2026 Smart Rollerz e.V. All rights reserved.
"""Bird's eye view of a freely chosen rectangle on the ground.

The regular bird's eye view (Birdseye, /camera/image/bev) covers a fixed region of
about x = -120..1280 mm and y = -920..1000 mm. A RegionBirdseye is computed from the
undistorted image with the same calibration for any rectangle on the ground and any
resolution, e.g. a larger region for parking. It does not change the regular bird's
eye view, which other nodes rely on.

camera_preprocessing publishes every configured view on its own topic named after
the view (bev_topic_name), e.g. the view "wide" on /camera/image/bev_wide. A
subscriber needs the same region and resolution for the conversion between px and
mm; the size of the image (RegionBirdseye.size) shows a mismatch.

Image axes: up = +x (forward), right = -y (right), like the regular bird's eye view.
The image is a linear map of the ground (vehicle frame of the calibration, mm):

    x = x_range[1] - v * resolution
    y = y_range[1] - u * resolution

with the pixel (u, v) = (column, row). Pixels outside of the camera's field of view
are black.

The optional correction (a homography from the nominal frame of the calibration to
the real vehicle frame, e.g. fitted by the parking package) only changes the
conversion between pixels and mm, not the image.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import cv2
import numpy as np

from camera_preprocessing.transformation.coordinate_transform import Unit

# Topic of the regular bird's eye view, an additional view <name> is published on
# <BEV_TOPIC_PREFIX>_<name>, e.g. /camera/image/bev_wide
BEV_TOPIC_PREFIX = "/camera/image/bev"
VIEW_NAME = re.compile(r"[a-z][a-z0-9_]*")
# Mean brightness [0, 255] of the views from the raw image (camera_preprocessing_node),
# the brightness of the parking training data
TARGET_BRIGHTNESS = 50

if TYPE_CHECKING:
    from camera_preprocessing.transformation.coordinate_transform import (
        CoordinateTransform,
    )


class RegionBirdseye:
    """Bird's eye view of a rectangle on the ground (vehicle frame, mm)."""

    def __init__(
        self,
        transform: CoordinateTransform,
        x_range: tuple[float, float] = (-150.0, 2000.0),
        y_range: tuple[float, float] = (-1200.0, 1200.0),
        resolution: float = 3.0,
        correction: np.ndarray | None = None,
    ):
        """Initialize the RegionBirdseye.

        Args:
            transform: Coordinate transformation of the calibration.
            x_range: Region on the ground in driving direction (min, max) in mm.
            y_range: Region on the ground to the left (min, max) in mm.
            resolution: Size of a pixel in mm.
            correction: Homography (3, 3) from the nominal to the real vehicle
                frame (mm), None: no correction.

        Raises:
            ValueError: If the region or the resolution is empty.
            RuntimeError: If the camera is not calibrated.
        """
        if x_range[1] <= x_range[0] or y_range[1] <= y_range[0]:
            raise ValueError(f"Invalid region x={x_range}, y={y_range}")
        if resolution <= 0:
            raise ValueError(f"Invalid resolution {resolution}")

        self.x_range = (float(x_range[0]), float(x_range[1]))
        self.y_range = (float(y_range[0]), float(y_range[1]))
        self.resolution = float(resolution)
        self.correction = (
            np.eye(3) if correction is None else np.asarray(correction, dtype=float)
        )
        self.inverse_correction = np.linalg.inv(self.correction)
        self.size = (
            round((self.y_range[1] - self.y_range[0]) / self.resolution),  # width
            round((self.x_range[1] - self.x_range[0]) / self.resolution),  # height
        )

        # Homography from the pixels of this view to the undistorted image, fitted
        # to a grid of ground points (exact for a plane, the grid averages rounding)
        u, v = np.meshgrid(
            np.linspace(0, self.size[0], 9), np.linspace(0, self.size[1], 9)
        )
        pixels = np.stack([u.ravel(), v.ravel()], axis=1)
        world = self.pixel_to_nominal(pixels)
        camera = transform.world_to_camera(
            np.hstack([world, np.zeros((len(world), 1))]), Unit.MILLIMETERS
        )
        if camera is None:
            raise RuntimeError("Camera is not calibrated")
        self.homography, _ = cv2.findHomography(
            pixels.astype(np.float32),
            np.asarray(camera, dtype=np.float32).reshape(-1, 2),
        )
        if self.homography is None:
            raise RuntimeError("Homography of the bird's eye view failed")

    @classmethod
    def from_config(
        cls, transform: CoordinateTransform, config: dict
    ) -> RegionBirdseye:
        """Create the view from a config dict.

        Args:
            transform: Coordinate transformation of the calibration.
            config: Dict with x_range, y_range, resolution and optionally
                ground_correction.

        Returns:
            The view.
        """
        return cls(
            transform,
            x_range=tuple(config["x_range"]),
            y_range=tuple(config["y_range"]),
            resolution=float(config["resolution"]),
            correction=config.get("ground_correction"),
        )

    def raw_maps(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        target_size: tuple[int, int],
        raw_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the remap maps from the raw camera image into this view.

        Combines the downscaling to target_size, the undistortion and the warp into
        one remap: a single interpolation from the full resolution instead of three,
        sharper in the far range and faster. The field of view (black area) is the
        same as with warp(): pixels outside of the undistorted image of target_size
        stay black.

        Args:
            camera_matrix: Camera matrix (3, 3) of the undistorted image of
                target_size (new_camera_matrix of the calibration).
            dist_coeffs: Distortion coefficients of the calibration.
            target_size: Width, height of the undistorted image.
            raw_size: Width, height of the raw camera image.

        Returns:
            Fixed point maps (map1, map2) for cv2.remap.
        """
        u, v = np.meshgrid(
            np.arange(self.size[0], dtype=np.float64),
            np.arange(self.size[1], dtype=np.float64),
        )
        pixels = np.stack([u.ravel(), v.ravel()], axis=1)
        undistorted = apply_homography(self.homography, pixels)
        inside = (
            (undistorted[:, 0] >= 0)
            & (undistorted[:, 0] <= target_size[0] - 1)
            & (undistorted[:, 1] >= 0)
            & (undistorted[:, 1] <= target_size[1] - 1)
        )

        # Undistorted -> distorted pixel of target_size (distortion model of OpenCV)
        normalized = (
            np.hstack([undistorted, np.ones((len(undistorted), 1))])
            @ np.linalg.inv(camera_matrix).T
        )
        distorted, _ = cv2.projectPoints(
            normalized.reshape(-1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            camera_matrix,
            dist_coeffs,
        )
        distorted = distorted.reshape(-1, 2)
        # target_size -> raw image (cv2.resize, pixel centers)
        scale = np.array(raw_size, float) / np.array(target_size, float)
        raw = (distorted + 0.5) * scale - 0.5
        raw[~inside] = -10.0  # Outside of the image: border value (black)

        map_x = raw[:, 0].reshape(self.size[1], self.size[0]).astype(np.float32)
        map_y = raw[:, 1].reshape(self.size[1], self.size[0]).astype(np.float32)
        return cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

    @staticmethod
    def warp_raw(raw: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Transform the raw camera image into this view with maps of raw_maps().

        Args:
            raw: Raw grayscale camera image (raw_size of raw_maps).
            maps: Maps of raw_maps().

        Returns:
            The bird's eye view, black outside of the camera's field of view.
        """
        return cv2.remap(
            raw,
            maps[0],
            maps[1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    def warp(self, undistorted: np.ndarray) -> np.ndarray:
        """Transform the undistorted image into this bird's eye view.

        Args:
            undistorted: Undistorted image (target_size of the calibration).

        Returns:
            The bird's eye view, black outside of the camera's field of view.
        """
        return cv2.warpPerspective(
            undistorted,
            self.homography,
            self.size,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    def pixel_to_world(self, pixels: np.ndarray) -> np.ndarray:
        """Convert pixels of this view to the vehicle frame (with the correction).

        Args:
            pixels: Points in px with shape (N, 2).

        Returns:
            Points in mm with shape (N, 2).
        """
        return apply_homography(self.correction, self.pixel_to_nominal(pixels))

    def world_to_pixel(self, points: np.ndarray) -> np.ndarray:
        """Convert points of the vehicle frame (with the correction) to pixels.

        Args:
            points: Points in mm with shape (N, 2) or (N, 3).

        Returns:
            Points in px with shape (N, 2).
        """
        points = np.asarray(points, dtype=float).reshape(len(points), -1)[:, :2]
        return self.nominal_to_pixel(apply_homography(self.inverse_correction, points))

    def pixel_to_nominal(self, pixels: np.ndarray) -> np.ndarray:
        """Convert pixels to the nominal frame of the calibration (no correction).

        Args:
            pixels: Points in px with shape (N, 2).

        Returns:
            Points in mm with shape (N, 2).
        """
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        x = self.x_range[1] - pixels[:, 1] * self.resolution
        y = self.y_range[1] - pixels[:, 0] * self.resolution
        return np.stack([x, y], axis=1)

    def nominal_to_pixel(self, points: np.ndarray) -> np.ndarray:
        """Convert points of the nominal frame of the calibration to pixels.

        Args:
            points: Points in mm with shape (N, 2) or (N, 3).

        Returns:
            Points in px with shape (N, 2).
        """
        points = np.asarray(points, dtype=float).reshape(len(points), -1)
        u = (self.y_range[1] - points[:, 1]) / self.resolution
        v = (self.x_range[1] - points[:, 0]) / self.resolution
        return np.stack([u, v], axis=1)


def brightness_factor(image: np.ndarray, target: float = TARGET_BRIGHTNESS) -> float:
    """Return the factor that scales the mean brightness of the image to the target.

    The preprocessed images are scaled with cv2.convertScaleAbs(image, alpha=factor).
    The mean of every 4th pixel is used, it equals the mean of the downscaled image.

    Args:
        image: Grayscale camera image (raw or downscaled).
        target: Target mean brightness [0, 255].

    Returns:
        The factor.
    """
    return target / max(float(np.mean(image[::4, ::4])), 1.0)


def apply_homography(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a homography (3, 3) to points.

    Args:
        homography: Homography (3, 3).
        points: Points with shape (N, 2).

    Returns:
        Transformed points with shape (N, 2).
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    result = np.hstack([points, np.ones((len(points), 1))]) @ homography.T
    return result[:, :2] / result[:, 2:]


def bev_topic_name(name: str, prefix: str = BEV_TOPIC_PREFIX) -> str:
    """Return the topic of an additional bird's eye view: <prefix>_<name>.

    The topic stays on the level of the regular bird's eye view (scheme
    /<source>/<type>/<optional sub-topic>), e.g. the view "wide" is published on
    /camera/image/bev_wide next to /camera/image/bev.

    Args:
        name: Name of the view (bev_views of camera_preprocessing): lowercase
            letters, digits and "_", starting with a letter.
        prefix: Topic of the regular bird's eye view.

    Returns:
        The topic name.

    Raises:
        ValueError: If the name is not a valid part of a topic name.
    """
    if not VIEW_NAME.fullmatch(name):
        raise ValueError(
            f"Invalid name '{name}' of a bird's eye view: lowercase letters, digits "
            "and '_', starting with a letter"
        )
    return f"{prefix.rstrip('/')}_{name}"
