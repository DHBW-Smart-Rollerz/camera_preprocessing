#!/usr/bin/env python3

# Copyright (c) 2024 Smart Rollerz e.V. All rights reserved.

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from timing.timer import Timer

from camera_preprocessing.transformation.bev_calibration import load_calibration_file
from camera_preprocessing.transformation.birds_eyed_view import Birdseye
from camera_preprocessing.transformation.calibration import Calibration
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from camera_preprocessing.transformation.distortion import Distortion
from camera_preprocessing.transformation.region_birdseye import (
    BEV_TOPIC_PREFIX,
    TARGET_BRIGHTNESS,
    RegionBirdseye,
    bev_topic_name,
    brightness_factor,
)

if TYPE_CHECKING:
    import numpy as np
    from rclpy.publisher import Publisher

# Sources of an additional bird's eye view
SOURCE_RAW = "raw"  # One remap from the raw image (own calibration possible)
SOURCE_UNDISTORTED = "undistorted"  # Warp of the undistorted image (calib.bin)
# Queue depth of the images: only the newest image is processed, older ones are dropped
IMAGE_QUEUE = 1
# Mean brightness [0, 255] of the images of the regular pipeline. The views with
# the source "raw" use TARGET_BRIGHTNESS, the brightness of their training data
PIPELINE_BRIGHTNESS = 40


class BevView:
    """Additional bird's eye view with its publisher and source."""

    def __init__(
        self,
        view: RegionBirdseye,
        publisher: Publisher,
        source: str,
        calibration: Calibration,
    ):
        """Initialize the BevView.

        Args:
            view: Region of the view.
            publisher: Publisher of the view.
            source: SOURCE_RAW or SOURCE_UNDISTORTED.
            calibration: Calibration of the view (maps of the raw source).
        """
        self.view = view
        self.publisher = publisher
        self.source = source
        self.calibration = calibration
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self._raw_size: tuple[int, int] | None = None

    def from_raw(self, raw: np.ndarray) -> np.ndarray:
        """Compute the view from the raw image (maps computed on the first image)."""
        raw_size = (raw.shape[1], raw.shape[0])
        if self._maps is None or raw_size != self._raw_size:
            distortion = self.calibration._calib_distortion
            self._maps = self.view.raw_maps(
                distortion["new_camera_matrix"],
                distortion["dist_coeffs"],
                tuple(int(v) for v in self.calibration.config["target_size"]),
                raw_size,
            )
            self._raw_size = raw_size
        return RegionBirdseye.warp_raw(raw, self._maps)


class CameraPreprocessing(Node):
    """CameraPreprocessing Node."""

    def __init__(self):
        """Initialize the CameraPreprocessing node."""
        super().__init__("camera_preprocessing")

        # Get parameters from the parameter server
        package_share_path = get_package_share_directory("camera_preprocessing")
        self.get_logger().info(f"Package Path: {package_share_path}")

        debug = self.declare_parameter("debug", value=False).value
        calibration_file = str(
            Path(package_share_path)
            / self.declare_parameter("calibration_file", "config/calib.bin").value
        )
        config_file = str(
            Path(package_share_path)
            / self.declare_parameter("config_file", "config/config.yaml").value
        )
        calibration_images_path = str(
            Path(package_share_path)
            / self.declare_parameter(
                "calibration_images_path", "img/calib/Neue_3MP_Kamera/"
            ).value
        )
        position_calib_img_path = str(
            Path(package_share_path)
            / self.declare_parameter(
                "position_calib_img_path", "img/position/chessboard.png"
            ).value
        )
        num_skip_frames = self.declare_parameter("num_skip_frames", 1).value
        subscriber_topic = self.declare_parameter(
            "image_topic", "/camera/image_raw"
        ).value
        undistorted_publisher_topic = self.declare_parameter(
            "undistorted_publisher_topic", "/camera/undistorted"
        ).value
        birds_eye_publisher_topic = self.declare_parameter(
            "birds_eye_publisher_topic", "/camera/birds_eye"
        ).value

        # Additional bird's eye views of freely chosen regions on the ground, each
        # one on its own topic <bev_view_topic_prefix>_<name>, e.g.
        # /camera/image/bev_wide (region_birdseye.bev_topic_name). Names of the views
        # in bev_views, their region in bev_view.<name>.x_range, .y_range and
        # .resolution.
        self.bev_view_topic_prefix = self.declare_parameter(
            "bev_view_topic_prefix", BEV_TOPIC_PREFIX
        ).value
        bev_view_names = self.declare_parameter(
            "bev_views", Parameter.Type.STRING_ARRAY
        ).value

        self.frame_counter = 0
        self.num_skip_frames = num_skip_frames
        self.bridge = CvBridge()

        # Load distortion and bird's eye view transformations
        self.calibration = Calibration(
            calibration_file,
            config_file,
            calibration_images_path,
            position_calib_img_path,
            debug,
        )
        self.calibration.setup()
        self.distorter = Distortion(self.calibration, debug)
        self.bird = Birdseye(self.calibration, self.distorter, debug)

        # Additional bird's eye views, use the same calibration as the regular one
        self.coordinate_transform = CoordinateTransform(
            calib=self.calibration, debug=debug
        )
        self.package_share_path = package_share_path
        self.config_file = config_file
        self.bev_views: list[BevView] = []
        for name in bev_view_names or []:
            if name:  # [""]: no additional view
                self.add_bev_view(name, **self.bev_view_config(name))

        # Initialize subscribers and publishers
        self.image_subscriber = self.create_subscription(
            Image, subscriber_topic, self.on_raw_image, IMAGE_QUEUE
        )
        self.undistorted_image_publisher = self.create_publisher(
            Image, undistorted_publisher_topic, IMAGE_QUEUE
        )
        self.birds_eye_publisher = self.create_publisher(
            Image, birds_eye_publisher_topic, IMAGE_QUEUE
        )

        # The views from the raw image (e.g. the parking view) are computed and
        # published in this thread while the regular pipeline runs: they do not wait
        # for downscale, undistortion and bird's eye view (OpenCV releases the GIL).
        self.raw_view_worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="raw_views"
        )

        self.get_logger().info("CameraPreprocessing node initialized")

    def bev_view_config(self, name: str) -> dict[str, list[float] | float | str]:
        """Declare and read the parameters of an additional bird's eye view.

        Args:
            name: Name of the view in bev_views.

        Returns:
            Keyword arguments of add_bev_view (x_range, y_range, resolution,
            calibration_file, source).

        Raises:
            ValueError: If a parameter of the view is missing.
        """
        # Dynamic typing: integers in the yaml (e.g. [-150, 2000]) are accepted
        number = ParameterDescriptor(dynamic_typing=True)
        config = {}
        for key in ("x_range", "y_range", "resolution"):
            value = self.declare_parameter(f"bev_view.{name}.{key}", None, number).value
            if value is None:
                raise ValueError(
                    f"Parameter bev_view.{name}.{key} of the bird's eye view '{name}' "
                    "is missing"
                )
            config[key] = value
        # Own calibration file of the view (relative to the share directory), "": the
        # regular calibration. Source "raw": one remap from the raw image,
        # "undistorted": warp of the undistorted image (regular pipeline).
        config["calibration_file"] = self.declare_parameter(
            f"bev_view.{name}.calibration_file", ""
        ).value
        config["source"] = self.declare_parameter(
            f"bev_view.{name}.source", SOURCE_RAW
        ).value
        return config

    def add_bev_view(
        self,
        name: str,
        x_range: tuple[float, float] | list[float],
        y_range: tuple[float, float] | list[float],
        resolution: float,
        *,
        calibration_file: str = "",
        source: str = SOURCE_RAW,
    ) -> str:
        """Publish an additional bird's eye view of a rectangle on the ground.

        The view is published on <bev_view_topic_prefix>_<name>, e.g.
        add_bev_view("wide", (-150, 2000), (-1200, 1200), 3.0) publishes
        /camera/image/bev_wide.

        Args:
            name: Name of the view, part of the topic (lowercase letters, digits and
                "_", starting with a letter).
            x_range: Region on the ground in driving direction (min, max) in mm.
            y_range: Region on the ground to the left (min, max) in mm.
            resolution: Size of a pixel in mm.
            calibration_file: Own calibration of the view (path relative to the
                share directory, format of calib.bin, see calibrate_bev_view), "":
                the regular calibration. Only with the source "raw".
            source: SOURCE_RAW (one remap from the raw image) or SOURCE_UNDISTORTED
                (warp of the undistorted image of the regular pipeline).

        Returns:
            The topic of the view.

        Raises:
            ValueError: If the name is invalid, the source is unknown or a
                calibration file is given for the source "undistorted".
        """
        topic = bev_topic_name(name, self.bev_view_topic_prefix)
        if any(bev.publisher.topic_name == topic for bev in self.bev_views):
            self.get_logger().warning(f"Bird's eye view {topic} exists already")
            return topic
        if source not in (SOURCE_RAW, SOURCE_UNDISTORTED):
            raise ValueError(f"Unknown source '{source}' of a bird's eye view")
        calibration, transform = self.calibration, self.coordinate_transform
        if calibration_file:
            if source != SOURCE_RAW:
                raise ValueError("An own calibration file needs the source 'raw'")
            calibration = load_calibration_file(
                Path(self.package_share_path) / calibration_file, self.config_file
            )
            transform = CoordinateTransform(calib=calibration)
        view = RegionBirdseye(
            transform,
            x_range=(float(x_range[0]), float(x_range[1])),
            y_range=(float(y_range[0]), float(y_range[1])),
            resolution=float(resolution),
        )
        publisher = self.create_publisher(Image, topic, IMAGE_QUEUE)
        self.bev_views.append(BevView(view, publisher, source, calibration))
        self.get_logger().info(
            f"Bird's eye view x={list(view.x_range)} mm, y={list(view.y_range)} mm, "
            f"{view.resolution:g} mm/px -> {view.size[0]}x{view.size[1]} px on {topic}"
            f" (source {source}, calibration {calibration_file or 'calib.bin'})"
        )
        return topic

    def on_raw_image(self, image: Image) -> None:
        """Callback function for the raw image subscriber.

        Every output is only computed if it has subscribers. The regular pipeline
        (downscale, brightness, undistortion, bird's eye view) runs for
        /camera/image/undistorted, /camera/image/bev and the views with the source
        "undistorted". The views with the source "raw" are one remap of the raw
        image, scaled to TARGET_BRIGHTNESS instead of PIPELINE_BRIGHTNESS. All
        images keep the header of the raw image (time stamp of the camera).

        Args:
            image: Raw image from the camera.
        """
        if self.frame_counter < self.num_skip_frames:
            self.frame_counter += 1
            return
        self.frame_counter = 0

        with Timer(name="msg_transform", filter_strength=40):
            try:
                # mono8: no copy for a mono camera, converted for a color camera
                raw = self.bridge.imgmsg_to_cv2(image, "mono8")
            except CvBridgeError as e:
                self.get_logger().error(f"CvBridge Error: {e}")
                return
        factor = brightness_factor(raw, PIPELINE_BRIGHTNESS)
        factor_raw_views = brightness_factor(raw, TARGET_BRIGHTNESS)

        publish_undistorted = (
            self.undistorted_image_publisher.get_subscription_count() > 0
        )
        publish_birds_eye = self.birds_eye_publisher.get_subscription_count() > 0
        views = [
            bev for bev in self.bev_views if bev.publisher.get_subscription_count()
        ]
        raw_views = [bev for bev in views if bev.source == SOURCE_RAW]
        raw_done = (
            self.raw_view_worker.submit(
                self.publish_raw_views, raw_views, raw, factor_raw_views, image
            )
            if raw_views
            else None
        )
        need_undistorted = (
            publish_undistorted
            or publish_birds_eye
            or any(bev.source == SOURCE_UNDISTORTED for bev in views)
        )

        img_undistorted = None
        if need_undistorted:
            with Timer(name="downscale", filter_strength=40):
                cv_img = self.calibration.downscale_image(raw)
            with Timer(name="Thresh", filter_strength=40):
                cv_img = cv2.convertScaleAbs(cv_img, alpha=factor, beta=0)
            with Timer(name="undistortion", filter_strength=40):
                img_undistorted = self.distorter.undistort_image(cv_img)
            if publish_undistorted:
                self.publish(self.undistorted_image_publisher, img_undistorted, image)
        if publish_birds_eye:
            with Timer(name="birds_eye", filter_strength=40):
                img_birds_eye = self.bird.transform_img(img_undistorted)
            self.publish(self.birds_eye_publisher, img_birds_eye, image)

        for bev in views:
            if bev.source == SOURCE_RAW:
                continue  # Worker thread
            size = f"{bev.view.size[0]}x{bev.view.size[1]}"
            with Timer(name=f"bev {size} {bev.source}", filter_strength=40):
                img_view = bev.view.warp(img_undistorted)
            self.publish(bev.publisher, img_view, image)
        if raw_done is not None:
            raw_done.result()  # Before the next image and before printing the timers

        Timer().print()

    def publish_raw_views(
        self, views: list[BevView], raw: np.ndarray, factor: float, image: Image
    ) -> None:
        """Compute and publish the views with the source "raw" (worker thread).

        Args:
            views: Views with the source "raw" that have subscribers.
            raw: Raw camera image (grayscale).
            factor: Brightness factor of the views from the raw image.
            image: Raw image message (header with the time stamp of the camera).
        """
        for bev in views:
            size = f"{bev.view.size[0]}x{bev.view.size[1]}"
            with Timer(name=f"bev {size} {bev.source}", filter_strength=40):
                img_view = cv2.convertScaleAbs(bev.from_raw(raw), alpha=factor, beta=0)
            self.publish(bev.publisher, img_view, image)

    def publish(self, publisher: Publisher, image_cv2: np.ndarray, raw: Image) -> None:
        """Publish an image with the header of the raw image.

        Args:
            publisher: Publisher of the image.
            image_cv2: Grayscale image in OpenCV format.
            raw: Raw image message (header with the time stamp of the camera).
        """
        with Timer(name="publish", filter_strength=40):
            publisher.publish(
                self.bridge.cv2_to_imgmsg(image_cv2, "8UC1", header=raw.header)
            )


def main(args: list[str] | None = None) -> None:
    """Main function to start the CameraPreprocessing node.

    Args:
        args: Launch Arguments (default: {None})
    """
    rclpy.init(args=args)
    camera_preprocessing = CameraPreprocessing()
    try:
        rclpy.spin(camera_preprocessing)
    except KeyboardInterrupt:
        pass
    finally:
        camera_preprocessing.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
