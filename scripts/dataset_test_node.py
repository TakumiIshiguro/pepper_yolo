"""ROS 2 offline test node for Pepper-YOLO dataset image export."""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import rclpy
import torch
from rclpy.parameter import Parameter

from .node import PepperYoloNodeBase, ensure_default_params_file


class PepperYoloDatasetTestNode(PepperYoloNodeBase):
    """Run Pepper-YOLO on dataset images and save prediction overlays."""

    def __init__(self) -> None:
        super().__init__('pepper_yolo_dataset_test_node')
        self.declare_parameter('dataset_root', Parameter.Type.STRING)
        self.declare_parameter('images_subdir', Parameter.Type.STRING)
        self.declare_parameter('output_subdir', Parameter.Type.STRING)
        self.declare_parameter('score_threshold', Parameter.Type.DOUBLE)
        self.declare_parameter('max_detections', Parameter.Type.INTEGER)

        self.model.eval()
        self.load_weights()

        dataset_root = Path(self.require_string_parameter('dataset_root')).expanduser()
        images_subdir = self.require_string_parameter('images_subdir')
        output_subdir = self.require_string_parameter('output_subdir')
        self.score_threshold = self.require_double_parameter('score_threshold')
        self.max_detections = self.require_integer_parameter('max_detections')

        self.images_dir = dataset_root / images_subdir
        self.output_dir = dataset_root / output_subdir
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f'Image directory not found: {self.images_dir}')

    def run_export(self) -> None:
        """Infer on every dataset image and save an annotated PNG."""
        image_paths = self.discover_images()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.get_logger().info(
            f'Exporting predictions for {len(image_paths)} images from {self.images_dir} '
            f'to {self.output_dir}.'
        )

        saved_count = 0
        with torch.inference_mode():
            for image_path in image_paths:
                rgb_image = self.load_rgb_image(image_path)
                image_tensor = self.rgb_image_to_tensor(rgb_image)
                outputs = self.model(image_tensor)
                overlay = self.render_predictions(
                    rgb_image,
                    outputs['predictions'],
                    score_threshold=self.score_threshold,
                    max_detections=self.max_detections,
                )
                output_path = self.output_path_for(image_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                success = cv2.imwrite(
                    str(output_path),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                )
                if not success:
                    raise ValueError(f'Failed to write output image: {output_path}')
                saved_count += 1

        self.get_logger().info(f'Saved {saved_count} prediction images to {self.output_dir}.')

    def discover_images(self) -> List[Path]:
        """Collect supported dataset images recursively."""
        supported_suffixes = {'.png', '.jpg', '.jpeg', '.bmp'}
        image_paths = [
            path
            for path in sorted(self.images_dir.rglob('*'))
            if path.is_file() and path.suffix.lower() in supported_suffixes
        ]
        if not image_paths:
            raise FileNotFoundError(f'No images found under {self.images_dir}.')
        return image_paths

    def load_rgb_image(self, image_path: Path):
        """Read one dataset image from disk as RGB."""
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Failed to read image: {image_path}')
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def output_path_for(self, image_path: Path) -> Path:
        """Map an input image to an output PNG while preserving subdirectories."""
        relative_path = image_path.relative_to(self.images_dir).with_suffix('.png')
        return self.output_dir / relative_path


def main(args: List[str] | None = None) -> None:
    """Run the Pepper-YOLO dataset export node once."""
    runtime_args = ensure_default_params_file(args)
    rclpy.init(args=runtime_args)
    node = PepperYoloDatasetTestNode()
    try:
        node.run_export()
    finally:
        node.destroy_node()
        rclpy.shutdown()
