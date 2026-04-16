"""ROS 2 test node for Pepper-YOLO inference."""

from __future__ import annotations

import cv2
import torch
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

from .node import PepperYoloNodeBase, run_node


class PepperYoloTestNode(PepperYoloNodeBase):
    """Run Pepper-YOLO in inference mode on incoming images."""

    def __init__(self) -> None:
        super().__init__('pepper_yolo_test_node')
        self.declare_parameter('score_threshold', Parameter.Type.DOUBLE)
        self.declare_parameter('max_detections', Parameter.Type.INTEGER)
        self.declare_parameter('window_name', Parameter.Type.STRING)
        self.model.eval()
        self.load_weights()
        self.score_threshold = self.require_double_parameter('score_threshold')
        self.max_detections = self.require_integer_parameter('max_detections')
        self.window_name = self.require_string_parameter('window_name')
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        image_topic = self.require_string_parameter('image_topic')
        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            10,
        )

    def image_callback(self, msg: Image) -> None:
        try:
            rgb_image = self.image_to_numpy(msg)
            image_tensor = self.image_to_tensor(msg)
            with torch.inference_mode():
                outputs = self.model(image_tensor)
            overlay = self.render_predictions(
                rgb_image,
                outputs['predictions'],
                score_threshold=self.score_threshold,
                max_detections=self.max_detections,
            )
            cv2.imshow(self.window_name, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)
        except Exception as exc:  # pragma: no cover - runtime safety
            self.get_logger().error(f'Inference failed: {exc}')

    def destroy_node(self) -> bool:
        """Close the visualization window before shutdown."""
        cv2.destroyWindow(self.window_name)
        return super().destroy_node()


def main(args: List[str] | None = None) -> None:
    """Run the Pepper-YOLO test node."""
    run_node(PepperYoloTestNode, args=args)
