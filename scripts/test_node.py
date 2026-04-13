"""ROS 2 test node for Pepper-YOLO inference."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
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
            overlay = self.render_predictions(rgb_image, outputs['predictions'])
            cv2.imshow(self.window_name, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)
        except Exception as exc:  # pragma: no cover - runtime safety
            self.get_logger().error(f'Inference failed: {exc}')

    def render_predictions(
        self,
        rgb_image: np.ndarray,
        predictions,
    ) -> np.ndarray:
        """Overlay decoded detections and keypoints on the camera image."""
        canvas = rgb_image.copy()
        image_height, image_width = canvas.shape[:2]
        detections = self.decode_predictions(predictions)

        for detection in detections:
            cx, cy, width, height = detection['box']
            x1 = int(max((cx - width / 2.0) * image_width, 0.0))
            y1 = int(max((cy - height / 2.0) * image_height, 0.0))
            x2 = int(min((cx + width / 2.0) * image_width, image_width - 1))
            y2 = int(min((cy + height / 2.0) * image_height, image_height - 1))
            score = detection['score']

            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                canvas,
                f'{score:.2f}',
                (x1, max(y1 - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )

            for point_index, keypoint in enumerate(detection['keypoints']):
                key_x = int(keypoint[0] * image_width)
                key_y = int(keypoint[1] * image_height)
                visible = keypoint[2] >= 0.5
                color = (255, 255, 0) if visible else (128, 128, 128)
                cv2.circle(canvas, (key_x, key_y), 4, color, -1)
                cv2.putText(
                    canvas,
                    str(point_index + 1),
                    (key_x + 4, key_y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        return canvas

    def decode_predictions(self, predictions) -> List[dict]:
        """Extract a small set of high-confidence detections."""
        detections = []
        for scale_index, prediction in enumerate(predictions):
            class_scores = torch.sigmoid(prediction['class'][0])
            box_values = torch.sigmoid(prediction['box'][0])
            keypoints = prediction['keypoints'][0].view(
                self.model.head.kpt_heads[scale_index].out_channels // 3,
                3,
                prediction['class'].shape[2],
                prediction['class'].shape[3],
            )
            keypoints = torch.sigmoid(keypoints)

            flat_scores = class_scores.reshape(-1)
            top_count = min(int(self.max_detections), flat_scores.numel())
            top_scores, top_indices = torch.topk(flat_scores, k=top_count)

            height = prediction['class'].shape[2]
            width = prediction['class'].shape[3]
            for score, flat_index in zip(top_scores.tolist(), top_indices.tolist()):
                if score < self.score_threshold:
                    continue
                cell_index = flat_index % (height * width)
                y_index = cell_index // width
                x_index = cell_index % width
                detections.append(
                    {
                        'score': score,
                        'box': box_values[:, y_index, x_index].cpu().tolist(),
                        'keypoints': keypoints[:, :, y_index, x_index].cpu().tolist(),
                    }
                )

        detections.sort(key=lambda item: item['score'], reverse=True)
        return detections[: int(self.max_detections)]

    def destroy_node(self) -> bool:
        """Close the visualization window before shutdown."""
        cv2.destroyWindow(self.window_name)
        return super().destroy_node()


def main(args: List[str] | None = None) -> None:
    """Run the Pepper-YOLO test node."""
    run_node(PepperYoloTestNode, args=args)
