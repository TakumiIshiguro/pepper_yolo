"""Shared ROS 2 node utilities for Pepper-YOLO."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Type

import cv2
import numpy as np
import rclpy
import torch
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from rcl_interfaces.msg import ParameterType
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

from .network import PepperYOLO, create_pepper_yolo
from .preprocess import MODEL_INPUT_SIZE, PepperPreprocessConfig, preprocess_rgb_image

MODEL_NUM_CLASSES = 1
MODEL_NUM_KEYPOINTS = 3


class PepperYoloNodeBase(Node):
    """Common functionality shared by training and test nodes."""

    def __init__(self, node_name: str) -> None:
        super().__init__(node_name)
        self.declare_parameter('image_topic', Parameter.Type.STRING)
        self.declare_parameter('weights_path', Parameter.Type.STRING)

        self.input_size = MODEL_INPUT_SIZE
        self.num_classes = MODEL_NUM_CLASSES
        self.num_keypoints = MODEL_NUM_KEYPOINTS
        self.reg_max = 16
        self.preprocess_config = PepperPreprocessConfig()
        self.device = self.resolve_device()
        self.model: PepperYOLO = create_pepper_yolo(
            num_classes=self.num_classes,
            num_keypoints=self.num_keypoints,
        ).to(self.device)
        self.reg_max = self.model.head.reg_max
        self.weights_path = self.optional_string_parameter('weights_path')
        self.get_logger().info(f'Using device: {self.device}.')

    def require_parameter_value(self, name: str):
        """Fetch a declared ROS parameter and ensure it was provided."""
        value = self.get_parameter(name).get_parameter_value()
        if value.type == ParameterType.PARAMETER_NOT_SET:
            raise ValueError(
                f'Required parameter "{name}" is not set. '
                'Provide it in config/param.yaml.'
            )
        return value

    def require_string_parameter(self, name: str) -> str:
        """Return a required string parameter."""
        value = self.require_parameter_value(name).string_value
        if value == '':
            raise ValueError(
                f'Required parameter "{name}" is empty. '
                'Set it in config/param.yaml.'
            )
        return value

    def optional_string_parameter(self, name: str) -> str:
        """Return a string parameter and allow an empty value."""
        return self.require_parameter_value(name).string_value

    def require_integer_parameter(self, name: str) -> int:
        """Return a required integer parameter."""
        return int(self.require_parameter_value(name).integer_value)

    def require_bool_parameter(self, name: str) -> bool:
        """Return a required boolean parameter."""
        return bool(self.require_parameter_value(name).bool_value)

    def require_double_parameter(self, name: str) -> float:
        """Return a required floating-point parameter."""
        return float(self.require_parameter_value(name).double_value)

    def resolve_device(self) -> torch.device:
        """Resolve the runtime device from the local torch environment."""
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def load_weights(self, required: bool = True) -> None:
        """Load a checkpoint when a path is configured."""
        if self.weights_path == '':
            if required:
                raise ValueError(
                    'Required parameter "weights_path" is empty. '
                    'Set it in config/param.yaml.'
                )
            self.get_logger().info(
                'weights_path is empty. Using random model initialization.'
            )
            return

        checkpoint_path = Path(self.weights_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f'weights_path "{checkpoint_path}" does not exist.'
            )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint.get('state_dict', checkpoint)
        self.model.load_state_dict(state_dict, strict=False)
        self.get_logger().info(f'Loaded weights from {checkpoint_path}.')

    def image_to_tensor(self, msg: Image) -> torch.Tensor:
        """Convert a sensor_msgs/Image into a normalized NCHW tensor."""
        image = self.image_to_numpy(msg)
        return self.rgb_image_to_tensor(image)

    def rgb_image_to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Convert an RGB numpy image into a normalized NCHW tensor."""
        image, _, _ = preprocess_rgb_image(
            image,
            self.preprocess_config,
        )
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0)
        return tensor.to(self.device)

    def image_to_numpy(self, msg: Image) -> np.ndarray:
        """Convert a sensor_msgs/Image into an RGB numpy image."""
        channels_by_encoding = {
            'rgb8': 3,
            'bgr8': 3,
            'mono8': 1,
        }
        encoding = msg.encoding.lower()
        array = np.frombuffer(msg.data, dtype=np.uint8)

        if encoding in ('yuv422_yuy2', 'yuv422', 'yuyv', 'yuy2'):
            image = array.reshape((msg.height, msg.width, 2))
            image = cv2.cvtColor(image, cv2.COLOR_YUV2RGB_YUY2)
        elif encoding in channels_by_encoding:
            channels = channels_by_encoding[encoding]
            image = array.reshape((msg.height, msg.width, channels))

            if encoding == 'bgr8':
                image = image[..., ::-1]
            if channels == 1:
                image = np.repeat(image, 3, axis=2)
        else:
            raise ValueError(f'Unsupported image encoding: {msg.encoding}')

        return image

    def render_predictions(
        self,
        rgb_image: np.ndarray,
        predictions,
        score_threshold: float,
        max_detections: int,
    ) -> np.ndarray:
        """Overlay decoded detections and keypoints on the input image."""
        canvas = rgb_image.copy()
        image_height, image_width = canvas.shape[:2]
        detections = self.decode_predictions(
            predictions,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )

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

    def decode_predictions(
        self,
        predictions,
        score_threshold: float,
        max_detections: int,
    ) -> List[dict]:
        """Extract a small set of high-confidence detections."""
        detections = []
        for prediction in predictions:
            class_scores = torch.sigmoid(prediction['class'][0])
            box_values = self.decode_box_tensor(prediction['box'])[0]
            keypoints = self.decode_keypoint_tensor(prediction['keypoints'])[0]

            class_scores = class_scores.permute(1, 2, 0)
            box_values = box_values.permute(1, 2, 0)
            keypoints = keypoints.permute(2, 3, 0, 1)
            flat_scores = class_scores.reshape(-1)
            top_count = min(int(max_detections) * 10, flat_scores.numel())
            top_scores, top_indices = torch.topk(flat_scores, k=top_count)

            height = class_scores.shape[0]
            width = class_scores.shape[1]
            class_count = class_scores.shape[2]
            for score, flat_index in zip(top_scores.tolist(), top_indices.tolist()):
                if score < score_threshold:
                    continue
                cell_index = flat_index // class_count
                y_index = cell_index // width
                x_index = cell_index % width
                detections.append(
                    {
                        'score': score,
                        'box': box_values[y_index, x_index].cpu().tolist(),
                        'keypoints': keypoints[y_index, x_index].cpu().tolist(),
                    }
                )

        detections = self.non_max_suppression(detections, iou_threshold=0.5)
        return detections[: int(max_detections)]

    def decode_box_tensor(self, raw_box: torch.Tensor) -> torch.Tensor:
        """Decode YOLOv8-style DFL box predictions into normalized xywh boxes."""
        batch_size, _, height, width = raw_box.shape
        device = raw_box.device
        stride = self.input_size / float(width)
        anchor_points, _ = self.make_anchor_points(height, width, stride, device, raw_box.dtype)
        distribution = raw_box.view(batch_size, 4, self.reg_max, height, width)
        distribution = distribution.permute(0, 3, 4, 1, 2).reshape(batch_size, height * width, 4, self.reg_max)
        probabilities = distribution.softmax(dim=-1)
        bins = torch.arange(self.reg_max, device=device, dtype=raw_box.dtype)
        distances = (probabilities * bins).sum(dim=-1) * stride

        left = anchor_points[:, 0].view(1, -1) - distances[:, :, 0]
        top = anchor_points[:, 1].view(1, -1) - distances[:, :, 1]
        right = anchor_points[:, 0].view(1, -1) + distances[:, :, 2]
        bottom = anchor_points[:, 1].view(1, -1) + distances[:, :, 3]
        xyxy = torch.stack((left, top, right, bottom), dim=-1).clamp(0.0, float(self.input_size))
        xywh = xyxy_to_xywh(xyxy / float(self.input_size))
        return xywh.view(batch_size, height, width, 4).permute(0, 3, 1, 2)

    def decode_keypoint_tensor(self, raw_keypoints: torch.Tensor) -> torch.Tensor:
        """Decode YOLOv8-style keypoint offsets into normalized coordinates."""
        batch_size, _, height, width = raw_keypoints.shape
        device = raw_keypoints.device
        stride = self.input_size / float(width)
        _, anchor_points_cell = self.make_anchor_points(height, width, stride, device, raw_keypoints.dtype)
        keypoints = raw_keypoints.view(batch_size, self.num_keypoints, 3, height, width)
        keypoints = keypoints.permute(0, 3, 4, 1, 2).reshape(batch_size, height * width, self.num_keypoints, 3)
        xy = (
            keypoints[..., :2] * 2.0
            + anchor_points_cell.view(1, height * width, 1, 2)
            - 0.5
        ) * stride
        visibility = torch.sigmoid(keypoints[..., 2:3])
        decoded = torch.cat((xy / float(self.input_size), visibility), dim=-1).clamp(0.0, 1.0)
        return decoded.view(batch_size, height, width, self.num_keypoints, 3).permute(0, 3, 4, 1, 2)

    def make_anchor_points(
        self,
        height: int,
        width: int,
        stride: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create pixel-space and grid-space anchor points for one feature map."""
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing='ij',
        )
        anchor_points_cell = torch.stack((grid_x + 0.5, grid_y + 0.5), dim=-1).view(-1, 2)
        anchor_points = anchor_points_cell * stride
        return anchor_points, anchor_points_cell

    def non_max_suppression(
        self,
        detections: List[dict],
        iou_threshold: float,
    ) -> List[dict]:
        """Apply a simple class-agnostic NMS to decoded detections."""
        kept = []
        for detection in sorted(detections, key=lambda item: item['score'], reverse=True):
            current_box = xywh_list_to_xyxy_tensor(detection['box'])
            should_keep = True
            for kept_detection in kept:
                kept_box = xywh_list_to_xyxy_tensor(kept_detection['box'])
                if single_box_iou(current_box, kept_box) > iou_threshold:
                    should_keep = False
                    break
            if should_keep:
                kept.append(detection)
        return kept

    def prediction_shapes(self, predictions: List[Dict[str, torch.Tensor]]) -> str:
        """Summarize head output tensor shapes for logging."""
        parts = []
        for index, prediction in enumerate(predictions):
            box_shape = tuple(prediction['box'].shape)
            cls_shape = tuple(prediction['class'].shape)
            keypoint_shape = tuple(prediction['keypoints'].shape)
            parts.append(
                f'scale{index}: box={box_shape}, class={cls_shape}, '
                f'keypoints={keypoint_shape}'
            )
        return '; '.join(parts)


def run_node(
    node_factory: Type[Node],
    args: List[str] | None = None,
) -> None:
    """Create and spin a ROS 2 node."""
    runtime_args = ensure_default_params_file(args)
    rclpy.init(args=runtime_args)
    node = node_factory()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def ensure_default_params_file(args: List[str] | None) -> List[str]:
    """Attach the installed param.yaml when the user did not pass one."""
    runtime_args = list(sys.argv[1:] if args is None else args)
    if '--params-file' in runtime_args:
        return runtime_args

    params_path = default_params_file()
    return runtime_args + ['--ros-args', '--params-file', str(params_path)]


def default_params_file() -> Path:
    """Locate the package param.yaml from install space or source tree."""
    try:
        share_dir = Path(get_package_share_directory('pepper_yolo'))
        params_path = share_dir / 'config' / 'param.yaml'
        if params_path.is_file():
            return params_path
    except PackageNotFoundError:
        pass

    params_path = Path(__file__).resolve().parents[1] / 'config' / 'param.yaml'
    if params_path.is_file():
        return params_path

    raise FileNotFoundError(
        'pepper_yolo config/param.yaml was not found in install space or source tree.'
    )


def xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert xyxy boxes to xywh format."""
    center = (boxes[..., :2] + boxes[..., 2:]) * 0.5
    size = boxes[..., 2:] - boxes[..., :2]
    return torch.cat((center, size), dim=-1)


def xywh_list_to_xyxy_tensor(box: List[float]) -> torch.Tensor:
    """Convert one xywh list to a tensor in xyxy format."""
    cx, cy, width, height = box
    return torch.tensor(
        [
            cx - width * 0.5,
            cy - height * 0.5,
            cx + width * 0.5,
            cy + height * 0.5,
        ],
        dtype=torch.float32,
    )


def single_box_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    """Compute IoU between two xyxy boxes."""
    top_left = torch.maximum(box_a[:2], box_b[:2])
    bottom_right = torch.minimum(box_a[2:], box_b[2:])
    inter_wh = (bottom_right - top_left).clamp(min=0.0)
    inter_area = float(inter_wh[0] * inter_wh[1])
    area_a = float((box_a[2] - box_a[0]).clamp(min=0.0) * (box_a[3] - box_a[1]).clamp(min=0.0))
    area_b = float((box_b[2] - box_b[0]).clamp(min=0.0) * (box_b[3] - box_b[1]).clamp(min=0.0))
    union = area_a + area_b - inter_area + 1e-7
    return inter_area / union
