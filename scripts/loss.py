"""YOLOv8-Pose-like loss for Pepper-YOLO."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as functional
from torch import nn


class PepperYoloLoss(nn.Module):
    """Detection and pose loss that follows the YOLOv8-Pose training style."""

    def __init__(
        self,
        num_classes: int,
        num_keypoints: int,
        reg_max: int = 16,
        input_size: int = 640,
        topk_assign: int = 5,
        box_weight: float = 7.5,
        dfl_weight: float = 1.5,
        class_weight: float = 0.25,
        keypoint_weight: float = 10.0,
        visibility_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.reg_max = reg_max
        self.input_size = float(input_size)
        self.topk_assign = topk_assign
        self.box_weight = box_weight
        self.dfl_weight = dfl_weight
        self.class_weight = class_weight
        self.keypoint_weight = keypoint_weight
        self.visibility_weight = visibility_weight

    def forward(
        self,
        predictions: List[Dict[str, torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute a YOLOv8-style detection and pose loss."""
        device = predictions[0]['box'].device
        raw_box, raw_cls, raw_kpt, anchor_points, anchor_points_cell, strides = (
            self.flatten_predictions(predictions)
        )
        decoded_xyxy = self.decode_boxes_xyxy(raw_box, anchor_points, strides)
        decoded_keypoints = self.decode_keypoints(
            raw_kpt,
            anchor_points_cell,
            strides,
        )

        class_target, box_target, keypoint_target, foreground_mask = self.assign_targets(
            targets,
            anchor_points,
            strides,
            device,
        )

        class_loss = functional.binary_cross_entropy_with_logits(
            raw_cls,
            class_target,
            reduction='mean',
        )

        box_loss = torch.zeros((), dtype=torch.float32, device=device)
        dfl_loss = torch.zeros((), dtype=torch.float32, device=device)
        keypoint_loss = torch.zeros((), dtype=torch.float32, device=device)
        visibility_loss = torch.zeros((), dtype=torch.float32, device=device)

        if foreground_mask.any():
            expanded_anchor_points = anchor_points.unsqueeze(0).expand(
                foreground_mask.shape[0],
                -1,
                -1,
            )
            expanded_strides = strides.unsqueeze(0).expand(
                foreground_mask.shape[0],
                -1,
                -1,
            )
            predicted_boxes = decoded_xyxy[foreground_mask]
            target_boxes = box_target[foreground_mask]
            box_loss = (1.0 - bbox_iou_xyxy(predicted_boxes, target_boxes)).mean()

            target_distances = bbox2dist(
                expanded_anchor_points[foreground_mask],
                target_boxes,
                expanded_strides[foreground_mask],
                self.reg_max,
            )
            box_distribution = raw_box.view(
                raw_box.shape[0],
                raw_box.shape[1],
                4,
                self.reg_max,
            )[foreground_mask]
            dfl_loss = distribution_focal_loss(box_distribution, target_distances)

            predicted_keypoints = decoded_keypoints[foreground_mask]
            target_keypoints = keypoint_target[foreground_mask]
            visible_mask = target_keypoints[:, :, 2] > 0.0
            if visible_mask.any():
                keypoint_loss = functional.smooth_l1_loss(
                    predicted_keypoints[:, :, :2][visible_mask],
                    target_keypoints[:, :, :2][visible_mask],
                )

            visibility_loss = functional.binary_cross_entropy(
                predicted_keypoints[:, :, 2],
                (target_keypoints[:, :, 2] > 0.0).float(),
                reduction='mean',
            )

        total_loss = (
            self.box_weight * box_loss
            + self.dfl_weight * dfl_loss
            + self.class_weight * class_loss
            + self.keypoint_weight * keypoint_loss
            + self.visibility_weight * visibility_loss
        )
        metrics = {
            'loss': float(total_loss.item()),
            'box_loss': float((self.box_weight * box_loss).item()),
            'dfl_loss': float((self.dfl_weight * dfl_loss).item()),
            'class_loss': float((self.class_weight * class_loss).item()),
            'keypoint_loss': float((self.keypoint_weight * keypoint_loss).item()),
            'visibility_loss': float((self.visibility_weight * visibility_loss).item()),
        }
        return total_loss, metrics

    def flatten_predictions(
        self,
        predictions: List[Dict[str, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flatten multi-scale predictions into one anchor dimension."""
        box_parts = []
        cls_parts = []
        kpt_parts = []
        anchor_parts = []
        anchor_cell_parts = []
        stride_parts = []

        for prediction in predictions:
            raw_box = prediction['box']
            raw_cls = prediction['class']
            raw_kpt = prediction['keypoints']
            batch_size, _, height, width = raw_box.shape
            stride_value = self.input_size / float(width)
            anchor_points, anchor_points_cell = make_anchor_points(
                height=height,
                width=width,
                stride=stride_value,
                device=raw_box.device,
                dtype=raw_box.dtype,
            )
            anchor_count = height * width

            box_parts.append(raw_box.permute(0, 2, 3, 1).reshape(batch_size, anchor_count, -1))
            cls_parts.append(raw_cls.permute(0, 2, 3, 1).reshape(batch_size, anchor_count, -1))
            kpt_parts.append(
                raw_kpt.permute(0, 2, 3, 1).reshape(
                    batch_size,
                    anchor_count,
                    self.num_keypoints * 3,
                )
            )
            anchor_parts.append(anchor_points)
            anchor_cell_parts.append(anchor_points_cell)
            stride_parts.append(
                torch.full(
                    (anchor_count, 1),
                    stride_value,
                    device=raw_box.device,
                    dtype=raw_box.dtype,
                )
            )

        return (
            torch.cat(box_parts, dim=1),
            torch.cat(cls_parts, dim=1),
            torch.cat(kpt_parts, dim=1),
            torch.cat(anchor_parts, dim=0),
            torch.cat(anchor_cell_parts, dim=0),
            torch.cat(stride_parts, dim=0),
        )

    def decode_boxes_xyxy(
        self,
        raw_box: torch.Tensor,
        anchor_points: torch.Tensor,
        strides: torch.Tensor,
    ) -> torch.Tensor:
        """Decode DFL box distributions into normalized xyxy boxes."""
        batch_size, anchor_count, _ = raw_box.shape
        distribution = raw_box.view(batch_size, anchor_count, 4, self.reg_max)
        probabilities = distribution.softmax(dim=-1)
        bins = torch.arange(
            self.reg_max,
            device=raw_box.device,
            dtype=raw_box.dtype,
        )
        distances = (probabilities * bins).sum(dim=-1) * strides.unsqueeze(0)

        left = anchor_points[:, 0].unsqueeze(0) - distances[:, :, 0]
        top = anchor_points[:, 1].unsqueeze(0) - distances[:, :, 1]
        right = anchor_points[:, 0].unsqueeze(0) + distances[:, :, 2]
        bottom = anchor_points[:, 1].unsqueeze(0) + distances[:, :, 3]
        xyxy = torch.stack((left, top, right, bottom), dim=-1)
        return xyxy.clamp(0.0, self.input_size) / self.input_size

    def decode_keypoints(
        self,
        raw_keypoints: torch.Tensor,
        anchor_points_cell: torch.Tensor,
        strides: torch.Tensor,
    ) -> torch.Tensor:
        """Decode YOLOv8-style keypoint offsets into normalized coordinates."""
        batch_size, anchor_count, _ = raw_keypoints.shape
        keypoints = raw_keypoints.view(batch_size, anchor_count, self.num_keypoints, 3)
        xy = (
            keypoints[..., :2] * 2.0
            + anchor_points_cell.view(1, anchor_count, 1, 2)
            - 0.5
        ) * strides.view(1, anchor_count, 1, 1)
        visibility = torch.sigmoid(keypoints[..., 2:3])
        decoded = torch.cat((xy / self.input_size, visibility), dim=-1)
        return decoded.clamp(0.0, 1.0)

    def assign_targets(
        self,
        targets: List[Dict[str, torch.Tensor]],
        anchor_points: torch.Tensor,
        strides: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign a small set of anchor points to each GT box."""
        batch_size = len(targets)
        anchor_count = anchor_points.shape[0]
        class_target = torch.zeros(
            (batch_size, anchor_count, self.num_classes),
            dtype=torch.float32,
            device=device,
        )
        box_target = torch.zeros(
            (batch_size, anchor_count, 4),
            dtype=torch.float32,
            device=device,
        )
        keypoint_target = torch.zeros(
            (batch_size, anchor_count, self.num_keypoints, 3),
            dtype=torch.float32,
            device=device,
        )
        foreground_mask = torch.zeros(
            (batch_size, anchor_count),
            dtype=torch.bool,
            device=device,
        )

        anchor_points_normalized = anchor_points / self.input_size

        for batch_index, target in enumerate(targets):
            classes = target['classes'].to(device)
            boxes = target['boxes'].to(device)
            keypoints = target['keypoints'].to(device)
            if boxes.numel() == 0:
                continue

            gt_xyxy = xywh_to_xyxy(boxes)
            gt_centers = boxes[:, :2]

            for object_index in range(boxes.shape[0]):
                class_index = int(classes[object_index].item())
                if not 0 <= class_index < self.num_classes:
                    continue

                gt_box = gt_xyxy[object_index]
                anchor_x = anchor_points_normalized[:, 0]
                anchor_y = anchor_points_normalized[:, 1]
                inside = (
                    (anchor_x >= gt_box[0])
                    & (anchor_x <= gt_box[2])
                    & (anchor_y >= gt_box[1])
                    & (anchor_y <= gt_box[3])
                )
                if inside.any():
                    candidate_indices = torch.nonzero(inside, as_tuple=False).squeeze(1)
                else:
                    candidate_indices = torch.arange(anchor_count, device=device)

                center_distances = ((anchor_points_normalized[candidate_indices] - gt_centers[object_index]) ** 2).sum(dim=1)
                topk = min(self.topk_assign, candidate_indices.numel())
                selected = candidate_indices[center_distances.topk(topk, largest=False).indices]

                class_target[batch_index, selected, class_index] = 1.0
                box_target[batch_index, selected] = gt_box
                keypoint_target[batch_index, selected] = keypoints[object_index]
                foreground_mask[batch_index, selected] = True

        return class_target, box_target, keypoint_target, foreground_mask


def make_anchor_points(
    height: int,
    width: int,
    stride: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create pixel-space anchor points and their grid-space counterparts."""
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing='ij',
    )
    anchor_points_cell = torch.stack((grid_x + 0.5, grid_y + 0.5), dim=-1).view(-1, 2)
    anchor_points = anchor_points_cell * stride
    return anchor_points, anchor_points_cell


def bbox2dist(
    anchor_points: torch.Tensor,
    target_boxes: torch.Tensor,
    strides: torch.Tensor,
    reg_max: int,
) -> torch.Tensor:
    """Convert GT boxes to left/top/right/bottom distances in grid units."""
    boxes = target_boxes * strides.new_tensor(640.0)
    left = (anchor_points[:, 0] - boxes[:, 0]) / strides[:, 0]
    top = (anchor_points[:, 1] - boxes[:, 1]) / strides[:, 0]
    right = (boxes[:, 2] - anchor_points[:, 0]) / strides[:, 0]
    bottom = (boxes[:, 3] - anchor_points[:, 1]) / strides[:, 0]
    distances = torch.stack((left, top, right, bottom), dim=-1)
    return distances.clamp(0.0, reg_max - 1.01)


def distribution_focal_loss(
    pred_distribution: torch.Tensor,
    target_distance: torch.Tensor,
) -> torch.Tensor:
    """Compute DFL on the predicted box distributions."""
    left_bin = target_distance.floor().long()
    right_bin = (left_bin + 1).clamp(max=pred_distribution.shape[-1] - 1)
    weight_right = target_distance - left_bin.float()
    weight_left = 1.0 - weight_right

    pred = pred_distribution.reshape(-1, pred_distribution.shape[-1])
    left_loss = functional.cross_entropy(pred, left_bin.reshape(-1), reduction='none')
    right_loss = functional.cross_entropy(pred, right_bin.reshape(-1), reduction='none')
    loss = left_loss * weight_left.reshape(-1) + right_loss * weight_right.reshape(-1)
    return loss.mean()


def bbox_iou_xyxy(predicted_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """Compute CIoU between xyxy boxes normalized to the image size."""
    intersection_top_left = torch.maximum(predicted_boxes[:, :2], target_boxes[:, :2])
    intersection_bottom_right = torch.minimum(predicted_boxes[:, 2:], target_boxes[:, 2:])
    intersection_wh = (intersection_bottom_right - intersection_top_left).clamp(min=0.0)
    intersection_area = intersection_wh[:, 0] * intersection_wh[:, 1]

    predicted_area = (
        (predicted_boxes[:, 2] - predicted_boxes[:, 0]).clamp(min=0.0)
        * (predicted_boxes[:, 3] - predicted_boxes[:, 1]).clamp(min=0.0)
    )
    target_area = (
        (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0.0)
        * (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0.0)
    )
    union_area = predicted_area + target_area - intersection_area + 1e-7
    iou = intersection_area / union_area

    predicted_center = (predicted_boxes[:, :2] + predicted_boxes[:, 2:]) * 0.5
    target_center = (target_boxes[:, :2] + target_boxes[:, 2:]) * 0.5
    center_distance = ((predicted_center - target_center) ** 2).sum(dim=1)

    enclose_top_left = torch.minimum(predicted_boxes[:, :2], target_boxes[:, :2])
    enclose_bottom_right = torch.maximum(predicted_boxes[:, 2:], target_boxes[:, 2:])
    enclose_wh = (enclose_bottom_right - enclose_top_left).clamp(min=0.0)
    enclose_diagonal = (enclose_wh ** 2).sum(dim=1) + 1e-7

    predicted_wh = (predicted_boxes[:, 2:] - predicted_boxes[:, :2]).clamp(min=1e-7)
    target_wh = (target_boxes[:, 2:] - target_boxes[:, :2]).clamp(min=1e-7)
    angle_term = (
        torch.atan(target_wh[:, 0] / target_wh[:, 1])
        - torch.atan(predicted_wh[:, 0] / predicted_wh[:, 1])
    ) ** 2
    v = (4.0 / (torch.pi ** 2)) * angle_term
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + 1e-7)

    return iou - (center_distance / enclose_diagonal) - alpha * v


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert xywh boxes to xyxy format."""
    half_size = boxes[:, 2:4] * 0.5
    top_left = boxes[:, :2] - half_size
    bottom_right = boxes[:, :2] + half_size
    return torch.cat((top_left, bottom_right), dim=1)
