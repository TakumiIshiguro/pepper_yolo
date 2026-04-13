"""Loss functions for Pepper-YOLO training."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as functional
from torch import nn


class PepperYoloLoss(nn.Module):
    """Detection and keypoint loss for the current Pepper-YOLO head."""

    def __init__(
        self,
        num_classes: int,
        num_keypoints: int,
        box_weight: float = 5.0,
        class_weight: float = 1.0,
        keypoint_weight: float = 2.0,
        visibility_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.box_weight = box_weight
        self.class_weight = class_weight
        self.keypoint_weight = keypoint_weight
        self.visibility_weight = visibility_weight

    def forward(
        self,
        predictions: List[Dict[str, torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the total loss and scalar metrics."""
        device = predictions[0]['box'].device
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        box_loss_total = torch.zeros((), dtype=torch.float32, device=device)
        class_loss_total = torch.zeros((), dtype=torch.float32, device=device)
        keypoint_loss_total = torch.zeros((), dtype=torch.float32, device=device)
        visibility_loss_total = torch.zeros((), dtype=torch.float32, device=device)

        for scale_index, prediction in enumerate(predictions):
            height = prediction['box'].shape[2]
            width = prediction['box'].shape[3]
            scale_targets = self.build_scale_targets(
                targets=targets,
                scale_index=scale_index,
                height=height,
                width=width,
                device=device,
            )

            class_logits = prediction['class']
            box_prediction = torch.sigmoid(prediction['box'])
            keypoint_prediction = prediction['keypoints'].view(
                keypoint_prediction_shape(class_logits, self.num_keypoints)
            )

            class_loss = functional.binary_cross_entropy_with_logits(
                class_logits,
                scale_targets['class_target'],
            )

            positive_mask = scale_targets['box_mask'].expand_as(box_prediction) > 0
            if positive_mask.any():
                box_loss = functional.smooth_l1_loss(
                    box_prediction[positive_mask],
                    scale_targets['box_target'][positive_mask],
                )
            else:
                box_loss = torch.zeros((), dtype=torch.float32, device=device)

            keypoint_xy_prediction = torch.sigmoid(keypoint_prediction[:, :, :2, :, :])
            keypoint_visibility_prediction = keypoint_prediction[:, :, 2, :, :]

            keypoint_xy_mask = (
                scale_targets['keypoint_mask']
                .unsqueeze(2)
                .expand_as(keypoint_xy_prediction)
                > 0
            )
            if keypoint_xy_mask.any():
                keypoint_loss = functional.smooth_l1_loss(
                    keypoint_xy_prediction[keypoint_xy_mask],
                    scale_targets['keypoint_target'][keypoint_xy_mask],
                )
            else:
                keypoint_loss = torch.zeros((), dtype=torch.float32, device=device)

            visibility_mask = scale_targets['box_mask'].expand_as(
                keypoint_visibility_prediction
            ) > 0
            if visibility_mask.any():
                visibility_loss = functional.mse_loss(
                    torch.sigmoid(keypoint_visibility_prediction[visibility_mask]),
                    scale_targets['visibility_target'][visibility_mask],
                )
            else:
                visibility_loss = torch.zeros((), dtype=torch.float32, device=device)

            weighted_box_loss = self.box_weight * box_loss
            weighted_class_loss = self.class_weight * class_loss
            weighted_keypoint_loss = self.keypoint_weight * keypoint_loss
            weighted_visibility_loss = self.visibility_weight * visibility_loss

            total_loss = (
                total_loss
                + weighted_box_loss
                + weighted_class_loss
                + weighted_keypoint_loss
                + weighted_visibility_loss
            )
            box_loss_total = box_loss_total + weighted_box_loss
            class_loss_total = class_loss_total + weighted_class_loss
            keypoint_loss_total = keypoint_loss_total + weighted_keypoint_loss
            visibility_loss_total = (
                visibility_loss_total + weighted_visibility_loss
            )

        metrics = {
            'loss': float(total_loss.item()),
            'box_loss': float(box_loss_total.item()),
            'class_loss': float(class_loss_total.item()),
            'keypoint_loss': float(keypoint_loss_total.item()),
            'visibility_loss': float(visibility_loss_total.item()),
        }
        return total_loss, metrics

    def build_scale_targets(
        self,
        targets: List[Dict[str, torch.Tensor]],
        scale_index: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Create dense training targets for one feature-map scale."""
        batch_size = len(targets)
        class_target = torch.zeros(
            (batch_size, self.num_classes, height, width),
            dtype=torch.float32,
            device=device,
        )
        box_target = torch.zeros(
            (batch_size, 4, height, width),
            dtype=torch.float32,
            device=device,
        )
        box_mask = torch.zeros(
            (batch_size, 1, height, width),
            dtype=torch.float32,
            device=device,
        )
        keypoint_target = torch.zeros(
            (batch_size, self.num_keypoints, 2, height, width),
            dtype=torch.float32,
            device=device,
        )
        keypoint_mask = torch.zeros(
            (batch_size, self.num_keypoints, height, width),
            dtype=torch.float32,
            device=device,
        )
        visibility_target = torch.zeros(
            (batch_size, self.num_keypoints, height, width),
            dtype=torch.float32,
            device=device,
        )

        for batch_index, target in enumerate(targets):
            classes = target['classes']
            boxes = target['boxes']
            keypoints = target['keypoints']

            for object_index in range(boxes.shape[0]):
                box = boxes[object_index]
                if self.select_scale(box) != scale_index:
                    continue

                center_x = min(int(box[0].item() * width), width - 1)
                center_y = min(int(box[1].item() * height), height - 1)
                class_index = int(classes[object_index].item())
                if not 0 <= class_index < self.num_classes:
                    continue

                class_target[batch_index, class_index, center_y, center_x] = 1.0
                box_target[batch_index, :, center_y, center_x] = box.to(device)
                box_mask[batch_index, 0, center_y, center_x] = 1.0

                for keypoint_index in range(self.num_keypoints):
                    keypoint = keypoints[object_index, keypoint_index]
                    keypoint_target[
                        batch_index,
                        keypoint_index,
                        :,
                        center_y,
                        center_x,
                    ] = keypoint[:2].to(device)
                    visibility = float(keypoint[2].item())
                    visibility_target[
                        batch_index,
                        keypoint_index,
                        center_y,
                        center_x,
                    ] = visibility / 2.0
                    if visibility > 0.0:
                        keypoint_mask[
                            batch_index,
                            keypoint_index,
                            center_y,
                            center_x,
                        ] = 1.0

        return {
            'class_target': class_target,
            'box_target': box_target,
            'box_mask': box_mask,
            'keypoint_target': keypoint_target,
            'keypoint_mask': keypoint_mask,
            'visibility_target': visibility_target,
        }

    @staticmethod
    def select_scale(box: torch.Tensor) -> int:
        """Assign a target to one of the three output scales."""
        size = float(torch.max(box[2:4]).item())
        if size < 0.12:
            return 0
        if size < 0.24:
            return 1
        return 2


def keypoint_prediction_shape(
    class_logits: torch.Tensor,
    num_keypoints: int,
) -> Tuple[int, int, int, int, int]:
    """Reshape helper for keypoint predictions."""
    batch_size = class_logits.shape[0]
    height = class_logits.shape[2]
    width = class_logits.shape[3]
    return (batch_size, num_keypoints, 3, height, width)
