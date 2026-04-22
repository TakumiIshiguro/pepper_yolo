"""Dataset utilities for Pepper-YOLO image and label loading."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import torch
from torch.utils.data import Dataset

from .preprocess import (
    PepperPreprocessConfig,
    preprocess_rgb_image,
    rgb_image_to_tensor,
)

MODEL_NUM_KEYPOINTS = 3


class YoloKeypointDataset(Dataset):
    """Read image-label pairs stored in YOLO keypoint text format."""

    def __init__(
        self,
        dataset_root: str,
        images_subdir: str,
        labels_subdir: str,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.images_dir = self.dataset_root / images_subdir
        self.labels_dir = self.dataset_root / labels_subdir
        self.num_keypoints = MODEL_NUM_KEYPOINTS
        self.preprocess_config = PepperPreprocessConfig()
        self.samples = self._discover_samples()

    def _discover_samples(self) -> List[Tuple[Path, Path]]:
        """Collect matching image and label files."""
        if not self.labels_dir.is_dir():
            raise FileNotFoundError(f'Label directory not found: {self.labels_dir}')
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f'Image directory not found: {self.images_dir}')

        samples = []
        for label_path in sorted(self.labels_dir.rglob('*.txt')):
            relative_path = label_path.relative_to(self.labels_dir).with_suffix('')
            image_path = self.images_dir / relative_path.with_suffix('.png')
            if not image_path.is_file():
                raise FileNotFoundError(
                    f'Expected PNG image for {relative_path}: {image_path}'
                )
            samples.append((image_path, label_path))

        if not samples:
            raise FileNotFoundError(
                f'No YOLO label files were found under {self.labels_dir}'
            )
        return samples

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Load one image and its structured YOLO keypoint targets."""
        image_path, label_path = self.samples[index]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Failed to read image: {image_path}')

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError(
                f'Image has an invalid size ({width}x{height}): {image_path}'
            )

        classes, boxes, keypoints = self._load_label(label_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image, boxes, keypoints = preprocess_rgb_image(
            image,
            self.preprocess_config,
            boxes=boxes,
            keypoints=keypoints,
        )
        image_tensor = rgb_image_to_tensor(image)
        target = {
            'classes': classes,
            'boxes': boxes,
            'keypoints': keypoints,
            'image_path': str(image_path),
        }
        return image_tensor, target

    def _load_label(
        self,
        label_path: Path,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parse one YOLO keypoint label file."""
        rows = []
        with label_path.open('r', encoding='utf-8') as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    rows.append([float(value) for value in stripped.split()])

        if not rows:
            return (
                torch.zeros((0,), dtype=torch.long),
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0, self.num_keypoints, 3), dtype=torch.float32),
            )

        annotations = torch.tensor(rows, dtype=torch.float32)
        expected_columns = 5 + self.num_keypoints * 3
        if annotations.shape[1] != expected_columns:
            raise ValueError(
                f'Expected {expected_columns} columns in {label_path}, '
                f'but got {annotations.shape[1]}.'
            )

        classes = annotations[:, 0].to(dtype=torch.long)
        boxes = annotations[:, 1:5]
        keypoints = annotations[:, 5:].reshape(-1, self.num_keypoints, 3)
        return classes, boxes, keypoints


def yolo_keypoint_collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]
) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
    """Collate images into a batch while keeping variable-length targets."""
    images, targets = zip(*batch)
    return torch.stack(list(images), dim=0), list(targets)
