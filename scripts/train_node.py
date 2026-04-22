"""ROS 2 training node for Pepper-YOLO."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import rclpy
import torch
from rclpy.parameter import Parameter
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .dataset import YoloKeypointDataset, yolo_keypoint_collate_fn
from .loss import PepperYoloLoss
from .node import PepperYoloNodeBase, ensure_default_params_file

DEFAULT_TENSORBOARD_LOG_DIR = (
    Path(__file__).resolve().parents[1] / 'runs' / 'pepper_yolo'
)


class PepperYoloTrainNode(PepperYoloNodeBase):
    """Prepare Pepper-YOLO for training workflows."""

    def __init__(self) -> None:
        super().__init__('pepper_yolo_train_node')
        self.declare_parameter('dataset_root', Parameter.Type.STRING)
        self.declare_parameter('images_subdir', Parameter.Type.STRING)
        self.declare_parameter('labels_subdir', Parameter.Type.STRING)
        self.declare_parameter('test_images_subdir', Parameter.Type.STRING)
        self.declare_parameter('test_labels_subdir', Parameter.Type.STRING)
        self.declare_parameter('learning_rate', Parameter.Type.DOUBLE)
        self.declare_parameter('checkpoint_path', Parameter.Type.STRING)
        self.declare_parameter('batch_size', Parameter.Type.INTEGER)
        self.declare_parameter('max_epochs', Parameter.Type.INTEGER)
        self.declare_parameter('tensorboard_log_dir', Parameter.Type.STRING)
        self.declare_parameter('log_step_metrics', Parameter.Type.BOOL)
        self.declare_parameter('log_detailed_epoch_metrics', Parameter.Type.BOOL)

        dataset_root = self.require_string_parameter('dataset_root')
        images_subdir = self.require_string_parameter('images_subdir')
        labels_subdir = self.require_string_parameter('labels_subdir')
        test_images_subdir = self.require_string_parameter('test_images_subdir')
        test_labels_subdir = self.require_string_parameter('test_labels_subdir')
        learning_rate = self.require_double_parameter('learning_rate')
        batch_size = self.require_integer_parameter('batch_size')
        max_epochs = self.require_integer_parameter('max_epochs')
        tensorboard_log_dir = self.require_string_parameter('tensorboard_log_dir')
        self.log_step_metrics_enabled = self.require_bool_parameter(
            'log_step_metrics'
        )
        self.log_detailed_epoch_metrics = self.require_bool_parameter(
            'log_detailed_epoch_metrics'
        )

        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=float(learning_rate),
            momentum=0.937,
            nesterov=True,
        )
        self.loss_fn = PepperYoloLoss(
            num_classes=self.model.head.num_classes,
            num_keypoints=self.model.head.num_keypoints,
            reg_max=self.model.head.reg_max,
            input_size=self.input_size,
        ).to(self.device)
        self.model.train()
        self.load_weights(required=False)
        self.dataset_root = dataset_root

        self.checkpoint_path = self.require_string_parameter('checkpoint_path')
        self.global_epoch = 0
        self.global_step = 0
        self.tensorboard_log_dir = self.resolve_tensorboard_log_dir(
            tensorboard_log_dir
        )
        self.writer = self.create_tensorboard_writer(log_dir=self.tensorboard_log_dir)
        dataset = YoloKeypointDataset(
            dataset_root=dataset_root,
            images_subdir=images_subdir,
            labels_subdir=labels_subdir,
        )
        self.train_loader = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=True,
            num_workers=0,
            collate_fn=yolo_keypoint_collate_fn,
        )
        test_dataset = YoloKeypointDataset(
            dataset_root=dataset_root,
            images_subdir=test_images_subdir,
            labels_subdir=test_labels_subdir,
        )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
            collate_fn=yolo_keypoint_collate_fn,
        )

        self.get_logger().info(
            'Pepper-YOLO train node ready. '
            f'optimizer=SGD(momentum=0.937), learning_rate={learning_rate}, '
            f'input_size={self.input_size}, '
            f'train_samples={len(dataset)}, test_samples={len(test_dataset)}.'
        )
        if self.writer is not None:
            self.get_logger().info(
                f'TensorBoard logging enabled at {self.tensorboard_log_dir}.'
            )

        self.run_dataset_train_epochs(int(max_epochs))
        self.get_logger().info('Startup training finished.')

    def create_tensorboard_writer(
        self,
        log_dir: Path,
    ) -> Optional[object]:
        """Create a TensorBoard writer when available."""
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            self.get_logger().warning(
                'TensorBoard is not installed, so scalar logging is disabled.'
            )
            return None

        log_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(log_dir))

    def resolve_tensorboard_log_dir(self, log_dir: str) -> Path:
        """Resolve TensorBoard logs to a stable package-local directory."""
        if log_dir == '':
            return DEFAULT_TENSORBOARD_LOG_DIR

        candidate = Path(log_dir).expanduser()
        if not candidate.is_absolute():
            candidate = Path(__file__).resolve().parents[1] / candidate
        return candidate

    def log_scalar(self, tag: str, value: float) -> None:
        """Log a scalar to TensorBoard when available."""
        if self.writer is not None:
            self.writer.add_scalar(tag, value, self.global_step)

    def run_dataset_train_epochs(self, max_epochs: int) -> None:
        """Run training for the requested number of epochs."""
        for epoch_index in range(1, max_epochs + 1):
            self.global_epoch = epoch_index
            progress_bar = tqdm(
                self.train_loader,
                total=len(self.train_loader),
                desc=f'Pepper-YOLO epoch {epoch_index}/{max_epochs}',
            )
            epoch_metrics = {
                'loss': 0.0,
                'box_loss': 0.0,
                'dfl_loss': 0.0,
                'class_loss': 0.0,
                'keypoint_loss': 0.0,
                'visibility_loss': 0.0,
            }

            for images, targets in progress_bar:
                images = images.to(self.device)
                outputs = self.model(images)
                loss, metrics = self.loss_fn(outputs['predictions'], targets)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.global_step += 1
                self.log_step_metrics(metrics)
                progress_bar.set_postfix(
                    loss=f'{loss.item():.4f}',
                    box=f'{metrics["box_loss"]:.4f}',
                    dfl=f'{metrics["dfl_loss"]:.4f}',
                    cls=f'{metrics["class_loss"]:.4f}',
                    kpt=f'{metrics["keypoint_loss"]:.4f}',
                    vis=f'{metrics["visibility_loss"]:.4f}',
                )

                for name in epoch_metrics:
                    epoch_metrics[name] += metrics[name]

            progress_bar.close()
            averaged_metrics = {
                name: value / len(self.train_loader)
                for name, value in epoch_metrics.items()
            }
            test_metrics = self.evaluate_dataset()
            self.log_epoch_metrics('train', averaged_metrics)
            self.log_epoch_metrics('test', test_metrics)
            self.get_logger().info(
                f'Epoch {epoch_index}/{max_epochs} finished. '
                f'train_loss={averaged_metrics["loss"]:.6f}, '
                f'train_box={averaged_metrics["box_loss"]:.6f}, '
                f'train_dfl={averaged_metrics["dfl_loss"]:.6f}, '
                f'train_cls={averaged_metrics["class_loss"]:.6f}, '
                f'train_kpt={averaged_metrics["keypoint_loss"]:.6f}, '
                f'train_vis={averaged_metrics["visibility_loss"]:.6f}, '
                f'test_loss={test_metrics["loss"]:.6f}, '
                f'test_box={test_metrics["box_loss"]:.6f}, '
                f'test_dfl={test_metrics["dfl_loss"]:.6f}, '
                f'test_cls={test_metrics["class_loss"]:.6f}, '
                f'test_kpt={test_metrics["keypoint_loss"]:.6f}, '
                f'test_vis={test_metrics["visibility_loss"]:.6f}'
            )

        self.save_checkpoint()

    def log_step_metrics(self, metrics) -> None:
        """Log the current training metrics to TensorBoard."""
        if not self.log_step_metrics_enabled:
            return
        for name, value in metrics.items():
            self.log_scalar(f'step/train/{name}', float(value))

    def evaluate_dataset(self):
        """Run one evaluation pass on the held-out test dataset."""
        self.model.eval()
        totals = {
            'loss': 0.0,
            'box_loss': 0.0,
            'dfl_loss': 0.0,
            'class_loss': 0.0,
            'keypoint_loss': 0.0,
            'visibility_loss': 0.0,
        }

        with torch.inference_mode():
            for images, targets in self.test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                _, metrics = self.loss_fn(outputs['predictions'], targets)
                for name in totals:
                    totals[name] += metrics[name]

        self.model.train()
        return {
            name: value / len(self.test_loader)
            for name, value in totals.items()
        }

    def log_epoch_metrics(self, split: str, metrics) -> None:
        """Log averaged epoch metrics to TensorBoard."""
        if self.writer is None:
            return

        self.writer.add_scalar(
            f'epoch/{split}/loss',
            float(metrics['loss']),
            self.global_epoch,
        )

        if not self.log_detailed_epoch_metrics:
            return

        for name, value in metrics.items():
            if name == 'loss':
                continue
            self.writer.add_scalar(
                f'epoch/{split}/{name}',
                float(value),
                self.global_epoch,
            )

    def save_checkpoint(self) -> None:
        """Save the current model state when a path is configured."""
        if not self.checkpoint_path:
            return

        checkpoint_path = Path(self.checkpoint_path)
        try:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': self.model.state_dict()}, checkpoint_path)
        except PermissionError as exc:
            raise PermissionError(
                f'Cannot write checkpoint to "{checkpoint_path}". '
                'Set checkpoint_path to a writable location in config/param.yaml.'
            ) from exc
        self.get_logger().info(f'Saved checkpoint to {checkpoint_path}.')

    def destroy_node(self) -> bool:
        """Flush logging resources before shutting down."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
        return super().destroy_node()


def main(args: List[str] | None = None) -> None:
    """Run the Pepper-YOLO training node."""
    runtime_args = ensure_default_params_file(args)
    rclpy.init(args=runtime_args)
    node = PepperYoloTrainNode()
    try:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
