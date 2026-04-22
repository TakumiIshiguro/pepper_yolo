"""Pepper-YOLO network definition inspired by Huang et al. (2024)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as functional
from torch import Tensor, nn


class ConvBNAct(nn.Module):
    """Convolution, batch norm, and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True) if activation else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block."""
        return self.act(self.norm(self.conv(x)))


class StemBlock(nn.Module):
    """Two-stage stem that downsamples to the P1 resolution used in the paper."""

    def __init__(self, in_channels: int = 3, out_channels: int = 64) -> None:
        super().__init__()
        hidden = max(out_channels // 2, 1)
        self.block = nn.Sequential(
            ConvBNAct(in_channels, hidden, kernel_size=3, stride=2),
            ConvBNAct(hidden, out_channels, kernel_size=3, stride=2),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Project the image to the 1/4-resolution P1 stage."""
        return self.block(x)


class Bottleneck(nn.Module):
    """Simple bottleneck block used inside C2f-like modules."""

    def __init__(self, channels: int, expansion: float = 0.5) -> None:
        super().__init__()
        hidden = max(int(channels * expansion), 1)
        self.block = nn.Sequential(
            ConvBNAct(channels, hidden, kernel_size=1),
            ConvBNAct(hidden, channels, kernel_size=3),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual bottleneck."""
        return x + self.block(x)


class C2f(nn.Module):
    """Lightweight C2f block similar to the YOLOv8 family."""

    def __init__(self, channels: int, repeats: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Bottleneck(channels) for _ in range(repeats))

    def forward(self, x: Tensor) -> Tensor:
        """Accumulate residual refinements."""
        for block in self.blocks:
            x = block(x)
        return x


class FusionBlock(nn.Module):
    """Fuse same-scale and cross-scale features with additive blending."""

    def __init__(self, channels: int, skip_channels: int) -> None:
        super().__init__()
        self.skip_projection = ConvBNAct(skip_channels, channels, kernel_size=1)
        self.post = ConvBNAct(channels, channels, kernel_size=3)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        """Resize skip features and fuse them with the main stream."""
        skip = functional.interpolate(
            skip,
            size=x.shape[-2:],
            mode='nearest',
        )
        return self.post(x + self.skip_projection(skip))


class RepConv(nn.Module):
    """Simplified re-parameterizable convolution block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.branch3 = ConvBNAct(in_channels, out_channels, kernel_size=3)
        self.branch1 = ConvBNAct(in_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Sum 3x3 and 1x1 branches before activation."""
        return self.branch3(x) + self.branch1(x)


class RepNCSP(nn.Module):
    """Compact CSP-style block built from RepConv layers."""

    def __init__(self, channels: int, repeats: int = 2) -> None:
        super().__init__()
        hidden = max(channels // 2, 1)
        self.left = ConvBNAct(channels, hidden, kernel_size=1)
        self.right = ConvBNAct(channels, hidden, kernel_size=1)
        self.blocks = nn.Sequential(*(RepConv(hidden, hidden) for _ in range(repeats)))
        self.merge = ConvBNAct(hidden * 2, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Run split-transform-merge fusion."""
        left = self.blocks(self.left(x))
        right = self.right(x)
        return self.merge(torch.cat((left, right), dim=1))


class RepNCSPELAN4(nn.Module):
    """RepNCSPELAN4 module used in the neck."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        hidden = max(out_channels // 2, 1)
        self.reduce = ConvBNAct(in_channels, out_channels, kernel_size=1)
        self.path1 = RepNCSP(out_channels)
        self.path2 = RepNCSP(out_channels)
        self.path3 = ConvBNAct(out_channels, hidden, kernel_size=3)
        self.path4 = ConvBNAct(hidden, hidden, kernel_size=3)
        self.merge = ConvBNAct(out_channels * 2 + hidden * 2, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Aggregate ELAN-style parallel branches."""
        reduced = self.reduce(x)
        branch1 = self.path1(reduced)
        branch2 = self.path2(branch1)
        branch3 = self.path3(branch2)
        branch4 = self.path4(branch3)
        return self.merge(torch.cat((reduced, branch2, branch3, branch4), dim=1))


class CIB(nn.Module):
    """Conditional identity block using depthwise separable convolutions."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(channels, channels, kernel_size=3, groups=channels),
            ConvBNAct(channels, channels, kernel_size=1),
            ConvBNAct(channels, channels, kernel_size=3, groups=channels),
            ConvBNAct(channels, channels, kernel_size=1, activation=False),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual depthwise-pointwise processing."""
        return self.act(x + self.block(x))


class C2fCIB(nn.Module):
    """C2f variant that replaces the bottleneck with CIB."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        repeats: int = 2,
    ) -> None:
        super().__init__()
        self.proj = ConvBNAct(in_channels, out_channels, kernel_size=1)
        self.blocks = nn.Sequential(*(CIB(out_channels) for _ in range(repeats)))

    def forward(self, x: Tensor) -> Tensor:
        """Project then refine with repeated CIB blocks."""
        return self.blocks(self.proj(x))


class SPPF(nn.Module):
    """Spatial pyramid pooling fast block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        hidden = max(in_channels // 2, 1)
        self.reduce = ConvBNAct(in_channels, hidden, kernel_size=1)
        self.expand = ConvBNAct(hidden * 4, out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)

    def forward(self, x: Tensor) -> Tensor:
        """Aggregate multi-receptive-field context."""
        x = self.reduce(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.expand(torch.cat((x, y1, y2, y3), dim=1))


class RevDualPyramidBackbone(nn.Module):
    """Approximate Rev2 dual-pyramid backbone described in the paper."""

    def __init__(self) -> None:
        super().__init__()
        self.left_stem = StemBlock(3, 64)
        self.left_p1 = C2f(64)
        self.left_p2_down = ConvBNAct(64, 128, kernel_size=3, stride=2)
        self.left_p2 = C2f(128)
        self.left_p3_down = ConvBNAct(128, 256, kernel_size=3, stride=2)
        self.left_p3 = C2f(256)
        self.left_p4_down = ConvBNAct(256, 512, kernel_size=3, stride=2)
        self.left_p4 = C2f(512)

        self.right_stem = StemBlock(3, 64)
        self.right_downsample = ConvBNAct(64, 64, kernel_size=3, stride=2)
        self.right_p2_fuse = FusionBlock(64, 64)
        self.right_p2 = C2f(64)
        self.right_p3_down = ConvBNAct(64, 128, kernel_size=3, stride=2)
        self.right_p3_fuse = FusionBlock(128, 128)
        self.right_p3 = C2f(128)
        self.right_p4_down = ConvBNAct(128, 256, kernel_size=3, stride=2)
        self.right_p4_fuse = FusionBlock(256, 256)
        self.right_p4 = C2f(256)
        self.right_p5_down = ConvBNAct(256, 512, kernel_size=3, stride=2)
        self.right_p5_fuse = FusionBlock(512, 512)
        self.right_p5 = C2f(512)

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        """Return the three multi-scale features used by the neck."""
        left_p1 = self.left_p1(self.left_stem(x))
        left_p2 = self.left_p2(self.left_p2_down(left_p1))
        left_p3 = self.left_p3(self.left_p3_down(left_p2))
        left_p4 = self.left_p4(self.left_p4_down(left_p3))

        right_p1 = self.right_stem(x)
        right_p2 = self.right_p2(
            self.right_p2_fuse(self.right_downsample(right_p1), left_p1)
        )
        right_p3 = self.right_p3(
            self.right_p3_fuse(self.right_p3_down(right_p2), left_p2)
        )
        right_p4 = self.right_p4(
            self.right_p4_fuse(self.right_p4_down(right_p3), left_p3)
        )
        right_p5 = self.right_p5(
            self.right_p5_fuse(self.right_p5_down(right_p4), left_p4)
        )

        return {
            'p3': right_p3,
            'p4': right_p4,
            'p5': right_p5,
        }


class PoseDetectionHead(nn.Module):
    """YOLOv8-Pose-like decoupled head for detection and keypoints."""

    def __init__(
        self,
        channels: List[int],
        num_classes: int,
        num_keypoints: int,
        reg_max: int = 16,
    ) -> None:
        super().__init__()
        self.reg_max = reg_max
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.box_branches = nn.ModuleList(
            self._make_branch(channel, 4 * reg_max) for channel in channels
        )
        self.cls_branches = nn.ModuleList(
            self._make_branch(channel, num_classes) for channel in channels
        )
        self.kpt_branches = nn.ModuleList(
            self._make_branch(channel, num_keypoints * 3) for channel in channels
        )

    def _make_branch(self, in_channels: int, out_channels: int) -> nn.Sequential:
        """Build a compact decoupled prediction branch."""
        hidden = max(min(in_channels, 256), 64)
        return nn.Sequential(
            ConvBNAct(in_channels, hidden, kernel_size=3),
            ConvBNAct(hidden, hidden, kernel_size=3),
            nn.Conv2d(hidden, out_channels, kernel_size=1),
        )

    def forward(self, features: List[Tensor]) -> List[Dict[str, Tensor]]:
        """Predict box distributions, class logits, and keypoints on each scale."""
        outputs = []
        for feature, box_branch, cls_branch, kpt_branch in zip(
            features,
            self.box_branches,
            self.cls_branches,
            self.kpt_branches,
        ):
            outputs.append(
                {
                    'box': box_branch(feature),
                    'class': cls_branch(feature),
                    'keypoints': kpt_branch(feature),
                }
            )
        return outputs


class PepperYOLO(nn.Module):
    """Pepper-YOLO approximation organized to mirror Figure 4/5 of the paper."""

    def __init__(self, num_classes: int = 1, num_keypoints: int = 3) -> None:
        super().__init__()
        self.backbone = RevDualPyramidBackbone()
        self.sppf = SPPF(512, 1024)

        self.neck_p4 = RepNCSPELAN4(1280, 360)
        self.neck_p3 = RepNCSPELAN4(488, 240)
        self.down_p4 = ConvBNAct(240, 256, kernel_size=3, stride=2)
        self.neck_mid = RepNCSPELAN4(616, 240)
        self.down_p5 = ConvBNAct(240, 512, kernel_size=3, stride=2)
        self.c2fcib = C2fCIB(1536, 1024)

        self.head = PoseDetectionHead(
            channels=[240, 240, 1024],
            num_classes=num_classes,
            num_keypoints=num_keypoints,
        )

    def forward(self, x: Tensor) -> Dict[str, Any]:
        """Run the full Pepper-YOLO forward pass."""
        features = self.backbone(x)
        p3 = features['p3']
        p4 = features['p4']
        p5 = features['p5']

        neck_p5 = self.sppf(p5)
        neck_p4 = functional.interpolate(
            neck_p5,
            size=p4.shape[-2:],
            mode='nearest',
        )
        neck_p4 = self.neck_p4(torch.cat((neck_p4, p4), dim=1))

        neck_p3 = functional.interpolate(
            neck_p4,
            size=p3.shape[-2:],
            mode='nearest',
        )
        neck_p3 = self.neck_p3(torch.cat((neck_p3, p3), dim=1))

        mid = self.neck_mid(torch.cat((self.down_p4(neck_p3), neck_p4), dim=1))
        final = self.c2fcib(torch.cat((self.down_p5(mid), neck_p5), dim=1))

        pyramid = [neck_p3, mid, final]
        return {
            'features': {
                'p3': neck_p3,
                'p4': mid,
                'p5': final,
            },
            'predictions': self.head(pyramid),
        }


def create_pepper_yolo(
    num_classes: int = 1,
    num_keypoints: int = 3,
) -> PepperYOLO:
    """Factory for Pepper-YOLO."""
    return PepperYOLO(num_classes=num_classes, num_keypoints=num_keypoints)
