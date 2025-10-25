import torch
import torch.nn as nn
from torch import Tensor

from utils.point_features import (
    calculate_uncertainty,
    get_uncertain_point_coords_with_randomness,
    point_sample,
    reversed_grid_sample_2d,
)

"""
Shape shorthand in this module:

    N: minibatch dimension size, i.e. the number of RoIs for instance segmenation or the
        number of images for semantic segmenation.
    R: number of ROIs, combined over all images, in the minibatch
    P: number of points
"""


class EdgeInformBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_points: int,
        oversample_ratio: float,
        importance_sample_ratio: float,
    ):
        super().__init__()

        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

        self.simple_head = nn.Conv2d(
            in_channels, num_classes, kernel_size=1, stride=1, padding=0
        )

    def forward(
        self,
        coarse_features: Tensor,
        fine_grained_features: Tensor,
    ):
        sem_seg_logits = self.simple_head(coarse_features)

        with torch.no_grad():
            point_coords = get_uncertain_point_coords_with_randomness(
                sem_seg_logits,
                calculate_uncertainty,
                self.num_points,  # 1024
                self.oversample_ratio,  # 3
                self.importance_sample_ratio,  # 0.75
            )  # (b,num_poinbts,2)
        # 主要用于根据给定的归一化坐标点从特征图中进行采样，得到这些点对应的特征值。
        coarse_features = point_sample(
            sem_seg_logits, point_coords, align_corners=False
        )  # (b,2,num_poinbts)

        fine_grained_features = point_sample(
            fine_grained_features, point_coords, align_corners=False
        )  # (b,256,num_poinbts)
        point_features = torch.cat((fine_grained_features, coarse_features), dim=1)

        return point_features, point_coords


class EdgeInformBlockv2(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_points: int,
        oversample_ratio: float,
        importance_sample_ratio: float,
    ):
        super().__init__()

        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

        self.simple_head = nn.Conv2d(
            in_channels, num_classes, kernel_size=1, stride=1, padding=0
        )

    def forward(self, coarse_features: Tensor):
        sem_seg_logits = self.simple_head(coarse_features)

        with torch.no_grad():
            point_coords = get_uncertain_point_coords_with_randomness(
                sem_seg_logits,
                calculate_uncertainty,
                self.num_points,  # 1024
                self.oversample_ratio,  # 3
                self.importance_sample_ratio,  # 0.75
            )  # (b,num_poinbts,2)
        # 主要用于根据给定的归一化坐标点从特征图中进行采样，得到这些点对应的特征值。
        point_features = point_sample(
            coarse_features, point_coords, align_corners=False
        )  # (b,2,num_poinbts)

        return point_features, point_coords


class EdgeClusterBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, cluster_op="linear"):
        super().__init__()
        self.cluster_op = cluster_op
        if out_channels is None:
            out_channels = in_channels
        if in_channels == out_channels:
            self.linear = nn.Identity()
        else:
            self.linear = nn.Linear(in_channels, out_channels)
        if cluster_op == "linear":
            self.cluster = nn.Linear(out_channels, out_channels)
        elif cluster_op == "conv":
            self.cluster = nn.Conv1d(
                out_channels, out_channels, kernel_size=1, stride=1, padding=0
            )
        else:
            raise NotImplementedError
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        b, c, n = x.shape
        x = x.permute(0, 2, 1).reshape(-1, c)  # (b*n,c)
        x = self.linear(x)  # (b*n,out_channels)
        x = x.view(b, n, -1).permute(0, 2, 1)  # (b,out_channels,n)
        if self.cluster_op == "conv":
            return x + self.act(self.cluster(x))
        elif self.cluster_op == "linear":
            b, c, n = x.shape
            x_ = x.permute(0, 2, 1).reshape(-1, c)  # (b*n,c)
            x_ = self.cluster(x_)  # (b*n,out_channels)
            x_ = x_.view(b, n, -1).permute(0, 2, 1)  # (b,out_channels,n)
            return x + self.act(x_)


class EdgeAwareBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_classes: int,
        num_points: int = 1024,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        fusion_method: str = "add",
    ):
        super().__init__()
        self.fusion_method = fusion_method

        self.edge_inform_block = EdgeInformBlockv2(
            in_channels,
            num_classes,
            num_points,
            oversample_ratio,
            importance_sample_ratio,
        )

        self.cluster_block = EdgeClusterBlock(
            in_channels, out_channels, cluster_op="linear"
        )

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        point_features, point_coords = self.edge_inform_block(x)
        point_features = self.cluster_block(point_features)
        reconstructed_features = reversed_grid_sample_2d(
            point_features, point_coords, y.shape
        )

        if self.fusion_method == "add":
            return y + reconstructed_features
        elif self.fusion_method == "multiply":
            reconstructed_features = 1 + reconstructed_features.sigmoid()
            return y * reconstructed_features
        else:
            raise NotImplementedError(
                f"Fusion method {self.fusion_method} not implemented."
            )
