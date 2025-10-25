import torch
import torch.nn as nn
import torch.nn.functional as F


def normal_init(module, mean=0, std=1, bias=0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def constant_init(module, val, bias=0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7, bias=True, attention=True):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), "kernel size must be 3 or 7"  # 核心大小只能是3或7
        padding = 3 if kernel_size == 7 else 1  # 根据核心大小设置填充

        # 卷积层用于从连接的平均池化和最大池化特征图中学习空间注意力权重
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=bias)
        self.sigmoid = nn.Sigmoid()  # Sigmoid函数生成最终的注意力权重
        self.attention = attention

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)  # 对输入特征图执行平均池化
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # 对输入特征图执行最大池化
        y = torch.cat([avg_out, max_out], dim=1)  # 将两种池化的特征图连接起来
        y = self.conv1(y)  # 通过卷积层处理连接后的特征图
        return (
            self.sigmoid(y) if self.attention else self.sigmoid(y) * x
        )  # 使用sigmoid激活函数计算注意力权重


class SpatialAttentionUpsamplev4(nn.Module):
    # ignore用于
    def __init__(
        self,
        in_channels,
        out_channels,
        scale=2,
        none=[2, 2],  # unused
        **kwargs,
    ):
        super().__init__()
        # try:
        #     self.scale = scale[0]
        # except:
        #     self.scale = scale
        self.scale = scale[0] if isinstance(scale, list) else scale

        self.groups = in_channels // self.scale**2

        self.hw_proj = SpatialAttention(bias=False, attention=False)
        self.offset = SpatialAttention(bias=False, attention=False)
        if kwargs.get("dyscope", False):
            self.dyscope = True
            self.scope = nn.Conv2d(self.groups, self.groups, 1, bias=False)
        self.fc = (
            nn.Conv2d(
                in_channels,
                out_channels,
                1,
            )
            if in_channels != out_channels
            else None
        )
        self.register_buffer("init_pos", self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return (
            torch.stack(torch.meshgrid([h, h]))
            .transpose(1, 2)
            .repeat(1, self.groups // 8, 1)
            .reshape(1, -1, 1, 1)
        )

    def sample(self, x, offset):
        B, _, g, H, W = offset.shape
        coords_h = torch.arange(H) + 0.5
        coords_w = torch.arange(W) + 0.5
        coords = (
            torch.stack(torch.meshgrid([coords_w, coords_h]))
            .transpose(1, 2)
            .unsqueeze(1)
            .unsqueeze(0)
            .type(x.dtype)
            .to(x.device)
        )
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(
            1, 2, 1, 1, 1
        )
        coords = 2 * (coords + offset) / normalizer - 1
        coords = (
            F.pixel_shuffle(coords.view(B, -1, H, W), self.scale)
            .view(B, 2, -1, H, W)
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )
        return F.grid_sample(
            x.reshape(B * self.groups, -1, H // self.scale, W // self.scale),
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        ).view(B, -1, H, W)

    def forward(self, x):
        x_ = F.pixel_shuffle(x, self.scale)
        # print(f"shape of self.init_pos: {self.init_pos.shape}")
        # print(self.init_pos[0, :, 0, 0])
        if hasattr(self, "scope"):
            # scope = self.scope(x_).sigmoid()
            offset_h = self.offset(x_)
            offset_w = self.hw_proj(offset_h)
            offset = (
                torch.stack([offset_h, offset_w], dim=1)
                * self.scope(x_).sigmoid()
                * 0.5
                + self.init_pos
            )
            # offset = self.offset(x_) * scope * 0.5 + self.init_pos
        else:
            # o = self.offset(x_)
            # print(f"shape of o: {o.shape}")
            offset_h = self.offset(x_)
            offset_w = self.hw_proj(offset_h)
            offset = torch.stack([offset_h, offset_w], dim=1) * 0.25 + self.init_pos
            # offset = self.offset(x_) * 0.25 + self.init_pos
        return (
            self.sample(x, offset)
            if self.fc is None
            else self.fc(self.sample(x, offset))
        )


if __name__ == "__main__":
    B, C, H, W = 2, 256, 128, 128
    x = torch.rand(B, C, H, W)

    sau = SpatialAttentionUpsamplev4(C, 128, 2, dyscope=True)
    print(sau(x).shape)
