import torch


def efficient_cross_scan_fwd(x: torch.Tensor, i_layer):
    B, C, H, W = x.shape
    assert H % 2 == 0 and W % 2 == 0
    L = H * W // 2
    y = x.new_empty(B, 4, C, L)
    row = i_layer % 2
    col = (i_layer + 1) % 2
    y[:, row, :, :] = (
        torch.cat(
            [
                x[:, :, ::2, ::2].contiguous(),
                x[:, :, 1::2, 1::2].contiguous(),
            ],
            dim=-1,
        )
        .contiguous()
        .view(B, C, L)
    )
    y[:, col, :, :] = (
        torch.cat(
            [
                x.transpose(2, 3)[:, :, ::2, 1::2].contiguous(),
                x.transpose(2, 3)[:, :, 1::2, ::2].contiguous(),
            ],
            dim=-1,
        )
        .contiguous()
        .view(B, C, L)
    )
    y[:, 2:4, :, :] = torch.flip(y[:, 0:2, :, :], dims=[-1])

    y = y.contiguous().view(B, 4, C, L)

    return y


def efficient_cross_merge_fwd(y: torch.Tensor, i_layer):
    B, K, D, H, W_2 = y.shape
    W = W_2 * 2

    ys = y.new_empty(B, D, H, W)

    row = i_layer % 2
    col = (i_layer + 1) % 2
    ys[:, :, ::2, ::2], ys[:, :, 1::2, 1::2] = torch.chunk(
        (y[:, row] + y[:, row + 2].flip(-1).flip(-2)).view(B, D, H // 2, W), 2, dim=-1
    )
    ys = ys.contiguous().transpose(2, 3)
    ys[:, :, ::2, 1::2], ys[:, :, 1::2, ::2] = torch.chunk(
        (y[:, col] + y[:, col + 2].flip(-1).flip(-2)).view(B, D, W // 2, H), 2, dim=-1
    )
    ys = ys.contiguous().transpose(2, 3)
    y = ys.contiguous().view(B, D, -1) / 2

    return y


class EfficientCrossScanF(torch.autograd.Function):
    @staticmethod
    def forward(self, x: torch.Tensor):
        # x: (B, C, H, W) | (B, H, W, C) | (B, 4, C, H, W) | (B, H, W, 4, C)
        # y: (B, 4, C, H * W) | (B, H * W, 4, C)

        B, C, H, W = x.shape

        self.shape = (B, C, H, W)

        _fn = efficient_cross_scan_fwd
        y = _fn(x, 0)

        return y

    @staticmethod
    def backward(self, ys: torch.Tensor):
        # out: (b, k, d, l)
        B, C, H, W = self.shape

        ys = ys.view(B, -1, C, H, W // 2)
        _fn = efficient_cross_merge_fwd
        y = _fn(ys, 0)
        y = y.view(B, C, H, W)

        return y, None, None, None, None


class EfficientCrossMergeF(torch.autograd.Function):
    @staticmethod
    def forward(self, ys: torch.Tensor):
        # x: (B, C, H, W) | (B, H, W, C) | (B, 4, C, H, W) | (B, H, W, 4, C)
        # y: (B, 4, C, H * W) | (B, H * W, 4, C)

        B, K, C, H, W_2 = ys.shape
        W = W_2 * 2

        self.shape = (B, C, H, W)

        _fn = efficient_cross_merge_fwd
        y = _fn(ys, 0)

        return y

    @staticmethod
    def backward(self, x: torch.Tensor):
        # B, D, L = x.shape
        # out: (b, k, d, h, w)
        B, C, H, W = self.shape
        x = x.view(B, C, H, W)
        _fn = efficient_cross_scan_fwd
        x = _fn(x, 0)
        x = x.view(B, 4, C, H, W // 2)

        return x, None, None, None, None


class EfficientCrossScanOddF(torch.autograd.Function):
    @staticmethod
    def forward(self, x: torch.Tensor):
        # x: (B, C, H, W) | (B, H, W, C) | (B, 4, C, H, W) | (B, H, W, 4, C)
        # y: (B, 4, C, H * W) | (B, H * W, 4, C)

        B, C, H, W = x.shape

        self.shape = (B, C, H, W)

        _fn = efficient_cross_scan_fwd
        y = _fn(x, 1)

        return y

    @staticmethod
    def backward(self, ys: torch.Tensor):
        # out: (b, k, d, l)
        B, C, H, W = self.shape

        ys = ys.view(B, -1, C, H, W // 2)
        _fn = efficient_cross_merge_fwd
        y = _fn(ys, 1)
        y = y.view(B, C, H, W)

        return y, None, None, None, None


class EfficientCrossMergeOddF(torch.autograd.Function):
    @staticmethod
    def forward(self, ys: torch.Tensor):
        # x: (B, C, H, W) | (B, H, W, C) | (B, 4, C, H, W) | (B, H, W, 4, C)
        # y: (B, 4, C, H * W) | (B, H * W, 4, C)

        B, K, C, H, W_2 = ys.shape
        W = W_2 * 2

        self.shape = (B, C, H, W)

        _fn = efficient_cross_merge_fwd
        y = _fn(ys, 1)

        return y

    @staticmethod
    def backward(self, x: torch.Tensor):
        # B, D, L = x.shape
        # out: (b, k, d, h, w)
        B, C, H, W = self.shape
        x = x.view(B, C, H, W)
        _fn = efficient_cross_scan_fwd
        x = _fn(x, 1)
        x = x.view(B, 4, C, H, W // 2)

        return x, None, None, None, None


def efficient_cross_scan_fn(y: torch.Tensor, i_layer):
    # y: (B, 4, C, L) | (B, L, 4, C)
    # x: (B, C, H * W) | (B, H * W, C) | (B, 4, C, H * W) | (B, H * W, 4, C)
    # scans: 0: cross scan; 1 unidirectional; 2: bidirectional;
    if i_layer % 2 == 0:
        ecs = EfficientCrossScanF
    else:
        ecs = EfficientCrossScanOddF
    with torch.cuda.device(y.device):
        return ecs.apply(y)


def efficient_cross_merge_fn(y: torch.Tensor, i_layer):
    # y: (B, 4, C, L) | (B, L, 4, C)
    # x: (B, C, H * W) | (B, H * W, C) | (B, 4, C, H * W) | (B, H * W, 4, C)
    # scans: 0: cross scan; 1 unidirectional; 2: bidirectional;
    if i_layer % 2 == 0:
        ecm = EfficientCrossMergeF
    else:
        ecm = EfficientCrossMergeOddF
    with torch.cuda.device(y.device):
        return ecm.apply(y)


if __name__ == "__main__":
    # B, C, H, W = 27, 253, 57, 58
    x = torch.range(1, 16).view(1, 1, 4, 4).cuda()  # (B, C, H, W)
    # x = torch.randn((B, C, H, W)).cuda()
    H, W = 4, 4
    i_layer = 1
    o1 = efficient_cross_scan_fn(x, i_layer=i_layer)
    print(o1)
    # print(o1.shape)
    o1 = o1.view(1, 4, 1, 4, 2)
    # print(o1)
    o2 = efficient_cross_merge_fn(o1, i_layer=i_layer)
    print(o2)
    # print(o2.shape)
