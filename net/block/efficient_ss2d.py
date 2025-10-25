import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath

from net.block.efficient_csm import efficient_cross_merge_fn, efficient_cross_scan_fn
from net.vmamba.csms6s import selective_scan_fn

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"
# train speed is slower after enabling this opts.
# torch.backends.cudnn.enabled = True
# torch.backends.cudnn.benchmark = True
# torch.backends.cudnn.deterministic = True


def to_fp32(*args):
    return (_a.to(torch.float32) for _a in args)


# =====================================================
# we have this class as linear and conv init differ from each other
# this function enable loading from both conv2d or linear
class Linear2d(nn.Linear):
    def forward(self, x: torch.Tensor):
        # B, C, H, W = x.shape
        return F.conv2d(x, self.weight[:, :, None, None], self.bias)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        state_dict[prefix + "weight"] = state_dict[prefix + "weight"].view(
            self.weight.shape
        )
        return super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        x = x.permute(0, 2, 3, 1)
        x = nn.functional.layer_norm(
            x, self.normalized_shape, self.weight, self.bias, self.eps
        )
        x = x.permute(0, 3, 1, 2)
        return x


class PatchMerging2D(nn.Module):
    def __init__(self, dim, out_dim=-1, norm_layer=nn.LayerNorm, channel_first=False):
        super().__init__()
        self.dim = dim
        Linear = Linear2d if channel_first else nn.Linear
        self._patch_merging_pad = (
            self._patch_merging_pad_channel_first
            if channel_first
            else self._patch_merging_pad_channel_last
        )
        self.reduction = Linear(
            4 * dim, (2 * dim) if out_dim < 0 else out_dim, bias=False
        )
        self.norm = norm_layer(4 * dim)

    @staticmethod
    def _patch_merging_pad_channel_last(x: torch.Tensor):
        H, W, _ = x.shape[-3:]
        if (W % 2 != 0) or (H % 2 != 0):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[..., 0::2, 0::2, :]  # ... H/2 W/2 C
        x1 = x[..., 1::2, 0::2, :]  # ... H/2 W/2 C
        x2 = x[..., 0::2, 1::2, :]  # ... H/2 W/2 C
        x3 = x[..., 1::2, 1::2, :]  # ... H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # ... H/2 W/2 4*C
        return x

    @staticmethod
    def _patch_merging_pad_channel_first(x: torch.Tensor):
        H, W = x.shape[-2:]
        if (W % 2 != 0) or (H % 2 != 0):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[..., 0::2, 0::2]  # ... H/2 W/2
        x1 = x[..., 1::2, 0::2]  # ... H/2 W/2
        x2 = x[..., 0::2, 1::2]  # ... H/2 W/2
        x3 = x[..., 1::2, 1::2]  # ... H/2 W/2
        x = torch.cat([x0, x1, x2, x3], 1)  # ... H/2 W/2 4*C
        return x

    def forward(self, x):
        x = self._patch_merging_pad(x)
        x = self.norm(x)
        x = self.reduction(x)

        return x


class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)


class mamba_init:
    @staticmethod
    def dt_init(
        dt_rank,
        d_inner,
        dt_scale=1.0,
        dt_init="random",
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
    ):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        # dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        # S4D real initialization
        A = (
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device)
            .view(1, -1)
            .repeat(d_inner, 1)
            .contiguous()
        )
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 0:
            A_log = A_log[None].repeat(copies, 1, 1).contiguous()
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = D[None].repeat(copies, 1).contiguous()
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    @classmethod
    def init_dt_A_D(
        cls,
        d_state,
        dt_rank,
        d_inner,
        dt_scale,
        dt_init,
        dt_min,
        dt_max,
        dt_init_floor,
        k_group=4,
    ):
        # dt proj ============================
        dt_projs = [
            cls.dt_init(
                dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor
            )
            for _ in range(k_group)
        ]  # [nn.Linear(in_features=6(d_rank), out_features=96(d_inner),bias=True)] * 4
        dt_projs_weight = nn.Parameter(
            torch.stack([t.weight for t in dt_projs], dim=0)
        )  # (K, d_inner, dt_rank) (4,96,6)
        dt_projs_bias = nn.Parameter(
            torch.stack([t.bias for t in dt_projs], dim=0)
        )  # (K, d_inner) (4,96)
        del dt_projs

        # A, D =======================================
        A_logs = cls.A_log_init(
            d_state, d_inner, copies=k_group, merge=True
        )  # (K * D(d_inner), N(d_state)) (384,1)
        Ds = cls.D_init(d_inner, copies=k_group, merge=True)  # (K * D) (384)
        return A_logs, Ds, dt_projs_weight, dt_projs_bias


class SoftmaxSpatial(nn.Softmax):
    def forward(self, x: torch.Tensor):
        if self.dim == -1:
            B, C, H, W = x.shape
            return super().forward(x.view(B, C, -1)).view(B, C, H, W)
        elif self.dim == 1:
            B, H, W, C = x.shape
            return super().forward(x.view(B, -1, C)).view(B, H, W, C)
        else:
            raise NotImplementedError


class EfficientSS2D(nn.Module):
    def __init__(
        self,
        # basic dims ===========
        d_model=96,
        d_state=16,
        ssm_ratio=2.0,
        dt_rank="auto",
        act_layer=nn.SiLU,
        # dwconv ===============
        d_conv=3,  # < 2 means no conv
        conv_bias=True,
        # ======================
        dropout=0.0,
        bias=False,
        # dt init ==============
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        initialize="v0",
        # ======================
        forward_type="v2",
        channel_first=True,
        # ======================
        **kwargs,
    ):
        # print(initialize, forward_type)
        factory_kwargs = {"device": None, "dtype": None}
        super().__init__()
        self.k_group = 4
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(ssm_ratio * d_model)
        self.dt_rank = int(
            math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        )
        self.channel_first = channel_first
        self.with_dconv = d_conv > 1
        self.i_layer = kwargs.get("i_layer", 0)
        Linear = Linear2d if channel_first else nn.Linear
        self.forward = self.forwardv2

        # tags for forward_type ==============================
        # when forward_type is v5, the following variable will be:
        # self.disable_force32 = self.oact = self.disable_z_act = False, self.disable_z = True, forward_type = "v05"
        checkpostfix = self.checkpostfix
        self.disable_force32, forward_type = checkpostfix("_no32", forward_type)
        self.oact, forward_type = checkpostfix("_oact", forward_type)
        self.disable_z, forward_type = checkpostfix("_noz", forward_type)
        self.disable_z_act, forward_type = checkpostfix("_nozact", forward_type)
        self.out_norm, forward_type = self.get_outnorm(
            forward_type, self.d_inner, channel_first
        )  # nn.LayerNorm2d(self.d_inner), 'v05'
        # self.out_norm = nn.LayerNorm2d(self.d_inner) if channel_first else nn.LayerNorm(self.d_inner)
        # forward_type debug =======================================
        FORWARD_TYPES = dict(
            # ===============================
            v2=partial(
                self.forward_corev2,
                force_fp32=(not self.disable_force32),
                selective_scan_backend="oflex",  # MODIFY "core" -> "oflex" https://github.com/MzeroMiko/VMamba/issues/264
            ),
            v2_1=partial(
                self.forward_corev2,
                force_fp32=(not self.disable_force32),
                selective_scan_backend="torch",  # MODIFY "core" -> "oflex" https://github.com/MzeroMiko/VMamba/issues/264
            ),
        )
        self.forward_core = FORWARD_TYPES.get(forward_type, None)

        # in proj =======================================
        d_proj = self.d_inner if self.disable_z else (self.d_inner * 2)
        self.in_proj = Linear(self.d_model, d_proj, bias=bias)
        self.act: nn.Module = act_layer()

        # conv =======================================
        if self.with_dconv:
            self.conv2d = nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                groups=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                **factory_kwargs,
            )

        # x proj ============================
        self.x_proj = [
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False)
            for _ in range(self.k_group)
        ]
        self.x_proj_weight = nn.Parameter(
            torch.stack([t.weight for t in self.x_proj], dim=0)
        )  # (K(k_group), N(d_state), D(d_inner))
        del self.x_proj

        # out proj =======================================
        self.out_act = nn.GELU() if self.oact else nn.Identity()
        self.out_proj = Linear(
            self.d_inner, self.d_model, bias=bias
        )  # nn.Linear2d(96,96,False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if initialize in ["v0"]:
            # k_group == K, d_inner == D d_state == N
            # A_logs: (k_group * d_inner, d_state)
            # Ds: (k_group * d_inner)
            # dt_projs_weight: (k_group, d_inner, dt_rank)
            # dt_projs_bias: (k_group, d_inner)
            self.A_logs, self.Ds, self.dt_projs_weight, self.dt_projs_bias = (
                mamba_init.init_dt_A_D(
                    self.d_state,
                    self.dt_rank,
                    self.d_inner,
                    dt_scale,
                    dt_init,
                    dt_min,
                    dt_max,
                    dt_init_floor,
                    k_group=self.k_group,
                )
            )
        elif initialize in ["v1"]:
            # simple init dt_projs, A_logs, Ds
            self.Ds = nn.Parameter(torch.ones((self.k_group * self.d_inner)))
            self.A_logs = nn.Parameter(
                torch.randn((self.k_group * self.d_inner, self.d_state))
            )  # A == -A_logs.exp() < 0; # 0 < exp(A * dt) < 1
            self.dt_projs_weight = nn.Parameter(
                0.1 * torch.randn((self.k_group, self.d_inner, self.dt_rank))
            )  # 0.1 is added in 0430
            self.dt_projs_bias = nn.Parameter(
                0.1 * torch.randn((self.k_group, self.d_inner))
            )  # 0.1 is added in 0430
        elif initialize in ["v2"]:
            # simple init dt_projs, A_logs, Ds
            self.Ds = nn.Parameter(torch.ones((self.k_group * self.d_inner)))
            self.A_logs = nn.Parameter(
                torch.zeros((self.k_group * self.d_inner, self.d_state))
            )  # A == -A_logs.exp() < 0; # 0 < exp(A * dt) < 1
            self.dt_projs_weight = nn.Parameter(
                0.1 * torch.rand((self.k_group, self.d_inner, self.dt_rank))
            )
            self.dt_projs_bias = nn.Parameter(
                0.1 * torch.rand((self.k_group, self.d_inner))
            )

    def forward_corev2(
        self,
        x: torch.Tensor = None,
        # ==============================
        force_fp32=False,  # True: input fp32
        # ==============================
        ssoflex=True,  # True: input 16 or 32 output 32 False: output dtype as input
        no_einsum=False,  # replace einsum with linear or conv1d to raise throughput
        # ==============================
        selective_scan_backend=None,
        # ==============================
        # ==============================
        **kwargs,
    ):
        # print("cross_merge_fn", selective_scan_backend)
        assert selective_scan_backend in [None, "oflex", "mamba", "torch"]
        # Anno 扫描模式 0为交叉扫描，具体在论文p9消融实验
        delta_softplus = True
        out_norm = self.out_norm
        channel_first = self.channel_first

        B, D, H, W = x.shape  # (1, 96, 56, 56) D is C
        N = self.d_state  # 64
        K, D, R = self.k_group, self.d_inner, self.dt_rank  # 4, 96, 6
        # 特征图尺寸需要为2的倍数
        # h_expand, w_expand = H % 2 == 1, W % 2 == 1
        # if h_expand:
        #     x = torch.cat(
        #         [x, torch.zeros((B, D, 1, W), device=x.device, dtype=x.dtype)], dim=2
        #     )
        #     H += 1
        # if w_expand:
        #     x = torch.cat(
        #         [x, torch.zeros((B, D, H, 1), device=x.device, dtype=x.dtype)], dim=3
        #     )
        #     W += 1
        L = H * W // 2  # 3136

        def selective_scan(
            u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True
        ):
            return selective_scan_fn(
                u,
                delta,
                A,
                B,
                C,
                D,
                delta_bias,
                delta_softplus,
                ssoflex,
                backend=selective_scan_backend,
            )

        x_proj_bias = getattr(self, "x_proj_bias", None)  # None
        xs = efficient_cross_scan_fn(
            x, self.i_layer
        )  # (B,D,H,W)->(B,K(4),D,L) (1,K(4),96,3136)
        if no_einsum:
            # 非einsum实现 substituting the relatively slow einsum in selective scan with a linear transformation
            x_dbl = F.conv1d(
                xs.view(B, -1, L),  # (B,K(4)*D,L)
                self.x_proj_weight.view(-1, D, 1),  # (K(4)*(R+N*2),D,1)
                bias=(x_proj_bias.view(-1) if x_proj_bias is not None else None),
                groups=K,
            )  # (B,K(4)*(R+N*2),L)
            # dts: (B, K, R, L)
            # Bs: (B, K, N, L)
            # Cs: (B, K, N, L)
            dts, Bs, Cs = torch.split(x_dbl.view(B, K, -1, L), [R, N, N], dim=2)
            if hasattr(self, "dt_projs_weight"):
                dts = F.conv1d(
                    dts.contiguous().view(B, -1, L),
                    self.dt_projs_weight.view(K * D, -1, 1),
                    groups=K,
                )  # (B, K*D, L)
        else:
            x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
            if x_proj_bias is not None:
                x_dbl = x_dbl + x_proj_bias.view(1, K, -1, 1)
            dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
            if hasattr(self, "dt_projs_weight"):
                dts = torch.einsum(
                    "b k r l, k d r -> b k d l", dts, self.dt_projs_weight
                )

        xs = xs.view(B, -1, L)  # (B, K*D, L)
        dts = dts.contiguous().view(B, -1, L)  # (B, K*D, L)
        As = -self.A_logs.to(torch.float).exp()  # (k * c, d_state) (K*D, N)
        Ds = self.Ds.to(torch.float)  # (K * c) (K*D)
        Bs = Bs.contiguous().view(B, K, N, L)  # (B, K, N, L)
        Cs = Cs.contiguous().view(B, K, N, L)  # (B, K, N, L)
        delta_bias = self.dt_projs_bias.view(-1).to(torch.float)  # (K*D)

        if force_fp32:
            xs, dts, Bs, Cs = to_fp32(xs, dts, Bs, Cs)

        ys: torch.Tensor = selective_scan(
            xs, dts, As, Bs, Cs, Ds, delta_bias, delta_softplus
        ).view(B, K, -1, H, W // 2)
        # print(f"shape of ys: {ys.shape}")

        y: torch.Tensor = efficient_cross_merge_fn(ys, self.i_layer)  # (B, D, L)

        if getattr(self, "__DEBUG__", False):
            setattr(
                self,
                "__data__",
                dict(
                    A_logs=self.A_logs,
                    Bs=Bs,
                    Cs=Cs,
                    Ds=Ds,
                    us=xs,
                    dts=dts,
                    delta_bias=delta_bias,
                    ys=ys,
                    y=y,
                    H=H,
                    W=W,
                ),
            )

        y = y.view(B, -1, H, W)  # (B, D, H, W)

        # 去掉扩张部分
        # y = y[:, :, : -1 if h_expand else None, : -1 if w_expand else None]

        y = out_norm(y)

        return y.to(x.dtype)

    def forwardv2(self, x: torch.Tensor, **kwargs):
        # input x: (B,H,W,D)
        x = self.in_proj(x)  # x: (B,D,H,W)
        if not self.disable_z:
            x, z = x.chunk(2, dim=(1 if self.channel_first else -1))  # (b, h, w, d)
            if not self.disable_z_act:
                z = self.act(z)
        if not self.channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()  # (b,d,h,w) (B,D,H,W)
        if self.with_dconv:
            x = self.conv2d(x)  # (b, d, h, w) x: (B,D,H,W)
        x = self.act(x)  # x: (B,D,H,W)
        y = self.forward_core(x)  # (B,H,W,D)
        y = self.out_act(y)
        if not self.disable_z:
            y = y * z
        out = self.dropout(self.out_proj(y))  # (B,H,W,K*D)
        return out

    @staticmethod
    def get_outnorm(forward_type="", d_inner=192, channel_first=True):
        def checkpostfix(tag, value):
            ret = value[-len(tag) :] == tag
            if ret:
                value = value[: -len(tag)]
            return ret, value

        LayerNorm = LayerNorm2d if channel_first else nn.LayerNorm

        out_norm_none, forward_type = checkpostfix("_onnone", forward_type)
        out_norm_dwconv3, forward_type = checkpostfix("_ondwconv3", forward_type)
        out_norm_cnorm, forward_type = checkpostfix("_oncnorm", forward_type)
        out_norm_softmax, forward_type = checkpostfix("_onsoftmax", forward_type)
        out_norm_sigmoid, forward_type = checkpostfix("_onsigmoid", forward_type)

        out_norm = nn.Identity()
        if out_norm_none:
            out_norm = nn.Identity()
        elif out_norm_cnorm:
            out_norm = nn.Sequential(
                LayerNorm(d_inner),
                (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
                nn.Conv2d(
                    d_inner,
                    d_inner,
                    kernel_size=3,
                    padding=1,
                    groups=d_inner,
                    bias=False,
                ),
                (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            )
        elif out_norm_dwconv3:
            out_norm = nn.Sequential(
                (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
                nn.Conv2d(
                    d_inner,
                    d_inner,
                    kernel_size=3,
                    padding=1,
                    groups=d_inner,
                    bias=False,
                ),
                (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            )
        elif out_norm_softmax:
            out_norm = SoftmaxSpatial(dim=(-1 if channel_first else 1))
        elif out_norm_sigmoid:
            out_norm = nn.Sigmoid()
        else:
            out_norm = LayerNorm(d_inner)

        return out_norm, forward_type

    @staticmethod
    def checkpostfix(tag, value):
        ret = value[-len(tag) :] == tag
        if ret:
            value = value[: -len(tag)]
        return ret, value
