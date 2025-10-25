from typing import List, Tuple, Type, Union

import numpy as np
import torch
import torch.nn as nn
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec

from net.block.edge_inform import EdgeAwareBlock, EdgeClusterBlock, EdgeInformBlockv2
from net.block.vssm import VSSM
from net.blocks import StackedConvBlocks
from net.utils import (
    cfg2dict,
    convert_int_to_list,
    get_conv_op,
    get_dropout_op,
    get_nonlin_op,
    get_norm_op,
    get_upsample_op,
    get_vssm_scan_op,
)
from net.vmamba.vmamba import SS2D
from utils.point_features import reversed_grid_sample_2d


@BACKBONE_REGISTRY.register()
class VMambaEIBackbone(Backbone):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[nn.Conv2d],
        upsample_op,
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage_decoder: Union[int, List[int], Tuple[int, ...]],
        # edge_inform
        num_points: Union[int, List[int], Tuple[int, ...]],
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        # ==================
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None] = None,
        dropout_op_kwargs: dict = None,
        nonlin_op: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        return_skips: bool = False,  # 跳跃连接，返回每一层结果
        nonlin_first: bool = False,
        pool: str = "conv",
        deep_supervision: bool = True,
        # VSSM=========================
        vssm_patch_size=4,
        vssm_depths=[2, 2, 9, 2, 2],
        vssm_dims=[96, 192, 384, 192, 96],
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0,
        ssm_init="v0",
        ssm_forward_type="v2",
        vssm_mlp_ratio=4.0,
        vssm_mlp_act_layer="gelu",
        vssm_mlp_drop_rate=0.0,
        vssm_gmlp=False,
        vssm_drop_path_rate=0.1,
        vssm_patch_norm=True,
        vssm_norm_layer="LN",
        vssm_downsample_version: str = "v2",
        vssm_upsample_version: str = "v1",
        vssm_patchembed_version: str = "v1",
        vssm_use_checkpoint=False,
        vssm_posembed=False,
        vssm_imgsize=224,
        vssm_scan_op=SS2D,
    ):
        super().__init__()

        # encoder
        stages_encoder = []
        for s in range(n_stages):
            stage_modules = []
            if pool == "max" or pool == "avg":
                if (
                    (isinstance(strides[s], int) and strides[s] != 1)
                    or isinstance(strides[s], (tuple, list))
                    and any([i != 1 for i in strides[s]])
                ):
                    stage_modules.append(
                        (nn.AvgPool2d if pool == "avg" else nn.MaxPool2d)(
                            kernel_size=strides[s], stride=strides[s]
                        )
                    )
                conv_stride = 1
            elif pool == "conv":
                conv_stride = strides[s]
            else:
                raise RuntimeError('pool must be "max", "avg" or "conv".')
            stage_modules.append(
                StackedConvBlocks(
                    n_conv_per_stage[s],
                    conv_op,
                    input_channels,
                    features_per_stage[s],
                    kernel_sizes[s],
                    conv_stride,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin_op,
                    nonlin_kwargs,
                    nonlin_first,
                )
            )
            stages_encoder.append(nn.Sequential(*stage_modules))
            input_channels = features_per_stage[s]

        self.vssm = VSSM(
            patch_size=vssm_patch_size,
            in_chans=features_per_stage[-1],
            depths=vssm_depths,
            dims=vssm_dims,
            ssm_d_state=ssm_d_state,
            ssm_ratio=ssm_ratio,
            ssm_dt_rank=ssm_dt_rank,
            ssm_act_layer=ssm_act_layer,
            ssm_conv=ssm_conv,
            ssm_conv_bias=ssm_conv_bias,
            ssm_drop_rate=ssm_drop_rate,
            ssm_init=ssm_init,
            forward_type=ssm_forward_type,
            mlp_ratio=vssm_mlp_ratio,
            mlp_act_layer=vssm_mlp_act_layer,
            mlp_drop_rate=vssm_mlp_drop_rate,
            gmlp=vssm_gmlp,
            drop_path_rate=vssm_drop_path_rate,
            patch_norm=vssm_patch_norm,
            norm_layer=vssm_norm_layer,
            downsample_version=vssm_downsample_version,
            upsample_version=vssm_upsample_version,
            patchembed_version=vssm_patchembed_version,
            use_checkpoint=vssm_use_checkpoint,
            posembed=vssm_posembed,
            imgsize=vssm_imgsize,
            scan_op=vssm_scan_op,
        )

        # decoder
        self.deep_supervision = deep_supervision
        self.num_classes = num_classes
        # we start with the bottleneck and work out way up
        stages_decoder = []
        upsamples = []
        seg_layers = []
        ea_blocks = []
        for s in range(1, n_stages):
            input_features_below = features_per_stage[-s]
            input_features_skip = features_per_stage[-(s + 1)]
            stride_for_transpconv = strides[-s]
            if stride_for_transpconv[0] != stride_for_transpconv[1]:
                upsamples.append(
                    nn.ConvTranspose2d(
                        input_features_below,
                        input_features_skip,
                        stride_for_transpconv,
                        stride_for_transpconv,
                        bias=conv_bias,
                    )
                )
            else:
                upsamples.append(
                    upsample_op(
                        input_features_below,
                        input_features_skip,
                        stride_for_transpconv,
                        stride_for_transpconv,
                        bias=conv_bias,
                    )
                )
            # input features to conv is 2x input_features_skip (concat input_features_skip with transpconv output)
            stages_decoder.append(
                StackedConvBlocks(
                    n_conv_per_stage_decoder[s - 1],
                    conv_op,
                    2 * input_features_skip,
                    input_features_skip,
                    kernel_sizes[-(s + 1)],
                    1,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin_op,
                    nonlin_kwargs,
                    nonlin_first,
                )
            )

            # we always build the deep supervision outputs so that we can always load parameters. If we don't do this
            # then a model trained with deep_supervision=True could not easily be loaded at inference time where
            # deep supervision is not needed. It's just a convenience thing
            seg_layers.append(
                conv_op(input_features_skip, num_classes, 1, 1, 0, bias=True)
            )
            ea_blocks.append(
                EdgeAwareBlock(
                    input_features_skip,
                    num_classes,
                    num_points=num_points[s - 1],
                    oversample_ratio=oversample_ratio,
                    importance_sample_ratio=importance_sample_ratio,
                    fusion_method="add",
                )
            )

        self.stages_encoder = nn.Sequential(*stages_encoder)
        self.output_channels = features_per_stage
        self.strides = strides
        self.return_skips = return_skips

        self.stages_decoder = nn.ModuleList(stages_decoder)
        self.upsamples = nn.ModuleList(upsamples)
        self.seg_layers = nn.ModuleList(seg_layers)

        # edge_inform
        self.ea_blocks = nn.ModuleList(ea_blocks)

    def encode(self, x):
        ret = []
        for i, s in enumerate(self.stages_encoder):
            x = s(x)
            ret.append(x)
        x = self.vssm(x)
        ret.pop()
        ret.append(x)
        if self.return_skips:
            return ret
        else:
            return ret[-1]

    def decode(self, skips):
        x = skips[-1]
        seg_outputs = []
        for i in range(len(self.stages_decoder)):
            x = self.upsamples[i](x)
            x = torch.cat((x, skips[-(i + 2)]), 1)
            x = self.stages_decoder[i](x)
            # edge_inform
            if i != len(self.stages_decoder) - 1:
                x = self.ea_blocks[i](x)

            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[i](x))
            elif i == (len(self.stages_decoder) - 1):
                seg_outputs.append(self.seg_layers[-1](x))

        # invert seg outputs so that the largest segmentation prediction is returned first
        seg_outputs = seg_outputs[::-1]

        if not self.deep_supervision:
            ret = seg_outputs[0]
        else:
            ret = seg_outputs
        return ret

    def forward(self, x):
        skips = self.encode(x)
        ret = self.decode(skips)

        return ret
        # input x: torch.Size([2, 3, 896, 1792])

    def output_shape(self):
        return {
            f"res{i}": ShapeSpec(
                channels=self.output_channels[i], stride=self.strides[i]
            )
            for i in range(len(self.stages_encoder))
        }


@BACKBONE_REGISTRY.register()
def build_vmamba_ei_backbone(cfg, input_shape):
    input_channels = input_shape.channels
    num_classes = cfg.MODEL.BACKBONE.NUM_CLASSES
    n_stages = cfg.MODEL.BACKBONE.NUM_STAGES
    features_per_stage = cfg.MODEL.BACKBONE.FEATURES_PER_STAGE
    conv_op = cfg.MODEL.BACKBONE.CONV_OP
    upsample_op = cfg.MODEL.BACKBONE.UPSAMPLE_OP
    kernel_sizes = cfg.MODEL.BACKBONE.KERNEL_SIZES
    strides = cfg.MODEL.BACKBONE.STRIDES
    n_conv_per_stage = cfg.MODEL.BACKBONE.NUM_CONV_PER_STAGE
    n_conv_per_stage_decoder = cfg.MODEL.BACKBONE.NUM_CONV_PER_STAGE_DECODER
    conv_bias = cfg.MODEL.BACKBONE.CONV_BIAS
    norm_op = cfg.MODEL.BACKBONE.NORM_OP
    norm_op_kwargs = cfg.MODEL.BACKBONE.NORM_OP_KWARGS
    dropout_op = cfg.MODEL.BACKBONE.DROPOUT_OP
    dropout_op_kwargs = cfg.MODEL.BACKBONE.DROPOUT_OP_KWARGS
    nonlin_op = cfg.MODEL.BACKBONE.NONLIN_OP
    nonlin_kwargs = cfg.MODEL.BACKBONE.NONLIN_KWARGS
    return_skips = cfg.MODEL.BACKBONE.RETURN_SKIPS
    nonlin_first = cfg.MODEL.BACKBONE.NONLIN_FIRST
    pool = cfg.MODEL.BACKBONE.POOL
    deep_supervision = cfg.MODEL.BACKBONE.DEEP_SUPERVISION
    num_points = cfg.MODEL.BACKBONE.NUM_POINTS
    oversample_ratio = cfg.MODEL.BACKBONE.OVERSAMPLE_RATIO
    importance_sample_ratio = cfg.MODEL.BACKBONE.IMPORTANCE_SAMPLE_RATIO

    strides = convert_int_to_list(strides, n_stages)
    kernel_sizes = convert_int_to_list(kernel_sizes, n_stages)
    conv_op = get_conv_op(conv_op)
    upsample_op = get_upsample_op(upsample_op)
    norm_op = get_norm_op(norm_op)
    dropout_op = get_dropout_op(dropout_op)
    nonlin_op = get_nonlin_op(nonlin_op)
    norm_op_kwargs = cfg2dict(norm_op_kwargs)
    nonlin_kwargs = cfg2dict(nonlin_kwargs)
    dropout_op_kwargs = cfg2dict(dropout_op_kwargs)

    assert n_stages == len(features_per_stage)
    assert n_stages == len(strides)
    assert n_stages == len(n_conv_per_stage)

    vssm_patch_size = cfg.MODEL.BACKBONE.VSSM_PATCH_SIZE
    vssm_depths = cfg.MODEL.BACKBONE.VSSM_DEPTHS
    vssm_dims = cfg.MODEL.BACKBONE.VSSM_DIMS
    ssm_d_state = cfg.MODEL.BACKBONE.SSM_D_STATE
    ssm_ratio = cfg.MODEL.BACKBONE.SSM_RATIO
    ssm_dt_rank = cfg.MODEL.BACKBONE.SSM_DT_RANK
    ssm_act_layer = cfg.MODEL.BACKBONE.SSM_ACT_LAYER
    ssm_conv = cfg.MODEL.BACKBONE.SSM_CONV
    ssm_conv_bias = cfg.MODEL.BACKBONE.SSM_CONV_BIAS
    ssm_drop_rate = cfg.MODEL.BACKBONE.SSM_DROP_RATE
    ssm_init = cfg.MODEL.BACKBONE.SSM_INIT
    ssm_forward_type = cfg.MODEL.BACKBONE.SSM_FORWARD_TYPE
    vssm_mlp_ratio = cfg.MODEL.BACKBONE.VSSM_MLP_RATIO
    vssm_mlp_act_layer = cfg.MODEL.BACKBONE.VSSM_MLP_ACT_LAYER
    vssm_mlp_drop_rate = cfg.MODEL.BACKBONE.VSSM_MLP_DROP_RATE
    vssm_gmlp = cfg.MODEL.BACKBONE.VSSM_GMLP
    vssm_drop_path_rate = cfg.MODEL.BACKBONE.VSSM_DROP_PATH_RATE
    vssm_patch_norm = cfg.MODEL.BACKBONE.VSSM_PATCH_NORM
    vssm_norm_layer = cfg.MODEL.BACKBONE.VSSM_NORM_LAYER
    vssm_downsample_version = cfg.MODEL.BACKBONE.VSSM_DOWNSAMPLE_VERSION
    vssm_upsample_version = cfg.MODEL.BACKBONE.VSSM_UPSAMPLE_VERSION
    vssm_patchembed_version = cfg.MODEL.BACKBONE.VSSM_PATCHEMBED_VERSION
    vssm_use_checkpoint = cfg.MODEL.BACKBONE.VSSM_USE_CHECKPOINT
    vssm_posembed = cfg.MODEL.BACKBONE.VSSM_POSEMBED
    vssm_imgsize = cfg.MODEL.BACKBONE.VSSM_IMGSIZE
    vssm_scan_op = cfg.MODEL.BACKBONE.VSSM_SCAN_OP

    vssm_scan_op = get_vssm_scan_op(vssm_scan_op)

    return VMambaEIBackbone(
        input_channels=input_channels,
        num_classes=num_classes,
        n_stages=n_stages,
        features_per_stage=features_per_stage,
        conv_op=conv_op,
        upsample_op=upsample_op,
        kernel_sizes=kernel_sizes,
        strides=strides,
        n_conv_per_stage=n_conv_per_stage,
        n_conv_per_stage_decoder=n_conv_per_stage_decoder,
        # edge_inform
        num_points=num_points,
        oversample_ratio=oversample_ratio,
        importance_sample_ratio=importance_sample_ratio,
        conv_bias=conv_bias,
        norm_op=norm_op,
        norm_op_kwargs=norm_op_kwargs,
        dropout_op=dropout_op,
        dropout_op_kwargs=dropout_op_kwargs,
        nonlin_op=nonlin_op,
        nonlin_kwargs=nonlin_kwargs,
        return_skips=return_skips,
        nonlin_first=nonlin_first,
        pool=pool,
        deep_supervision=deep_supervision,
        # vmamba
        vssm_patch_size=vssm_patch_size,
        vssm_depths=vssm_depths,
        vssm_dims=vssm_dims,
        ssm_d_state=ssm_d_state,
        ssm_ratio=ssm_ratio,
        ssm_dt_rank=ssm_dt_rank,
        ssm_act_layer=ssm_act_layer,
        ssm_conv=ssm_conv,
        ssm_conv_bias=ssm_conv_bias,
        ssm_drop_rate=ssm_drop_rate,
        ssm_init=ssm_init,
        ssm_forward_type=ssm_forward_type,
        vssm_mlp_ratio=vssm_mlp_ratio,
        vssm_mlp_act_layer=vssm_mlp_act_layer,
        vssm_mlp_drop_rate=vssm_mlp_drop_rate,
        vssm_gmlp=vssm_gmlp,
        vssm_drop_path_rate=vssm_drop_path_rate,
        vssm_patch_norm=vssm_patch_norm,
        vssm_norm_layer=vssm_norm_layer,
        vssm_downsample_version=vssm_downsample_version,
        vssm_upsample_version=vssm_upsample_version,
        vssm_patchembed_version=vssm_patchembed_version,
        vssm_use_checkpoint=vssm_use_checkpoint,
        vssm_posembed=vssm_posembed,
        vssm_imgsize=vssm_imgsize,
        vssm_scan_op=vssm_scan_op,
    )
