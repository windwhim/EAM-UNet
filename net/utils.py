from typing import Union

from torch import nn

from net.block.dysample import DySample
from net.block.efficient_ss2d import EfficientSS2D
from net.block.pool_ss2d import PoolSS2D
from net.block.spatial_attention_upsample_v5 import SpatialAttentionUpsamplev5

from net.vmamba.vmamba import SS2D


def convert_int_to_list(x, length=2):
    # sometimes strides or kernel sizes are passed as ints，so we need to convert them to lists
    return [x] * length if isinstance(x, int) else x


def get_conv_op(conv_op_str: Union[str, None]):
    if conv_op_str is None:
        return None
    conv_ops = {
        "Conv2d": nn.Conv2d,
    }
    if conv_op_str in conv_ops.keys():
        return conv_ops[conv_op_str]
    else:
        raise NotImplementedError(
            f"conv_op_str must be supported, such as {', '.join(conv_ops.keys())}."
        )


def get_norm_op(norm_op_str: Union[str, None]):
    if norm_op_str is None:
        return None
    norm_ops = {
        "BatchNorm2d": nn.BatchNorm2d,
        "InstanceNorm2d": nn.InstanceNorm2d,
    }
    if norm_op_str in norm_ops.keys():
        return norm_ops[norm_op_str]
    else:
        raise NotImplementedError(
            f"norm_op_str must be supported, such as {', '.join(norm_ops.keys())}."
        )


def get_dropout_op(dropout_op_str: Union[str, None]):
    if dropout_op_str is None:
        return None
    dropout_ops = {
        "Dropout2d": nn.Dropout2d,
    }
    if dropout_op_str in dropout_ops.keys():
        return dropout_ops[dropout_op_str]
    else:
        raise NotImplementedError(
            f"dropout_op_str must be supported, such as {', '.join(dropout_ops.keys())}."
        )


def get_nonlin_op(nonlin_str: Union[str, None]):
    if nonlin_str is None:
        return None
    nonlin_ops = {
        "LeakyReLU": nn.LeakyReLU,
        "ReLU": nn.ReLU,
    }
    if nonlin_str in nonlin_ops.keys():
        return nonlin_ops[nonlin_str]
    else:
        raise NotImplementedError(
            f"nonlin_str must be supported, such as {', '.join(nonlin_ops.keys())}."
        )


def get_vssm_scan_op(vssm_scan_str: Union[str, None]):
    if vssm_scan_str is None:
        return None
    vssm_scan_ops = {"SS2D": SS2D, "EfficientSS2D": EfficientSS2D, "PoolSS2D": PoolSS2D}
    if vssm_scan_str in vssm_scan_ops.keys():
        return vssm_scan_ops[vssm_scan_str]
    else:
        raise NotImplementedError(
            f"vssm_scan_str must be supported, such as {', '.join(vssm_scan_ops.keys())}."
        )


def get_upsample_op(upsample_op_str: Union[str, None]):
    if upsample_op_str is None:
        return None
    upsample_ops = {
        "ConvTranspose2d": nn.ConvTranspose2d,
        "SpatialAttentionUpsampleD": SpatialAttentionUpsampleD,
        "SpatialAttentionUpsamplev2": SpatialAttentionUpsamplev2,
        "SpatialAttentionUpsamplev3": SpatialAttentionUpsamplev3,
        "SpatialAttentionUpsamplev4": SpatialAttentionUpsamplev4,
        "SpatialAttentionUpsamplev5": SpatialAttentionUpsamplev5,
    }
    if upsample_op_str in upsample_ops.keys():
        return upsample_ops[upsample_op_str]
    else:
        raise NotImplementedError(
            f"upsample_op_str must be supported, such as {', '.join(upsample_ops.keys())}."
        )


def cfg2dict(cfg):
    ret = {}
    if cfg is None or len(cfg) == 0:
        return None
    for k, v in cfg.items():
        if isinstance(v, type(cfg)):
            ret[k] = cfg2dict(v)
        else:
            ret[k] = v
    return ret
