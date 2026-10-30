# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import dataclasses

from collections.abc import Sequence
from typing import Any, cast

import torch


@dataclasses.dataclass
class FFQuantizerSpec:
    """FF specific quantization spec used during ONNX metadata export."""

    num_bits: int
    scale: torch.Tensor
    offset: torch.Tensor
    symmetric: bool
    tile_size: tuple[int, ...] | None = None
    data_shape: tuple[int, ...] | None = None


def _ff_quantizer_spec(
    node: torch.fx.Node, quant_params: dict[str, torch.Tensor]
) -> FFQuantizerSpec:
    """Get ff specific quantization spec for `node`."""
    if node.target is not torch.ops.fastforward.affine_static_quantize.default:  # type: ignore[misc,unused-ignore]
        msg = f"Unsupported target: {node.target}"
        raise NotImplementedError(msg)

    # data, scale, tile_size, num_bits, _output_dtype, offset = node.args
    data = _ff_op_argument(node, "data")
    scale = _ff_op_argument(node, "scale")
    tile_size = _ff_op_argument(node, "tile_size")
    num_bits = _ff_op_argument(node, "num_bits")
    _output_dtype = _ff_op_argument(node, "output_dtype")
    offset = _ff_op_argument(node, "offset")

    assert isinstance(scale, torch.fx.Node)
    assert isinstance(offset, torch.fx.Node)
    scale_value = quant_params[scale.name]
    offset_value = quant_params[offset.name]
    symmetric = _is_symmetric_offset(offset_value)

    if not isinstance(num_bits, (int, float)):
        msg = f"Expected number num_bits, got {type(num_bits)}"
        raise TypeError(msg)
    num_bits = float(num_bits)
    if not num_bits.is_integer():
        msg = f"Cannot export non-integer bitwidths, found {num_bits}"
        raise ValueError(msg)

    if not symmetric:
        offset_value = 2 ** (num_bits - 1) - offset_value

    tile_size_tuple: tuple[int, ...] | None = None
    if isinstance(tile_size, torch.Size):
        tile_size_tuple = tuple(int(dim) for dim in tile_size)
    elif isinstance(tile_size, (tuple, list)):
        if not all(isinstance(dim, int) for dim in tile_size):
            msg = f"Expected integer tile_size values, found {tile_size}"
            raise TypeError(msg)
        int_tile_size = cast(Sequence[int], tile_size)
        tile_size_tuple = tuple(int_tile_size)

    data_shape_tuple: tuple[int, ...] | None = None
    if isinstance(data, torch.fx.Node):
        meta = data.meta
        if isinstance(meta, dict):
            tensor_meta: Any = meta.get("tensor_meta")
            shape = getattr(tensor_meta, "shape", None)
            if shape is not None:
                data_shape_tuple = tuple(int(dim) for dim in shape)

    return FFQuantizerSpec(
        num_bits=int(num_bits),
        scale=scale_value,
        offset=offset_value,
        symmetric=symmetric,
        tile_size=tile_size_tuple,
        data_shape=data_shape_tuple,
    )


def _ff_op_argument(node: torch.fx.Node, name: str) -> Any:
    """Return argument `name` of an FF op node, falling back to its schema default."""
    op = cast(torch._ops.OpOverload, node.target)
    for index, argument in enumerate(op._schema.arguments):
        if argument.name != name:
            continue
        if index < len(node.args):
            return node.args[index]
        if name in node.kwargs:
            return node.kwargs[name]
        if argument.has_default_value():
            return argument.default_value
        break
    msg = f"{node.target} has no value for argument '{name}'"
    raise ValueError(msg)


def _is_symmetric_offset(offset: torch.Tensor | float) -> bool:
    match offset:
        case float():
            return offset == 0.0
        case torch.Tensor():
            return bool((offset == 0.0).all())
