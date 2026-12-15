# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

from typing import cast

import fastforward as ff
import pytest
import torch

from fastforward.quantization.affine import StaticAffineQuantParams
from fastforward.quantized_tensor import QuantizedTensor


@pytest.mark.parametrize(
    "granularity",
    [
        ff.PerTensor(),
        ff.PerChannel(0),
        ff.PerChannel(1),
        ff.PerChannel(-1),
        ff.PerTile((4, 4)),
        ff.PerTile((8, 4)),
        ff.PerTile((16, 1)),
        ff.PerTile((2, 16)),
    ],
)
def test_dynamic_linear_quantizer(
    granularity: ff.granularity.Granularity, _seed_prngs: int
) -> None:
    num_bits = 4
    static_quantizer = ff.nn.LinearQuantizer(
        num_bits=num_bits, granularity=granularity, symmetric=False
    )
    dynamic_quantizer = ff.nn.DynamicLinearQuantizer(num_bits=num_bits, granularity=granularity)

    input = torch.randn((16, 16))
    with ff.estimate_ranges(static_quantizer, ff.range_setting.running_minmax):
        static_quantizer(input)

    expected = static_quantizer(input).dequantize()
    actual = dynamic_quantizer(input).dequantize()

    torch.testing.assert_close(actual, expected)

    # Test backwards pass
    input_with_backwards = torch.nn.Parameter(input)
    expected = static_quantizer(input_with_backwards).dequantize()
    (expected**2).sum().backward()
    assert input_with_backwards.grad is not None
    expected_grad = input_with_backwards.grad.clone()

    input_with_backwards.grad = None
    actual = dynamic_quantizer(input_with_backwards).dequantize()
    (actual**2).sum().backward()
    torch.testing.assert_close(input_with_backwards.grad, expected_grad)


def test_dynamic_linear_quantizer_symmetric_uses_symmetric_grid(_seed_prngs: int) -> None:
    input = torch.randn((16, 16))

    quantizer = ff.nn.DynamicLinearQuantizer(
        num_bits=4, granularity=ff.PerTensor(), symmetric=True, allow_one_sided=False
    )
    actual = quantizer(input).dequantize()

    static_quantizer = ff.nn.LinearQuantizer(
        num_bits=4,
        granularity=ff.PerTensor(),
        symmetric=True,
        allow_one_sided=False,
    )
    with ff.estimate_ranges(static_quantizer, ff.range_setting.running_minmax):
        static_quantizer(input)
    expected = static_quantizer(input).dequantize()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("round_offset", [True, False])
def test_dynamic_linear_quantizer_round_offset(round_offset: bool) -> None:
    # GIVEN a dynamic quantizer and data that is not aligned with an integer grid
    data = torch.tensor([[-1.3, 0.2, 2.7, 1.1], [0.4, 0.9, 3.3, 5.1]])
    quantizer = ff.nn.DynamicLinearQuantizer(
        num_bits=4, granularity=ff.PerChannel(0), round_offset=round_offset
    )

    # WHEN quantizing the data
    quantized = quantizer(data)
    assert isinstance(quantized, QuantizedTensor)
    quant_args = quantized.quant_args()
    assert isinstance(quant_args, StaticAffineQuantParams)
    assert isinstance(quant_args.offset, torch.Tensor)

    # THEN the inferred offset is an integer iff it is rounded
    assert torch.equal(quant_args.offset, quant_args.offset.round()) == round_offset

    # AND the minimum of each row is only reproduced exactly when the offset is not rounded
    row_min_error = (quantized.dequantize().min(dim=1).values - data.min(dim=1).values).abs()
    if round_offset:
        assert (row_min_error > 1e-3).any()
    else:
        torch.testing.assert_close(
            row_min_error, torch.zeros_like(row_min_error), atol=1e-5, rtol=0
        )


def test_dynamic_linear_quantizer_with_parameter_inference_fn_keeps_round_offset() -> None:
    # GIVEN a dynamic quantizer with custom parameter inference and a fractional offset
    def infer(
        params: ff.quantization.affine.DynamicAffineQuantParams,
        data: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del params, data
        return torch.tensor([0.5]), torch.tensor([0.4])

    quantizer = ff.nn.DynamicLinearQuantizer(
        num_bits=4, parameter_inference_fn=infer, round_offset=False
    )
    data = torch.linspace(-2, 2, 9)

    # WHEN quantizing the data
    quantized = cast(QuantizedTensor, quantizer(data))

    # THEN the offset is used as-is
    expected = torch.clamp(torch.round(data / 0.5 - 0.4), -8, 7)
    torch.testing.assert_close(quantized.raw_data, expected)
