# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Benchmark quantized linear against an equivalent PyTorch QDQ composition.

Rows:
    QDQ linear: QDQ on input and weight, `torch.nn.functional.linear`, then QDQ
        on the output. Baseline for the FF rows.
    linear FP16: unquantized FP16 linear, an independent baseline.
    ff QDQ linear: bias-free `QuantizedLinear` with fused QDQ.
    ff QuantizedTensor linear: the same module with `QuantizedTensor` dispatch;
        eager only.

Input and output are quantized per tensor and weights per output channel, with
scales calibrated once before timing. Weights are quantized on every call, so
timings do not reflect integer deployment GEMMs.

Example:
    python -m benchmarks.linear --case decode --dtype bfloat16
"""

import functools

from collections.abc import Sequence
from typing import cast

import torch

from typing_extensions import override

import fastforward as ff

from benchmarks.utils import Benchmark, Case, DType, Granularity


class LinearBenchmark(Benchmark):
    """Compare calibrated bias-free linear using fused QDQ and QuantizedTensor."""

    default_dtype = DType.FLOAT16

    # Linear: (tokens, in_features, out_features).
    cases = {
        Case.SMOKE: (2, 32, 16),
        Case.DECODE: (1, 4096, 4096),
        Case.PREFILL: (128, 4096, 4096),
        Case.MLP: (128, 4096, 14336),
    }

    @classmethod
    def reference(
        cls,
        data: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_scale: torch.Tensor,
        num_bits: int,
    ) -> torch.Tensor:
        """Run QDQ on the input and weight, then linear, then QDQ on the output.

        Args:
            data: Input activations.
            weight: Linear weight.
            input_scale: Per-tensor input scale.
            weight_scale: Per-channel weight scales.
            output_scale: Per-tensor output scale.
            num_bits: Quantization bit width.

        Returns:
            The dequantized output.
        """
        data = cls.reference_qdq(data, input_scale, data.shape, num_bits)
        weight = cls.reference_qdq(
            weight, weight_scale, cls.tile_size(weight, Granularity.CHANNEL), num_bits
        )
        output = torch.nn.functional.linear(data, weight)
        return cls.reference_qdq(output, output_scale, output.shape, num_bits)

    @override
    def run_case(self, name: Case, shape: tuple[int, ...]) -> None:
        """Calibrate a QuantizedLinear and measure each execution path."""
        args = self.args
        tokens, in_features, out_features = shape
        data = torch.randn((tokens, in_features), device=args.device, dtype=self.dtype)
        module = ff.nn.QuantizedLinear(
            in_features, out_features, bias=False, device=args.device, dtype=self.dtype
        )
        quantizers: dict[str, ff.nn.LinearQuantizer] = {}
        for attribute, granularity in (
            ("input_quantizer", ff.PerTensor()),
            ("weight_quantizer", ff.PerChannel(0)),
            ("output_quantizer", ff.PerTensor()),
        ):
            quantizer = ff.nn.LinearQuantizer(
                args.num_bits,
                granularity=granularity,
                allow_one_sided=False,
                param_dtype=self.dtype,
                device=args.device,
            )
            quantizers[attribute] = quantizer
            setattr(module, attribute, quantizer)
        with (
            torch.no_grad(),
            ff.strict_quantization(False),
            ff.estimate_ranges(module, ff.range_setting.running_minmax),
        ):
            module(data)
        reference = functools.partial(
            self.reference,
            data,
            module.weight,
            quantizers["input_quantizer"].scale,
            quantizers["weight_quantizer"].scale,
            quantizers["output_quantizer"].scale,
            args.num_bits,
        )
        fp16_linear = functools.partial(
            torch.nn.functional.linear,
            data.to(torch.float16),
            module.weight.detach().to(torch.float16),
        )

        def quantized_tensor() -> torch.Tensor:
            """Run the module with QuantizedTensor dispatch and dequantize the output."""
            with ff.qdq_mode(False), ff.strict_quantization(True):
                return cast(ff.QuantizedTensor, module(data)).dequantize()

        label = f"{name}: tokens={tokens}, weight=({out_features}, {in_features}), dtype={args.dtype}, bits={args.num_bits}; ff uses fused QDQ"
        with ff.qdq_mode(True), ff.strict_quantization(False), ff.flags.compiled_quant_funcs(False):
            self.benchmark(
                label,
                {"QDQ linear": reference, "linear FP16": fp16_linear},
                {"ff QDQ linear": functools.partial(module, data)},
                eager_only={"ff QuantizedTensor linear": quantized_tensor},
            )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the linear benchmark.

    Args:
        argv: CLI arguments; defaults to `sys.argv[1:]`.
    """
    LinearBenchmark(argv).run()


if __name__ == "__main__":
    main()
