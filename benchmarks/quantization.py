# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Benchmark affine QDQ forward and backward on weight and KV-cache tensors.

Rows:
    Q, D: separate quantize and dequantize ops, bypassing FF dispatch.
    ff QDQ: FF's fused `affine_static_qdq_op`.
    backward: `affine_quantize_backward_op`, bypassing FF dispatch.
    ff backward: `affine_quantize_backward_op` through FF dispatch.

Scales are fixed at 2^-4. Channel granularity uses one scale per weight row or
KV-cache head. Backward timing excludes autograd graph construction.

Example:
    python -m benchmarks.quantization --case kv_cache --granularity block --num-bits 4
"""

import argparse
import functools
import inspect

from collections.abc import Sequence

import torch

from typing_extensions import override

import fastforward as ff

from benchmarks.utils import Benchmark, Case, Granularity, Phase
from fastforward.quantization.affine import _ops


class QuantizationBenchmark(Benchmark):
    """Compare separate affine QDQ and backward references with FF dispatch."""

    cases = {
        Case.SMOKE: (8, 32),
        Case.LINEAR_WEIGHT: (4096, 4096),
        Case.MLP_WEIGHT: (14336, 4096),
        Case.KV_CACHE: (1, 8, 2048, 128),
    }

    _backward_reference = staticmethod(inspect.unwrap(_ops.affine_quantize_backward_op))

    @override
    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add the phase, granularity, and asymmetric options."""
        Phase.add_argument(
            parser,
            "--phase",
            Phase.BOTH,
            help_text="measure QDQ forward, affine backward, or both (default: %(default)s)",
        )
        Granularity.add_argument(
            parser,
            "--granularity",
            Granularity.CHANNEL,
            help_text="share scales per tensor, per channel, or in last-axis blocks of up to 128 elements (default: %(default)s)",
        )
        parser.add_argument(
            "--asymmetric",
            action="store_true",
            help="use an affine offset of 3 (default: symmetric quantization)",
        )

    @override
    def run_case(self, name: Case, shape: tuple[int, ...]) -> None:
        """Prepare scales, offsets, and gradients, then measure the selected phases."""
        args = self.args
        data = torch.randn(shape, device=args.device, dtype=self.dtype)
        tile_size = self.tile_size(data, args.granularity, axis=0 if data.ndim == 2 else 1)
        num_parameters = data.numel() // tile_size.numel()
        scale = torch.full((num_parameters,), 2**-4, device=args.device, dtype=self.dtype)
        offset = torch.full_like(scale, 3.0) if args.asymmetric else None
        label = f"{name}: shape={shape}, dtype={args.dtype}, {args.granularity}, bits={args.num_bits}, asymmetric={args.asymmetric}"
        with ff.flags.compiled_quant_funcs(False):
            if args.phase != Phase.BACKWARD:
                reference = functools.partial(
                    self.reference_qdq, data, scale, tile_size, args.num_bits, offset=offset
                )
                fused = functools.partial(
                    _ops.affine_static_qdq_op, data, scale, tile_size, args.num_bits, None, offset
                )
                self.benchmark(
                    label + ", QDQ forward",
                    {"Q, D": reference},
                    {"ff QDQ": fused},
                )
            if args.phase != Phase.FORWARD:
                arguments = (data, torch.randn_like(data), scale, tile_size, args.num_bits, offset)
                reference = functools.partial(self._backward_reference, *arguments)
                backward = functools.partial(_ops.affine_quantize_backward_op, *arguments)
                self.benchmark(
                    label + ", affine backward",
                    {"backward": reference},
                    {"ff backward": backward},
                )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the quantization benchmark.

    Args:
        argv: CLI arguments; defaults to `sys.argv[1:]`.
    """
    QuantizationBenchmark(argv).run()


if __name__ == "__main__":
    main()
