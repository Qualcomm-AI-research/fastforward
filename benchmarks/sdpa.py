# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Benchmark PyTorch attention against FF math and memory-efficient variants.

Rows:
    MATH <dtype>: PyTorch SDPA forced to the MATH backend. Baseline for FF rows
        at the selected dtype; the FP16 row is the baseline for Flash.
    FLASH FP16: PyTorch SDPA forced to Flash Attention; skipped with a reason
        when unsupported.
    ff math: `scaled_dot_product_attention_math`.
    ff chunked: `scaled_dot_product_attention_mem_efficient`, chunked over query
        positions and heads.

Quantizers and dropout are disabled. FF keeps its default float32 upcasting.
Decode is noncausal, since the one-token query sees the whole KV cache.

Example:
    python -m benchmarks.sdpa --case long_prefill --variant chunked --query-chunk-size 64
"""

import argparse
import functools

from collections.abc import Mapping, Sequence

import torch

from torch.backends.cuda import SDPAParams, can_use_flash_attention, is_flash_attention_available
from torch.nn.attention import SDPBackend, sdpa_kernel
from typing_extensions import override

from benchmarks.utils import Benchmark, Candidate, Case, DType, Variant
from fastforward.nn.functional.custom.sdpa import (
    scaled_dot_product_attention_math,
    scaled_dot_product_attention_mem_efficient,
    sdpa_mem_efficient,
    sdpa_upcast,
)


class SDPABenchmark(Benchmark):
    """Compare attention variants with quantizers and dropout disabled."""

    # SDPA: (batch, heads, query_length, cache_length, head_dim); decode is noncausal.
    cases = {
        Case.SMOKE: (1, 2, 8, 8, 16),
        Case.PREFILL: (1, 8, 1024, 1024, 128),
        Case.LONG_PREFILL: (1, 8, 2048, 2048, 128),
        Case.DECODE: (1, 8, 1, 4096, 128),
    }

    default_dtype = DType.FLOAT16
    math_names = {
        DType.FLOAT32: "MATH FP32",
        DType.FLOAT16: "MATH FP16",
        DType.BFLOAT16: "MATH BF16",
    }
    flash_name = "FLASH FP16"
    variant_names = {Variant.MATH: "ff math", Variant.CHUNKED: "ff chunked"}

    @override
    def baseline_name(self, candidate_name: str, references: Mapping[str, Candidate]) -> str:
        """Compare Flash with FP16 MATH and FF with MATH at the selected dtype."""
        name = candidate_name.removeprefix("compiled ")
        if name == self.flash_name:
            return self.math_names[DType.FLOAT16]
        return name if name in references else self.math_names[self.args.dtype]

    @staticmethod
    def torch_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        is_causal: bool,
        backend: SDPBackend = SDPBackend.MATH,
    ) -> torch.Tensor:
        """Run PyTorch attention with only `backend` enabled.

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            is_causal: Whether to apply a causal mask.
            backend: SDPA backend to use.

        Returns:
            The attention output.
        """
        with sdpa_kernel(backend):
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, is_causal=is_causal
            )

    @staticmethod
    def flash_skip_reason(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, is_causal: bool
    ) -> str | None:
        """Check whether CUDA Flash Attention can run on these inputs.

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            is_causal: Whether a causal mask is applied.

        Returns:
            Why Flash Attention cannot run, or None if it can.
        """
        if query.device.type != "cuda":
            return "requires a CUDA device"
        if not is_flash_attention_available():
            return "unavailable in this PyTorch build"
        params = SDPAParams(query, key, value, None, 0.0, is_causal, False)
        if not can_use_flash_attention(params):
            return "unsupported CUDA device or input configuration"
        return None

    @override
    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add attention variant and query/head chunk-size flags."""
        Variant.add_argument(
            parser,
            "--variant",
            Variant.ALL,
            help_text="FastForward attention implementations to measure (default: %(default)s)",
        )
        parser.add_argument(
            "--query-chunk-size",
            type=int,
            default=128,
            help="maximum query positions per chunk in the FF chunked variant (default: %(default)s)",
        )
        parser.add_argument(
            "--head-chunk-size",
            type=int,
            default=4,
            help="maximum heads per chunk in the FF chunked variant (default: %(default)s)",
        )

    @override
    def run_case(self, name: Case, shape: tuple[int, ...]) -> None:
        """Prepare attention inputs and measure all variants."""
        args = self.args
        batch, heads, query_length, cache_length, head_dim = shape
        causal = name != Case.DECODE
        query = torch.randn(
            (batch, heads, query_length, head_dim), device=args.device, dtype=self.dtype
        )
        key = torch.randn(
            (batch, heads, cache_length, head_dim), device=args.device, dtype=self.dtype
        )
        value = torch.randn_like(key)
        reference = functools.partial(self.torch_attention, query, key, value, is_causal=causal)
        fp16_inputs = tuple(tensor.to(torch.float16) for tensor in (query, key, value))
        fp16_math = functools.partial(self.torch_attention, *fp16_inputs, is_causal=causal)
        references: dict[str, Candidate] = {self.math_names[args.dtype]: reference}
        references.setdefault(self.math_names[DType.FLOAT16], fp16_math)
        skip_reason = self.flash_skip_reason(*fp16_inputs, is_causal=causal)
        if skip_reason is None:
            references[self.flash_name] = functools.partial(
                self.torch_attention,
                *fp16_inputs,
                is_causal=causal,
                backend=SDPBackend.FLASH_ATTENTION,
            )
        ff_implementations: dict[str, Candidate] = {}
        for variant, function in (
            (Variant.MATH, scaled_dot_product_attention_math),
            (Variant.CHUNKED, scaled_dot_product_attention_mem_efficient),
        ):
            if args.variant in (Variant.ALL, variant):
                ff_implementations[self.variant_names[variant]] = functools.partial(
                    function, query, key, value, is_causal=causal, strict_quantization=False
                )
        label = f"{name}: Q={tuple(query.shape)}, KV={tuple(key.shape)}, dtype={args.dtype}, causal={causal}, chunks=({args.query_chunk_size}, {args.head_chunk_size}); baseline={self.math_names[args.dtype]}; ff upcast={sdpa_upcast.dtype}; quantizers disabled"
        with sdpa_mem_efficient(
            query_chunk_size=args.query_chunk_size, head_chunk_size=args.head_chunk_size
        ):
            self.benchmark(label, references, ff_implementations)
        if skip_reason is not None:
            print(f"{name}: {self.flash_name} skipped: {skip_reason}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the attention benchmark.

    Args:
        argv: CLI arguments; defaults to `sys.argv[1:]`.
    """
    SDPABenchmark(argv).run()


if __name__ == "__main__":
    main()
