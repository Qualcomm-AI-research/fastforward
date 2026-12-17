# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Shared CLI choices and lifecycle for the manual operation benchmarks."""

import argparse
import contextlib
import inspect
import math
import sys
import warnings

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TypeAlias, cast

import torch

from torch.utils.benchmark import Timer
from typing_extensions import override

from fastforward.quantization.affine import _ops

TensorOutput: TypeAlias = torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]
Candidate: TypeAlias = Callable[[], TensorOutput]


class Choice(str, Enum):
    """String enum with readable argparse choices on Python 3.10 and later."""

    @override
    def __str__(self) -> str:
        """Render the CLI token rather than the qualified enum member name."""
        return str(self.value)

    @classmethod
    def add_argument(
        cls,
        parser: argparse.ArgumentParser,
        flag: str,
        default: "Choice",
        *,
        help_text: str,
    ) -> None:
        """Register an option that parses directly into this enum.

        Args:
            parser: Parser to extend.
            flag: Option name, e.g. `--dtype`.
            default: Value used when the option is omitted.
            help_text: Help shown by `--help`.
        """
        parser.add_argument(flag, type=cls, choices=tuple(cls), default=default, help=help_text)


class Implementation(Choice):
    """Execution modes; every mode retains the eager references."""

    ALL = "all"
    EAGER = "eager"
    COMPILED = "compiled"


class DType(Choice):
    """Floating-point dtypes supported by the benchmark CLIs."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"


class Case(Choice):
    """Named workloads shared across operations; ALL excludes SMOKE."""

    ALL = "all"
    SMOKE = "smoke"
    LINEAR_WEIGHT = "linear_weight"
    MLP_WEIGHT = "mlp_weight"
    KV_CACHE = "kv_cache"
    DECODE = "decode"
    PREFILL = "prefill"
    MLP = "mlp"
    LONG_PREFILL = "long_prefill"


class Granularity(Choice):
    """How tensor elements share affine quantization parameters."""

    TENSOR = "tensor"
    CHANNEL = "channel"
    BLOCK = "block"


class Phase(Choice):
    """Affine forward and backward selections."""

    FORWARD = "forward"
    BACKWARD = "backward"
    BOTH = "both"


class Variant(Choice):
    """FastForward attention implementations."""

    ALL = "all"
    MATH = "math"
    CHUNKED = "chunked"


class Benchmark(ABC):
    """Parse, prepare, and measure an operation's selected cases.

    Subclasses define `cases` and implement `run_case`. Preparation and
    compilation run before timing.

    Attributes:
        cases: Input shape for each workload the script supports.
        default_dtype: Value of `--dtype` when the option is omitted.
    """

    cases: Mapping[Case, tuple[int, ...]]
    default_dtype = DType.FLOAT32

    # Unwrap once, outside tracing; staticmethod prevents instance binding.
    _quantize = staticmethod(inspect.unwrap(_ops.affine_static_quantize_op))
    _dequantize = staticmethod(inspect.unwrap(_ops.affine_dequantize_op))

    def __init__(self, argv: Sequence[str] | None = None) -> None:
        """Parse the CLI and resolve the dtype.

        Args:
            argv: CLI arguments; defaults to `sys.argv[1:]`.
        """
        self.args = self._init_arg_parser(argv)
        self.dtype: torch.dtype = getattr(torch, self.args.dtype)

    def _init_arg_parser(self, argv: Sequence[str] | None) -> argparse.Namespace:
        """Build the shared CLI, extend it with `add_arguments`, and parse `argv`.

        Args:
            argv: CLI arguments; defaults to `sys.argv[1:]`.

        Returns:
            The parsed options.

        Raises:
            ValueError: If `--min-run-time` is not positive and finite.
        """
        parser = argparse.ArgumentParser(
            description=inspect.getdoc(sys.modules[type(self).__module__]),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument(
            "--device",
            type=torch.device,
            default="cuda" if torch.cuda.is_available() else "cpu",
            help="device used for inputs and execution (default: %(default)s)",
        )
        parser.add_argument(
            "--case",
            type=Case,
            choices=(Case.ALL, *self.cases),
            default=Case.ALL,
            help="workload to run; all excludes smoke (default: %(default)s)",
        )
        parser.add_argument(
            "--min-run-time",
            type=float,
            default=1.0,
            help="minimum sampling time in seconds per row, excluding compilation (default: %(default)s)",
        )
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        script = Path(inspect.getfile(type(self))).stem
        parser.add_argument(
            "--output",
            type=Path,
            default=Path("benchmarks/results") / f"{script}-{timestamp}.md",
            help="Markdown report path; append if it exists (default: timestamped file in benchmarks/results/)",
        )
        parser.add_argument(
            "--num-bits",
            type=int,
            choices=(4, 8),
            default=8,
            help="affine quantization bit width; ignored by SDPA (default: %(default)s)",
        )

        DType.add_argument(
            parser,
            "--dtype",
            self.default_dtype,
            help_text="floating-point dtype for inputs and parameters (default: %(default)s)",
        )
        Implementation.add_argument(
            parser,
            "--impl",
            Implementation.ALL,
            help_text="execution modes to measure; eager references are always included (default: %(default)s)",
        )
        self.add_arguments(parser)

        args = parser.parse_args(argv)

        if not math.isfinite(args.min_run_time) or args.min_run_time <= 0:
            msg = f"min_run_time = {args.min_run_time}, but must be positive and finite"
            raise ValueError(msg)

        return args

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add operation-specific options; does nothing by default.

        Args:
            parser: Parser holding the shared options.
        """

    def run(self) -> None:
        """Run the selected cases, resetting compiler caches before each one."""
        # FF's can_support_bitwidth is lru_cache-wrapped; Dynamo traces through the
        # cache, which is harmless for this pure dtype check.
        warnings.filterwarnings(
            "ignore",
            message="Dynamo detected a call to a `functools.lru_cache`",
            category=UserWarning,
        )
        # Dynamo before PyTorch 2.15 instantiates autograd.Function itself when
        # tracing STE functions; the warning is internal to PyTorch.
        warnings.filterwarnings(
            "ignore",
            message="<class 'torch.autograd.function.Function'> should not be instantiated",
            category=DeprecationWarning,
        )
        torch.manual_seed(0)
        for name, shape in self.cases.items():
            if self.args.case not in (Case.ALL, name) or (
                self.args.case == Case.ALL and name == Case.SMOKE
            ):
                continue
            if self.args.impl != Implementation.EAGER:
                torch.compiler.reset()
            self.run_case(name, shape)

    @abstractmethod
    def run_case(self, name: Case, shape: tuple[int, ...]) -> None:
        """Prepare inputs for one case and call `benchmark`.

        Args:
            name: Workload being run.
            shape: Input shape from `cases`.
        """

    @staticmethod
    def tile_size(data: torch.Tensor, granularity: Granularity, *, axis: int = 0) -> torch.Size:
        """Return the tile size for a quantization granularity.

        Args:
            data: Tensor to quantize.
            granularity: Whole tensor, one channel, or a last-axis block of up to 128 elements.
            axis: Channel axis for `Granularity.CHANNEL`.

        Returns:
            Tile size accepted by the affine quantization ops.
        """
        if granularity == Granularity.TENSOR:
            return data.shape
        if granularity == Granularity.CHANNEL:
            return torch.Size(1 if i == axis else size for i, size in enumerate(data.shape))
        return torch.Size([1] * (data.ndim - 1) + [min(128, data.shape[-1])])

    @classmethod
    def reference_qdq(
        cls,
        data: torch.Tensor,
        scale: torch.Tensor,
        tile_size: torch.Size,
        num_bits: int,
        *,
        offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Quantize, then dequantize, with the unfused affine ops.

        Args:
            data: Tensor to quantize.
            scale: One scale per tile.
            tile_size: Tile size from `tile_size`.
            num_bits: Quantization bit width.
            offset: One offset per tile, or None for symmetric quantization.

        Returns:
            The dequantized tensor.
        """
        quantized = cls._quantize(data, scale, tile_size, num_bits, None, offset)
        return cast(torch.Tensor, cls._dequantize(quantized, scale, tile_size, offset, None))

    def candidates(
        self,
        references: Mapping[str, Candidate],
        ff_implementations: Mapping[str, Candidate],
        *,
        eager_only: Mapping[str, Candidate] | None = None,
    ) -> dict[str, Candidate]:
        """Select the rows to measure for the `--impl` mode.

        Eager references are always kept. Compiled rows are named `compiled <name>`.

        Args:
            references: PyTorch baselines.
            ff_implementations: FastForward candidates.
            eager_only: Candidates that cannot be compiled.

        Returns:
            Candidates by row label, in report order.
        """
        selected = dict(references)
        if self.args.impl != Implementation.COMPILED:
            selected.update(ff_implementations)
            selected.update(eager_only or {})
        if self.args.impl != Implementation.EAGER:
            for name, function in {**references, **ff_implementations}.items():
                selected["compiled " + name] = torch.compile(function, fullgraph=True)
        return selected

    def baseline_name(self, candidate_name: str, references: Mapping[str, Candidate]) -> str:
        """Return the reference that a row is compared with.

        Args:
            candidate_name: Row label, with or without the `compiled ` prefix.
            references: PyTorch baselines passed to `benchmark`.

        Returns:
            The row's own name for references, otherwise the first reference.
        """
        name = candidate_name.removeprefix("compiled ")
        return name if name in references else next(iter(references))

    def benchmark(
        self,
        label: str,
        references: Mapping[str, Candidate],
        ff_implementations: Mapping[str, Candidate],
        *,
        eager_only: Mapping[str, Candidate] | None = None,
    ) -> None:
        """Measure each candidate, print the table, and append it to `--output`.

        Each row gets three warm-up calls, then a median time on one CPU thread.
        On CUDA, the extra peak memory of one call is also recorded. Outputs are
        not checked; correctness is tested in `tests/`.

        Args:
            label: Heading printed above the table.
            references: PyTorch baselines.
            ff_implementations: FastForward candidates.
            eager_only: Candidates that cannot be compiled.
        """
        selected = self.candidates(references, ff_implementations, eager_only=eager_only)
        device = self.args.device
        device_context = (
            torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        )
        # Set the thread count before warm-up: changing it later would recompile
        # every compiled candidate inside the timed region.
        torch.set_num_threads(1)
        with device_context, torch.no_grad():
            measurements: dict[str, tuple[float, int | None]] = {}
            for name, function in selected.items():
                for _ in range(3):
                    function()
                elapsed = Timer(stmt="function()", globals={"function": function})
                median = elapsed.blocked_autorange(min_run_time=self.args.min_run_time).median
                peak = None
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    allocated = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    output = function()
                    torch.cuda.synchronize(device)
                    peak = torch.cuda.max_memory_allocated(device) - allocated
                    del output
                measurements[name] = (median, peak)

        hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        lines = [
            f"\n{label}; PyTorch {torch.__version__}; {device} ({hardware}); CPU threads=1\n",
            "| Implementation | Baseline | Median (ms) | Extra peak (MiB) | Speedup vs baseline | Speedup vs compiled baseline |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for name, (median, peak) in measurements.items():
            baseline = self.baseline_name(name, references)
            baseline_time = measurements[baseline][0]
            compiled_time = measurements.get("compiled " + baseline, (None, None))[0]
            memory = "-" if peak is None else f"{peak / 2**20:.2f}"
            compiled_speedup = "-" if compiled_time is None else f"{compiled_time / median:.2f}x"
            lines.append(
                f"| {name} | {baseline} | {median * 1000:.4f} | {memory} | {baseline_time / median:.2f}x | {compiled_speedup} |"
            )
        report = "\n".join(lines) + "\n"
        print(report, end="")
        self.args.output.parent.mkdir(parents=True, exist_ok=True)
        with self.args.output.open("a", encoding="utf-8") as output_file:
            output_file.write(report)
