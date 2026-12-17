# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Validate the benchmark runner's internals and run the scripts' smoke cases.

Timing is stubbed, so tests do not depend on performance. Smoke tests run real
kernels on small CPU inputs; run with ``--include-slow`` to include them.
"""

import functools

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from benchmarks import linear, quantization, sdpa, utils


@pytest.fixture(autouse=True)
def _isolate_reports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep generated benchmark reports in the test's temporary directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _reset_compiler() -> Iterator[None]:
    """Isolate compiler caches before and after each benchmark test."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.fixture
def _fixed_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace timing with a deterministic sample while running actual candidates."""
    monkeypatch.setattr(
        utils,
        "Timer",
        lambda **_kwargs: SimpleNamespace(
            blocked_autorange=lambda **_args: SimpleNamespace(median=0.001)
        ),
    )


@pytest.mark.parametrize(
    ("implementation", "expected"),
    [
        (utils.Implementation.EAGER, ["reference", "ff", "eager"]),
        (utils.Implementation.COMPILED, ["reference", "compiled reference", "compiled ff"]),
        (
            utils.Implementation.ALL,
            ["reference", "ff", "eager", "compiled reference", "compiled ff"],
        ),
    ],
)
def test_candidates_follow_implementation_mode(
    implementation: utils.Implementation, expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eager references are always measured; eager-only paths are never compiled."""
    # GIVEN a reference, an FF candidate, and an eager-only candidate
    compiled: list[utils.Candidate] = []

    def compile_candidate(function: utils.Candidate, **_kwargs: Any) -> utils.Candidate:
        compiled.append(function)
        return function

    monkeypatch.setattr(torch, "compile", compile_candidate)
    eager = functools.partial(torch.zeros, 1)
    runner = quantization.QuantizationBenchmark(["--impl", str(implementation)])

    # WHEN selecting candidates
    selected = runner.candidates(
        {"reference": functools.partial(torch.ones, 1)},
        {"ff": functools.partial(torch.ones, 1)},
        eager_only={"eager": eager},
    )

    # THEN the rows match the mode and the eager-only path is not compiled
    assert list(selected) == expected
    assert eager not in compiled


def test_ff_rows_compare_with_first_reference() -> None:
    """References are their own baseline; FF rows use the first reference."""
    # GIVEN two references
    runner = linear.LinearBenchmark(["--device", "cpu"])
    references = dict.fromkeys(("QDQ linear", "linear FP16"), functools.partial(torch.ones, 1))

    # WHEN resolving baselines
    # THEN eager and compiled rows resolve to the same baseline
    assert runner.baseline_name("compiled linear FP16", references) == "linear FP16"
    assert runner.baseline_name("ff QDQ linear", references) == "QDQ linear"
    assert runner.baseline_name("compiled ff QDQ linear", references) == "QDQ linear"


def test_sdpa_baselines_depend_on_dtype() -> None:
    """Flash compares with FP16 MATH; FF compares with MATH at the selected dtype."""
    # GIVEN an FP32 SDPA run, whose FP16 MATH reference is listed first
    runner = sdpa.SDPABenchmark(["--device", "cpu", "--dtype", "float32"])
    references = dict.fromkeys(
        ("MATH FP16", "MATH FP32", runner.flash_name), functools.partial(torch.ones, 1)
    )

    # WHEN resolving baselines
    # THEN Flash uses FP16 MATH and FF rows use FP32 MATH
    assert runner.baseline_name("compiled " + runner.flash_name, references) == "MATH FP16"
    assert runner.baseline_name("ff chunked", references) == "MATH FP32"


@pytest.mark.parametrize("implementation", [utils.Implementation.EAGER, utils.Implementation.ALL])
@pytest.mark.parametrize("case", [utils.Case.ALL, utils.Case.SMOKE])
def test_runner_selects_cases(
    implementation: utils.Implementation, case: utils.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`all` skips smoke, and compiled runs reset the compiler before every case."""
    # GIVEN a runner whose case preparation and compiler resets are recorded
    runner = quantization.QuantizationBenchmark([
        "--case",
        str(case),
        "--impl",
        str(implementation),
    ])
    events: list[utils.Case | None] = []
    monkeypatch.setattr(torch.compiler, "reset", lambda: events.append(None))
    monkeypatch.setattr(runner, "run_case", lambda name, _shape: events.append(name))

    # WHEN running the selection
    runner.run()

    # THEN only the selected cases run, each preceded by a reset when compiling
    selected: list[utils.Case] = [name for name in runner.cases if name != utils.Case.SMOKE]
    if case == utils.Case.SMOKE:
        selected = [utils.Case.SMOKE]
    reset: list[None] = [] if implementation == utils.Implementation.EAGER else [None]
    assert events == [event for name in selected for event in (*reset, name)]


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:Dynamo detected a call to a .*lru_cache.*:UserWarning")
@pytest.mark.parametrize("implementation", ["eager", "compiled"])
@pytest.mark.parametrize(
    ("module", "options"),
    [
        (
            quantization,
            ["--dtype", "bfloat16", "--num-bits", "4", "--asymmetric", "--granularity", "block"],
        ),
        (linear, ["--dtype", "bfloat16", "--num-bits", "4"]),
        (sdpa, ["--query-chunk-size", "3", "--head-chunk-size", "1"]),
    ],
    ids=("quantization", "linear", "sdpa"),
)
def test_benchmark_scripts_run_smoke_case(
    module: Any, options: list[str], implementation: str, _fixed_timer: None
) -> None:
    """Run each script end to end on its smoke case with real kernels."""
    # GIVEN a tiny CPU case and a stubbed timer
    # WHEN running the public entry point
    # THEN every selected implementation runs without error
    module.main(["--case", "smoke", "--device", "cpu", "--impl", implementation, *options])
