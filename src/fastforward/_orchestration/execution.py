# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Run the instruction program of the specs of `layerwise_optimize` on the calibration data."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from typing import Any

import torch

from fastforward._orchestration.graph_module import GraphModule, SubgraphSpec, _sanitize_inputs
from fastforward._orchestration.instruction_engine import (
    InstructionEngine,
    InstructionPass,
    InstructionPasses,
    InstructionProgram,
    OffloadingStrategy,
    ProgramInputs,
    lifetime_management_pass,
    placement_pass,
)
from fastforward._orchestration.location import DeviceLocation
from fastforward._orchestration.scheduler import schedule
from fastforward._orchestration.targets import ModuleTargets, modules_of


def _batched(data: Iterable[Any], chunk_size: int) -> Iterator[tuple[Any, ...]]:
    """Lazily batch data, based on itertools.batched (Python 3.12+ only)."""
    chunk = iter(data)
    while batch := tuple(islice(chunk, chunk_size)):
        yield batch


def _chunked_inputs(
    data: Iterable[Any],
    chunk_size: int,
    input_names: Sequence[str],
) -> Iterator[ProgramInputs]:
    """Yield each group of calibration items as one program input.

    Each group goes through `_sanitize_inputs`, so items such as dicts bind to the inputs
    of the graph the same way as in a run without chunks.
    """
    for chunk in _batched(data, chunk_size):
        args, kwargs = _sanitize_inputs(input_names, (list(chunk),), {})
        yield ProgramInputs(args=args, kwargs=kwargs)


class _GraphExecutionContext:
    """Context manager that temporarily swaps a graph's execution program and engine.

    On enter, the graph's `_program` and `_engine` are replaced with the provided
    values. On exit, the original state is restored.

    Args:
        graph: The GraphModule whose execution state will be temporarily replaced.
        program: The program to install for the duration of the context.
        engine: The engine to install for the duration of the context.
    """

    def __init__(
        self,
        graph: GraphModule,
        program: InstructionProgram,
        engine: InstructionEngine,
    ) -> None:
        self._graph = graph
        self._original_program = graph._program
        self._original_engine = graph._engine
        graph._program = program
        graph._engine = engine

    def __enter__(self) -> GraphModule:
        return self._graph

    def __exit__(self, *args: Any) -> None:
        self._graph._program = self._original_program
        self._graph._engine = self._original_engine


class _ExecutionContext(_GraphExecutionContext):
    """Execution context that applies passes and executes the resulting program."""

    def __init__(
        self,
        graph: GraphModule,
        program: InstructionProgram,
        passes: list[InstructionPass] | None = None,
        offloading: OffloadingStrategy | None = None,
    ) -> None:
        all_passes = list(passes or [])
        if offloading is not None:
            all_passes.append(offloading.create_instruction_pass(graph))

        program = InstructionPasses.apply(program, all_passes)

        super().__init__(graph, program, InstructionEngine())


def weight_device(model: torch.nn.Module) -> DeviceLocation:
    """Return the first non-CPU device of a parameter of `model`, else CPU."""
    devices = (param.device for param in model.parameters() if param.device.type != "cpu")
    return DeviceLocation(next(devices, torch.device("cpu")))


def run(
    model: torch.nn.Module,
    graph: GraphModule,
    specs: Sequence[SubgraphSpec],
    data: Any,
    *,
    offloading: OffloadingStrategy | None,
    grad_checkpoint: ModuleTargets | None,
    chunk_size: int | None,
) -> None:
    """Schedule the program of `specs` on the reduced `graph`, and run it on `data`.

    The arguments after `data` are the fields of `OrchestrationConfig`.
    """
    checkpoint = [] if grad_checkpoint is None else modules_of(grad_checkpoint)(model)
    program = schedule(graph, specs, checkpoint=checkpoint, chunked=chunk_size is not None)

    passes: list[InstructionPass] = [lifetime_management_pass]
    if offloading is None:
        passes.append(placement_pass(weight_device(model)))

    with (
        torch.no_grad(),
        _ExecutionContext(graph, program, passes=passes, offloading=offloading),
    ):
        if chunk_size is None:
            graph(data)
        else:
            inputs = _chunked_inputs(data, chunk_size, graph.input_names)
            InstructionEngine().run_incrementally(graph._program, inputs)
