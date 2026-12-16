# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Layer-wise optimization of a model with `layerwise_optimize`.

The orchestration schedules the data that each algorithm reads, and runs the program. It
also places the data: each run has one compute device, the `compute` device of `Offload`,
else the first non-CPU device of a parameter of the model.

## Not supported

* Multi-GPU: a model with weights on more than one GPU, for example one loaded with a
  `device_map`. All calls of a run go to one compute device.
* Transforms, for example rotations such as Hadamard.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.utils._pytree as pytree

from fastforward._orchestration.algorithm import Algorithm, not_an_algorithm, subgraph_specs
from fastforward._orchestration.algorithm import AlgorithmGroup as AlgorithmGroup
from fastforward._orchestration.algorithm import algorithm as algorithm
from fastforward._orchestration.algorithm import data as data
from fastforward._orchestration.algorithm import target as target
from fastforward._orchestration.config import OrchestrationConfig as OrchestrationConfig
from fastforward._orchestration.data_flow import FlowOp as FlowOp
from fastforward._orchestration.data_flow import Gradient as Gradient
from fastforward._orchestration.data_flow import InputActivations as InputActivations
from fastforward._orchestration.data_flow import ModelOutputs as ModelOutputs
from fastforward._orchestration.data_flow import OutputActivations as OutputActivations
from fastforward._orchestration.execution import run, weight_device
from fastforward._orchestration.graph_module import GraphModule, reduce_resolution
from fastforward._orchestration.instruction_engine import ActivationBundle as ActivationBundle
from fastforward._orchestration.instruction_engine import Offload as Offload
from fastforward._orchestration.targets import NoTargetsFound as NoTargetsFound
from fastforward._orchestration.trace import trace

__all__ = ["layerwise_optimize"]


def layerwise_optimize(
    model: torch.nn.Module,
    data: Any,
    algorithm: Algorithm | AlgorithmGroup,
    *,
    config: OrchestrationConfig = OrchestrationConfig(),
    graph: GraphModule | None = None,
    sample_args: tuple[Any, ...] = (),
    sample_kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Run layer-wise optimization on a model.

    Traces the model, resolves targets, reduces the graph to the optimization path,
    schedules an instruction program, applies passes, and executes with optional offloading.

    When `graph` is None the model is traced, which needs one example input: give it through
    `sample_args`, `sample_kwargs`, or both.

    The orchestration assumes that a forward of the model has no side effects: the same inputs
    and weights always give the same outputs. Stateful objects, such as a KV cache, break this
    assumption and can silently give wrong results. Disable them before optimization.

    The orchestration runs under `torch.no_grad`. To capture gradients, enable them at the
    algorithm level with `@torch.enable_grad()`, or at the data level with a data flow that
    has `torch.enable_grad()` as its context manager, for example
    `InputActivations(torch.enable_grad())`. The forward passes for that flow then build
    an autograd graph. See `fastforward._orchestration.data_flow` for data flows.

    Args:
        model: The model to optimize.
        data: Calibration data to run through the model.
        algorithm: The algorithm to run, see `ff.Algorithm` and `ff.orchestration.algorithm`,
            or a group of algorithms that `|` joins. Two algorithms must target equal,
            disjoint or nested regions. In a nested pair, the outer region must be a module.
            If an algorithm targets a module, the algorithms on that module and on the regions
            in it run in group order. The modules run one after the other, in graph order.
            Each algorithm must target at least one region of `model`. If not, the run stops
            before it traces the model or changes a weight. `algorithm.orchestrate` changes
            the target and the data flows.
        config: Orchestration settings (offloading strategy, gradient checkpointing, chunk size).
        graph: Pre-built GraphModule (traces model if None).
        sample_args: Positional example inputs for tracing.
        sample_kwargs: Keyword example inputs for tracing.

    Raises:
        TypeError: If `algorithm` is not an `Algorithm` or an `AlgorithmGroup`, if `graph` is
            None and no example input is given, if `graph` and an example input are both
            given, or if `config.chunk_size` is set and `data` is one tensor.
        ValueError: If `config.chunk_size` is set and an algorithm cannot run on chunks of
            the data, or no algorithm reads any data. Also if two algorithms target regions
            that are not equal, disjoint or nested, or if the outer region of a nested pair is
            not a module.
        NoTargetsFound: If the target of an algorithm matches no regions of `model`.
    """
    match algorithm:
        case AlgorithmGroup():
            algorithms = algorithm.algorithms
        case Algorithm():
            algorithms = (algorithm,)
        case _:
            raise not_an_algorithm(algorithm, "an Algorithm or an AlgorithmGroup")

    # (1) Trace if no static graph provided
    has_sample = bool(sample_args) or bool(sample_kwargs)
    if graph is None and not has_sample:
        msg = (
            "layerwise_optimize needs an example input to trace the model. Pass sample_args "
            "and/or sample_kwargs, or pass an already traced graph through graph=."
        )
        raise TypeError(msg)
    if graph is not None and has_sample:
        msg = "Cannot combine graph= with sample_args/sample_kwargs."
        raise TypeError(msg)

    sample_kwargs = sample_kwargs or {}

    # Resolve the targets on the module tree first, so that a target without regions fails
    # before the trace.
    optimization_specs = subgraph_specs(model, algorithms)

    if graph is None:
        # Export runs the model on the example input, so it must be where the weights are.
        device = weight_device(model).device
        sample_args, sample_kwargs = pytree.tree_map_only(
            torch.Tensor, lambda tensor: tensor.to(device), (sample_args, dict(sample_kwargs))
        )
        graph = trace(model, *sample_args, **sample_kwargs)

    # (2) Reduce graph to the targets
    graph, optimization_specs = reduce_resolution(graph, optimization_specs)
    config = config.resolve(model, graph, optimization_specs, data)

    # (3) Schedule the program, and run it
    run(
        model,
        graph,
        optimization_specs,
        data,
        offloading=config.offloading,
        grad_checkpoint=config.grad_checkpoint,
        chunk_size=config.chunk_size,
    )
