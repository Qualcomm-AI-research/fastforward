# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""The settings of `layerwise_optimize`."""

from __future__ import annotations

import dataclasses

from collections.abc import Sequence
from typing import Any

import torch

from fastforward._orchestration.graph_module import GraphModule, SubgraphSpec
from fastforward._orchestration.instruction_engine import OffloadingStrategy
from fastforward._orchestration.targets import ModuleTargets


@dataclasses.dataclass(frozen=True, kw_only=True)
class OrchestrationConfig:
    """How `layerwise_optimize` configures any orchestration optimization.

    `layerwise_optimize` calls `resolve` before it runs, and runs with the config that it
    returns.

    Args:
        offloading: Where weights and activations rest between uses. `None` keeps the
            weights where they are, and runs each call on the device of the weights: the
            first non-CPU device of a parameter, else CPU. See also `Offload`.

        grad_checkpoint: The modules for which gradient checkpointing is active: a module
            type, a module instance, an mpath query such as `ff.mpath.query("**/layers/*")`,
            or a sequence of them. A module that encloses no target is ignored.

        chunk_size: The number of calibration items grouped into each model input.
            When set, `data` is consumed lazily and the chunk-wise part of the
            instruction program runs once for each group. The same register is retained
            between groups, allowing operations to accumulate results across the full
            dataset. The remaining instructions, including the final optimization, run
            once after all groups have been processed.

    Raises:
        ValueError: If `chunk_size` is less than one.
    """

    offloading: OffloadingStrategy | None = None
    grad_checkpoint: ModuleTargets | None = None
    chunk_size: int | None = None

    def __post_init__(self) -> None:
        if self.chunk_size is not None and self.chunk_size < 1:
            msg = f"chunk_size must be at least one, got {self.chunk_size}."
            raise ValueError(msg)

    def resolve(
        self,
        model: torch.nn.Module,
        graph: GraphModule,
        specs: Sequence[SubgraphSpec],
        data: Any,
    ) -> OrchestrationConfig:
        """Return the config for `specs` on `model` and `data`: this config.

        Args:
            model: The model to optimize.
            graph: The graph of `model`, reduced to the regions of `specs`.
            specs: The specs of the algorithms.
            data: The calibration data.

        Returns:
            This config.

        Raises:
            TypeError: If `chunk_size` is set and `data` is one tensor.
        """
        del model, graph, specs
        if self.chunk_size is not None and isinstance(data, torch.Tensor):
            # Without chunks a tensor is one batch, so chunking it along its rows would differ.
            msg = "Cannot chunk one tensor. Pass an iterable of batches, or do not set chunk_size."
            raise TypeError(msg)
        return self
