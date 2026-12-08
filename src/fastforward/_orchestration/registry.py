# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Maps algorithms to the torch modules they target.

We provide some default mappings at the end of this file.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import operator

from collections.abc import Callable, Generator, Sequence
from typing import Any, Iterator, Mapping, TypeAlias

import torch

import fastforward as ff

from fastforward import mpath
from fastforward._orchestration.data_flow import (
    FlowInput,
    FlowOp,
    Gradient,
    InputActivations,
    ModelOutputs,
)
from fastforward._orchestration.graph_module import SubgraphSpec
from fastforward._orchestration.targets import RegionsOf, TargetType, normalize
from fastforward.algorithms.adaround import adaround
from fastforward.algorithms.adascale import adascale, adascale_hessian
from fastforward.algorithms.gptq import gptq
from fastforward.algorithms.hessian_calculation import (
    combine_hessians,
    finalize_hessian,
    hessian_settings,
    hessian_sum_and_count,
)
from fastforward.algorithms.yaqa import (
    calculate_kronecker_factors,
    combine_kronecker_factors,
    finalize_kronecker_factors,
    sampled_nll,
    yaqa,
)

Algorithm: TypeAlias = Callable[..., Any]


def _algorithm_key(algorithm: Algorithm) -> Algorithm:
    """Unwrap an algorithm to the object it is registered under."""
    while isinstance(algorithm, functools.partial):
        algorithm = algorithm.func
    return algorithm


def _algorithm_name(algorithm: Algorithm) -> str:
    """A readable name for error messages, seeing through `functools.partial`."""
    return getattr(_algorithm_key(algorithm), "__name__", repr(algorithm))


@dataclasses.dataclass(frozen=True)
class AlgorithmSpec:
    """The configuration registered for an algorithm.

    Args:
        fn: The algorithm to run on the resolved regions.
        target: The regions to target, see `targets.normalize`. It is validated when the
            spec is made.
        flows: The data-flow requirements the algorithm needs at each region.
    """

    fn: Algorithm
    target: TargetType
    flows: Sequence[FlowInput]
    regions_of: RegionsOf = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regions_of", normalize(self.target))


class NoTargetsFound(Exception):
    """Raised when an algorithm has no registered target, or its target matches no regions."""


class _AlgorithmRegistry(Mapping[Algorithm, AlgorithmSpec]):
    """A mapping of algorithms to their registered configuration.

    Targets are validated upon registration.
    Each algorithm has a single spec; re-registering overwrites the previous
    one if it existed.
    """

    def __init__(self) -> None:
        self._specs: dict[Algorithm, AlgorithmSpec] = {}

    def __getitem__(self, algorithm: Algorithm) -> AlgorithmSpec:
        return self._specs[_algorithm_key(algorithm)]

    def __iter__(self) -> Iterator[Algorithm]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def register(
        self, algorithm: Algorithm, target: TargetType, flows: Sequence[FlowInput]
    ) -> None:
        """Register an algorithm with its target and data-flow requirements.

        Accepts a target specification (see `TargetType`) and validates it.

        If the algorithm was previously registered, the existing spec is **overwritten**.

        Args:
            algorithm: The algorithm to register.
            target: A target specification indicating which regions to match.
            flows: The data-flow requirements the algorithm needs at each region.
        """
        self._specs[_algorithm_key(algorithm)] = AlgorithmSpec(
            fn=algorithm, target=target, flows=flows
        )

    def resolve(
        self,
        model: torch.nn.Module,
        *,
        algorithm: Algorithm | None = None,
        specs: list[AlgorithmSpec] | None = None,
    ) -> list[SubgraphSpec]:
        """Return SubgraphSpecs for each region matched by the algorithm or explicit specs.

        Provide either `algorithm` (looks up the registry) or `specs` (used directly).

        Args:
            model: The model to resolve targets against.
            algorithm: An algorithm previously registered in this registry.
            specs: Explicit AlgorithmSpec instances to resolve directly.

        Raises:
            TypeError: If both or neither of `algorithm` and `specs` are provided.
            NoTargetsFound: If no targets match any modules on the model.
        """
        if algorithm is not None and specs is not None:
            raise TypeError("Provide either 'algorithm' or 'specs', not both.")
        if algorithm is None and specs is None:
            raise TypeError("Provide either 'algorithm' or 'specs'.")
        if specs is not None and not specs:
            raise ValueError("'specs' must not be empty.")

        if specs is not None:
            runs = [(spec.fn, spec) for spec in specs]
        else:
            assert algorithm is not None
            key = _algorithm_key(algorithm)
            if key not in self._specs:
                msg = f"No target registered for algorithm {_algorithm_name(algorithm)!r}."
                raise NoTargetsFound(msg)
            # Call the algorithm as given, so arguments bound by a `functools.partial` are
            # kept. The registration only provides the target and the flows.
            runs = [(algorithm, self._specs[key])]

        result: list[SubgraphSpec] = []
        for fn, spec in runs:
            regions = spec.regions_of(model)
            result.extend(
                SubgraphSpec(region=region, fn=fn, flows=spec.flows) for region in regions
            )

        if not result:
            if algorithm:
                msg = f"Target for {_algorithm_name(algorithm)!r} matched no modules on {type(model).__name__}."
            else:
                msg = f"Provided specs matched no modules on {type(model).__name__}."
            raise NoTargetsFound(msg)

        return result


_registry = _AlgorithmRegistry()


def register(algorithm: Algorithm, target: TargetType, flows: Sequence[FlowInput]) -> None:
    """Declare which modules an algorithm should target and what data it needs.

    Re-registering the same algorithm overwrites the previous target.

    Args:
        algorithm: The algorithm to register a target for.
        target: A module type, tuple of types, parsed mpath query, list of module instances,
            Span, Group, or function that returns the regions of a model.
        flows: The data-flow requirements the algorithm needs at each region.
    """
    _registry.register(algorithm, target, flows)


def resolve(
    model: torch.nn.Module,
    *,
    algorithm: Algorithm | None = None,
    specs: list[AlgorithmSpec] | None = None,
) -> list[SubgraphSpec]:
    """Resolve which regions in a model to optimize.

    Provide either `algorithm` (uses the registry) or explicit `specs`.

    Raises:
        NoTargetsFound: If no targets match any modules on the model.
    """
    return _registry.resolve(model, algorithm=algorithm, specs=specs)


@contextlib.contextmanager
def override(algorithm: Algorithm, targets: TargetType | None) -> Generator[None, None, None]:
    """Temporarily retarget an already-registered algorithm.

    If *targets* is None the existing registration is used unchanged.

    Flows are inherited from the existing registration -- they cannot be inferred
    for an unregistered algorithm, so an override on one raises.
    """
    if targets is None:
        yield
        return

    key = _algorithm_key(algorithm)
    previous = _registry._specs.get(key)
    if previous is None:
        msg = (
            f"Cannot override unregistered algorithm {_algorithm_name(algorithm)!r}: No data flow "
            "requirements were found. Register it first, or pass an AlgorithmSpec "
            "with explicit data flow requirements to layerwise_optimize."
        )
        raise ValueError(msg)

    _registry.register(algorithm, targets, previous.flows)
    try:
        yield
    finally:
        _registry._specs[key] = previous


# We pre-register baseline methods with expected Algorithm-Target-Flow triples.
hessian_original = FlowOp(
    hessian_sum_and_count,
    from_module=hessian_settings,
    combine=combine_hessians,
    finalize=finalize_hessian,
    activations=InputActivations("original"),
)
register(
    gptq,
    (ff.nn.QuantizedLinear, ff.nn.QuantizedConv2d),
    flows=[hessian_original],
)
register(
    adaround,
    (ff.nn.QuantizedLinear, ff.nn.QuantizedConv2d),
    flows=[InputActivations("original"), InputActivations("quantized")],
)
register(
    yaqa,
    ff.nn.QuantizedLinear,
    flows=[
        FlowOp(
            calculate_kronecker_factors,
            combine=combine_kronecker_factors,
            finalize=finalize_kronecker_factors,
            inputs=InputActivations("original"),
            gradients=Gradient(
                sampled_nll, logits=ModelOutputs("original", select=operator.attrgetter("logits"))
            ),
        )
    ],
)
register(adascale_hessian, ff.nn.QuantizedLinear, flows=[hessian_original])
# Every decoder layer of a Hugging Face causal language model.
register(
    adascale,
    mpath.query("model/layers/*"),
    flows=[InputActivations("original"), InputActivations("quantized")],
)
