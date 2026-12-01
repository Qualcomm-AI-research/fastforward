# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Maps algorithms to the torch modules they target.

We provide some default mappings at the end of this file.
"""

from __future__ import annotations

import abc
import contextlib
import dataclasses
import functools

from collections.abc import Callable, Generator, Sequence
from typing import Any, Iterable, Iterator, Mapping, TypeAlias, cast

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
from fastforward._orchestration.graph_module import Region, SubgraphSpec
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
    model_logits,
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


TargetType: TypeAlias = (
    type[torch.nn.Module]
    | torch.nn.Module
    | mpath.selector.BaseSelector
    | Iterable["type[torch.nn.Module] | torch.nn.Module | mpath.selector.BaseSelector | Selector"]
)


class Selector(abc.ABC):
    """Abstract base class for target selectors.

    Subclass this and implement :meth:`resolve` to create a custom selector.
    """

    @abc.abstractmethod
    def resolve(self, model: torch.nn.Module) -> list[Region]:
        """Return the regions in *model* that this selector targets."""
        ...


@dataclasses.dataclass(frozen=True)
class ModuleTypeSelector(Selector):
    """Selects all modules in a model that are instances of the given types."""

    types: tuple[type[torch.nn.Module], ...]

    def resolve(self, model: torch.nn.Module) -> list[Region]:  # noqa: D102
        return [m for m in model.modules() if isinstance(m, self.types)]


@dataclasses.dataclass(frozen=True)
class ModuleInstanceSelector(Selector):
    """Selects an explicit set of module instances, bypassing any search.

    This selector requries **all** modules to be present on the model.
    """

    modules: frozenset[torch.nn.Module]

    def resolve(self, model: torch.nn.Module) -> list[Region]:  # noqa: D102
        if not self.modules <= (model_modules := set(model.modules())):
            missing = self.modules - model_modules
            msg = f"Modules {[type(m).__name__ for m in missing]} not found on model {type(model).__name__}."
            raise ValueError(msg)

        return list(self.modules)


@dataclasses.dataclass(frozen=True)
class MPathSelector(Selector):
    """Selects modules in a model by a (pre-parsed) mpath query."""

    query: mpath.selector.BaseSelector

    def resolve(self, model: torch.nn.Module) -> list[Region]:  # noqa: D102
        return list(mpath.search(self.query, model).modules())


@dataclasses.dataclass(frozen=True)
class CompositeSelector(Selector):
    """Unions the results of multiple selectors, preserving order and deduplicating."""

    selectors: tuple[Selector, ...]

    def resolve(self, model: torch.nn.Module) -> list[Region]:  # noqa: D102
        seen: set[int] = set()
        result: list[Region] = []
        for selector in self.selectors:
            for m in selector.resolve(model):
                if id(m) not in seen:
                    seen.add(id(m))
                    result.append(m)
        return result


def normalize(target: TargetType | Selector) -> Selector:
    """Normalize / check possible target types to a standard object.

    Targets as provided by users can be a variety of inputs. We expect:
    - (sequence of) Module types : I want to target all torch.nn.Linear layers.
    - (sequence of) instantiated modules : I want to target these specific layers.
    - A parsed mpath query : I want to target the modules this query matches.

    Args:
        target: A user provided target that should be normalized.

    Returns:
         A selector that can resolve the target against a model.
    """
    match target:
        case Selector():
            return target
        case type() if issubclass(target, torch.nn.Module):
            return ModuleTypeSelector(types=(target,))
        case mpath.selector.BaseSelector():
            return MPathSelector(query=target)
        case torch.nn.Module():
            return ModuleInstanceSelector(modules=frozenset([target]))
        case target if isinstance(target, Iterable) and not isinstance(target, str):  # type: ignore[redundant-expr, unreachable]
            if not (items := list(target)):
                raise TypeError("Empty target sequence")

            if all(isinstance(t, type) and issubclass(t, torch.nn.Module) for t in items):
                return ModuleTypeSelector(types=tuple(cast(list[type[torch.nn.Module]], items)))

            return CompositeSelector(selectors=tuple(normalize(item) for item in items))
        case type():
            msg = f"Expected a torch.nn.Module subclass, got {target!r}."  # type: ignore[unreachable]
            raise TypeError(msg)
        case _:
            msg = f"Invalid target: expected a Module type, Module instance, parsed mpath query, or sequence thereof; got {target!r}."  # type: ignore[unreachable]
            raise TypeError(msg)


class NoTargetsFound(Exception):
    """Raised when no selector is registered for the given algorithm."""


@dataclasses.dataclass(frozen=True)
class AlgorithmSpec:
    """The configuration registered for an algorithm.

    Args:
        fn: The algorithm to run on the resolved regions.
        selector: The (normalized) selector resolving which modules to target.
        flows: The data-flow requirements the algorithm needs at each region.
    """

    fn: Algorithm
    selector: Selector
    flows: Sequence[FlowInput]


class _AlgorithmRegistry(Mapping[Algorithm, AlgorithmSpec]):
    """A mapping of algorithms to their registered configuration.

    Targets are validated and normalized into a selector upon registration.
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
        self, algorithm: Algorithm, target: TargetType | Selector, flows: Sequence[FlowInput]
    ) -> None:
        """Register an algorithm with its target and data-flow requirements.

        Accepts a target specification (see `TargetType`) or a Selector, validates it
        and stores it as a `Selector`, which can be used at resolve time.

        If the algorithm was previously registered, the existing spec is **overwritten**.

        Args:
            algorithm: The algorithm to register.
            target: A target specification or Selector indicating which modules to match.
            flows: The data-flow requirements the algorithm needs at each region.
        """
        self._specs[_algorithm_key(algorithm)] = AlgorithmSpec(
            fn=algorithm, selector=normalize(target), flows=flows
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
            spec_list = specs
        else:
            assert algorithm is not None
            key = _algorithm_key(algorithm)
            if key not in self._specs:
                msg = f"No target registered for algorithm {_algorithm_name(algorithm)!r}."
                raise NoTargetsFound(msg)
            # Call the algorithm as given, so arguments bound by a `functools.partial` are
            # kept. The registration only provides the selector and the flows.
            spec_list = [dataclasses.replace(self._specs[key], fn=algorithm)]

        result: list[SubgraphSpec] = []
        for spec in spec_list:
            regions = spec.selector.resolve(model)
            result.extend(
                SubgraphSpec(region=region, fn=spec.fn, flows=spec.flows) for region in regions
            )

        if not result:
            if algorithm:
                msg = f"Target for {_algorithm_name(algorithm)!r} matched no modules on {type(model).__name__}."
            else:
                msg = f"Provided specs matched no modules on {type(model).__name__}."
            raise NoTargetsFound(msg)

        return result


_registry = _AlgorithmRegistry()


def register(
    algorithm: Algorithm, target: TargetType | Selector, flows: Sequence[FlowInput]
) -> None:
    """Declare which modules an algorithm should target and what data it needs.

    Re-registering the same algorithm overwrites the previous target.

    Args:
        algorithm: The algorithm to register a target for.
        target: A Selector, module type, tuple of types, parsed mpath query, or list of module instances.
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
def override(
    algorithm: Algorithm, targets: TargetType | Selector | None
) -> Generator[None, None, None]:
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
            gradients=Gradient(sampled_nll, logits=ModelOutputs("original", select=model_logits)),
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
