# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Shared fixtures and delegates for the orchestration test suite.

Model classes live in `_models.py`; this module wraps them in function-scoped
fixtures (fresh instances per test, since several tests mutate weights) and
provides the canonical `sgd_step` / `noop` optimization delegates plus the
`make_algorithm` / `make_spec` / `make_flows` helpers for tests that need an
algorithm or a spec but do not assert on its data flows.
"""

from typing import Any, Callable, Sequence

import fastforward as ff
import pytest
import torch

from fastforward._orchestration.data_flow import DataFlow, FlowInput, InputActivations
from fastforward._orchestration.graph_module import Region, SubgraphSpec
from fastforward._orchestration.instruction_engine import ActivationBundle
from fastforward._orchestration.targets import TargetType

from ._models import (
    BufferCounter,
    CatModel,
    DeviceCastModel,
    DualOutModel,
    InPlaceReadBetweenWrites,
    InPlaceRotary,
    KwargForward,
    MixedOps,
    Model,
    ModuleReadsBetweenWrites,
    ModuleReadsSnapshot,
    MultiAxisIndex,
    MultiOutputModel,
    NestedMLP,
    NestedWithTensorOps,
    RNGTensor,
    TinyMLP,
    TinyModel,
    TupleOut,
    TwoLayerModel,
    TwoLinear,
    WithBuffer,
)


@torch.enable_grad()
def sgd_step(module: torch.nn.Module, bundle: ActivationBundle, lr: float = 0.1) -> None:
    """Run one SGD step per calibration batch through `module`.

    The canonical optimization delegate used throughout the orchestration tests:
    iterate the bundle, compute `(module(*args, **kwargs) ** 2).mean()`, and step.
    """
    optim = torch.optim.SGD(params=module.parameters(), lr=lr)
    for args, kwargs in bundle:
        optim.zero_grad()
        loss = (module(*args, **kwargs) ** 2).mean()
        loss.backward()
        optim.step()


def noop(*_args: Any, **_kwargs: Any) -> None:
    """Delegate that does nothing; used for partitioning-only specs."""
    return None


def make_flows() -> list[DataFlow]:
    """Placeholder data flows for tests that do not assert on them.

    `flows` is required wherever it appears -- there is deliberately no default,
    because an algorithm silently receiving the wrong activations is worse than
    one that fails to construct. Tests about partitioning, execution or tracing
    still need *a* value; they use this to keep the declaration out of the way.

    Returns a fresh list per call, so a test that mutates it cannot affect
    another. Tests that assert on flows should spell them out instead.
    """
    return [InputActivations("original")]


def make_algorithm(
    fn: Callable[..., None], module: TargetType, flows: Sequence[FlowInput]
) -> ff.Algorithm:
    """An algorithm that calls `fn(module)`, or `fn(module, data)` for one flow.

    `fn` can take its data in any form, for example `*data`, so the test does not have to
    follow the signature convention of `ff.orchestration.algorithm`.
    """
    target = ff.orchestration.target(module)
    name = getattr(fn, "__name__", type(fn).__name__)
    match flows:
        case []:

            def without_data(module: torch.nn.Module) -> None:
                fn(module)

            without_data.__name__ = without_data.__qualname__ = name
            return ff.orchestration.algorithm(module=target)(without_data)()
        case [flow]:

            def with_data(module: torch.nn.Module, data: object) -> None:
                fn(module, data)

            with_data.__name__ = with_data.__qualname__ = name
            tags = {"module": target, "data": ff.orchestration.data(flow)}
            return ff.orchestration.algorithm(**tags)(with_data)()
        case _:
            msg = f"make_algorithm takes zero or one flow, got {len(flows)}."
            raise ValueError(msg)


def make_spec(region: Region, fn: Callable[..., None] = noop, **kwargs: Any) -> SubgraphSpec:
    """A `SubgraphSpec` with placeholder flows, for tests not about data flows.

    Defaults `fn` to `noop` (the common case in partitioning tests) and forwards
    `**kwargs` for the rest, notably `contexts`. Pass `flows=` explicitly to
    override the placeholder. See `make_flows` for why there is no default on
    `SubgraphSpec` itself.
    """
    kwargs.setdefault("flows", make_flows())
    return SubgraphSpec(region=region, fn=fn, **kwargs)


@pytest.fixture(name="model")
def model_fixture() -> Model:
    """Fresh two-residual-block `Model` (tests mutate its weights)."""
    return Model()


@pytest.fixture(name="multi_output_model")
def multi_output_model_fixture() -> MultiOutputModel:
    """Fresh `MultiOutputModel` (tests mutate its weights)."""
    return MultiOutputModel()


@pytest.fixture(name="two_layer_model")
def two_layer_model_fixture() -> TwoLayerModel:
    """Fresh transformer-shaped `TwoLayerModel`."""
    return TwoLayerModel()


@pytest.fixture(name="dual_out_model")
def dual_out_model_fixture() -> DualOutModel:
    """Fresh `DualOutModel` with a multi-output inner fold."""
    return DualOutModel()


@pytest.fixture(name="cat_model")
def cat_model_fixture() -> CatModel:
    """Fresh `CatModel` that passes a list of tensors to torch.cat."""
    return CatModel()


@pytest.fixture(name="two_linear")
def two_linear_fixture() -> TwoLinear:
    """Fresh `TwoLinear` model with two independently-targetable Linear leaves."""
    return TwoLinear()


@pytest.fixture(name="tiny_model")
def tiny_model_fixture() -> TinyModel:
    """Fresh `TinyModel` (two Linear leaves + Conv2d) for target resolution."""
    return TinyModel()


@pytest.fixture(name="rng_tensor")
def rng_tensor_fixture() -> RNGTensor:
    """Fresh `RNGTensor` no-input generator module."""
    return RNGTensor()


@pytest.fixture(name="tiny_mlp")
def tiny_mlp_fixture() -> TinyMLP:
    """Fresh `TinyMLP` (canonical tracer happy-path model)."""
    return TinyMLP()


@pytest.fixture(name="tuple_out")
def tuple_out_fixture() -> TupleOut:
    """Fresh `TupleOut` module (tuple-returning forward)."""
    return TupleOut()


@pytest.fixture(name="multi_axis_index")
def multi_axis_index_fixture() -> MultiAxisIndex:
    """Fresh `MultiAxisIndex` module."""
    return MultiAxisIndex()


@pytest.fixture(name="with_buffer")
def with_buffer_fixture() -> WithBuffer:
    """Fresh `WithBuffer` module (registered buffer read in forward)."""
    return WithBuffer()


@pytest.fixture(name="kwarg_forward")
def kwarg_forward_fixture() -> KwargForward:
    """Fresh `KwargForward` module (keyword-only argument)."""
    return KwargForward()


@pytest.fixture(name="nested_mlp")
def nested_mlp_fixture() -> NestedMLP:
    """Fresh `NestedMLP` module (two-level nesting)."""
    return NestedMLP()


@pytest.fixture(name="mixed_ops")
def mixed_ops_fixture() -> MixedOps:
    """Fresh `MixedOps` module (module calls + tensor ops + buffer)."""
    return MixedOps()


@pytest.fixture(name="nested_with_tensor_ops")
def nested_with_tensor_ops_fixture() -> NestedWithTensorOps:
    """Fresh `NestedWithTensorOps` module (nests MixedOps in a subgraph)."""
    return NestedWithTensorOps()


@pytest.fixture(name="device_cast_model")
def device_cast_model_fixture() -> DeviceCastModel:
    """Fresh `DeviceCastModel` module (device-following buffer cast)."""
    return DeviceCastModel()


@pytest.fixture(name="in_place_rotary")
def in_place_rotary_fixture() -> InPlaceRotary:
    """Fresh `InPlaceRotary` that writes a new buffer in place before reading it."""
    return InPlaceRotary()


@pytest.fixture(name="in_place_read_between_writes")
def in_place_read_between_writes_fixture() -> InPlaceReadBetweenWrites:
    """Fresh `InPlaceReadBetweenWrites` that reads a half-written buffer with a tensor op."""
    return InPlaceReadBetweenWrites()


@pytest.fixture(name="module_reads_between_writes")
def module_reads_between_writes_fixture() -> ModuleReadsBetweenWrites:
    """Fresh `ModuleReadsBetweenWrites` that passes a half-written buffer to a child module."""
    return ModuleReadsBetweenWrites()


@pytest.fixture(name="module_reads_snapshot")
def module_reads_snapshot_fixture() -> ModuleReadsSnapshot:
    """Fresh `ModuleReadsSnapshot` that passes an independent clone to a child module."""
    return ModuleReadsSnapshot()


@pytest.fixture(name="buffer_counter")
def buffer_counter_fixture() -> BufferCounter:
    """Fresh `BufferCounter` that updates a registered buffer in place."""
    return BufferCounter()
