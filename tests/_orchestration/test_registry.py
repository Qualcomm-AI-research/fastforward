# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import functools

import pytest
import torch

from fastforward import mpath
from fastforward._orchestration import registry
from fastforward._orchestration.data_flow import InputActivations
from fastforward._orchestration.registry import (
    AlgorithmSpec,
    NoTargetsFound,
    _AlgorithmRegistry,
    override,
)
from fastforward._orchestration.targets import TargetType

from ._models import TinyModel
from .conftest import make_flows


def _dummy_algorithm() -> None:
    pass


@pytest.mark.parametrize(
    "target, expected_modules_attr",
    [
        pytest.param(torch.nn.Linear, ["linear1", "linear2"], id="type_target"),
        pytest.param(mpath.query("linear1"), ["linear1"], id="mpath_target"),
        pytest.param("explicit", ["conv"], id="module_instances"),
    ],
)
def test_register_and_resolve(
    target: TargetType | str, expected_modules_attr: list[str], tiny_model: TinyModel
) -> None:
    # GIVEN a registry and a model
    registry = _AlgorithmRegistry()
    model = tiny_model

    # Swap placeholder for actual module instances
    if target == "explicit":
        target = [model.conv]
    assert not isinstance(target, str)  # "explicit" is the only str and is swapped above

    registry.register(_dummy_algorithm, target, flows=make_flows())

    # WHEN resolving
    result = registry.resolve(model, algorithm=_dummy_algorithm)

    # THEN the expected modules are returned
    expected = [getattr(model, attr) for attr in expected_modules_attr]
    assert {s.region for s in result} == set(expected)


def test_register_overwrites_previous(tiny_model: TinyModel) -> None:
    # GIVEN a registry with Linear registered, then overwritten with Conv2d
    registry = _AlgorithmRegistry()
    model = tiny_model
    registry.register(_dummy_algorithm, torch.nn.Linear, flows=make_flows())
    registry.register(_dummy_algorithm, torch.nn.Conv2d, flows=make_flows())

    # WHEN resolving
    result = registry.resolve(model, algorithm=_dummy_algorithm)

    # THEN only Conv2d is returned (overwritten, not appended)
    assert [s.region for s in result] == [model.conv]


def test_resolve_unregistered_algorithm_raises(tiny_model: TinyModel) -> None:
    # GIVEN an empty registry
    registry = _AlgorithmRegistry()
    model = tiny_model

    # WHEN resolving an unregistered algorithm
    # THEN NoTargetsFound is raised
    with pytest.raises(NoTargetsFound, match="No target registered"):
        registry.resolve(model, algorithm=_dummy_algorithm)


def test_resolve_empty_match_raises(tiny_model: TinyModel) -> None:
    # GIVEN a registry with BatchNorm2d registered (not present in model)
    registry = _AlgorithmRegistry()
    model = tiny_model
    registry.register(_dummy_algorithm, torch.nn.BatchNorm2d, flows=make_flows())

    # WHEN resolving
    # THEN NoTargetsFound is raised
    with pytest.raises(NoTargetsFound, match="matched no modules"):
        registry.resolve(model, algorithm=_dummy_algorithm)


def test_register_and_resolve_heterogeneous_target(tiny_model: TinyModel) -> None:
    # GIVEN a registry and a model
    registry = _AlgorithmRegistry()
    model = tiny_model

    # WHEN registering a heterogeneous target (type + specific instance)
    registry.register(_dummy_algorithm, [torch.nn.Linear, model.conv], flows=make_flows())

    # THEN resolving returns all Linear layers and the conv instance
    result = registry.resolve(model, algorithm=_dummy_algorithm)
    assert {s.region for s in result} == {model.linear1, model.linear2, model.conv}


def test_algorithm_registry_mapping_protocol(tiny_model: TinyModel) -> None:
    # GIVEN a registry with one algorithm registered
    registry = _AlgorithmRegistry()
    registry.register(_dummy_algorithm, torch.nn.Linear, flows=make_flows())

    # WHEN we use the Mapping protocol (__len__, __iter__, __getitem__)
    # THEN it reflects the single registration
    assert len(registry) == 1
    assert list(registry) == [_dummy_algorithm]
    spec = registry[_dummy_algorithm]
    assert spec.fn is _dummy_algorithm
    assert set(spec.regions_of(tiny_model)) == {tiny_model.linear1, tiny_model.linear2}


def test_resolve_with_explicit_specs(tiny_model: TinyModel) -> None:
    # GIVEN an empty registry and an explicitly constructed spec
    registry = _AlgorithmRegistry()
    model = tiny_model
    flows = make_flows()
    spec = AlgorithmSpec(fn=_dummy_algorithm, target=torch.nn.Conv2d, flows=flows)

    # WHEN resolving with explicit specs (bypassing registration)
    result = registry.resolve(model, specs=[spec])

    # THEN the spec's target is resolved against the model
    assert [s.region for s in result] == [model.conv]
    assert all(s.fn is _dummy_algorithm for s in result)

    # THEN the spec's flows are carried through to the resolved region
    assert [s.flows for s in result] == [flows]


def test_override_inherits_flows_from_registration(tiny_model: TinyModel) -> None:
    # GIVEN an algorithm registered with specific flows and a target
    flows = [InputActivations("original")]
    registry.register(_dummy_algorithm, torch.nn.Linear, flows=flows)
    try:
        model = tiny_model

        # WHEN overriding the algorithm with a different target
        with override(_dummy_algorithm, model.conv):
            spec = registry._registry[_dummy_algorithm]

            # THEN the spec has the new target but the original flows
            assert spec.regions_of(model) == [model.conv]
            assert spec.flows == flows
    finally:
        registry._registry._specs.pop(_dummy_algorithm, None)


def test_override_unregistered_algorithm_raises() -> None:
    # GIVEN an algorithm that was never registered
    # WHEN overriding it
    # THEN a ValueError is raised mentioning data flow requirements
    with pytest.raises(ValueError, match="data flow"):
        with override(_dummy_algorithm, torch.nn.Linear):
            pass


def _dummy_algorithm_with_args(_arg: int = 0) -> None:
    pass


def test_register_by_partial_keys_on_base_function() -> None:
    # GIVEN an algorithm registered *by* a partial
    registry_ = _AlgorithmRegistry()
    bound = functools.partial(_dummy_algorithm_with_args, _arg=1)
    registry_.register(bound, torch.nn.Linear, flows=make_flows())

    # WHEN looking it up by the bare base function
    # THEN it is found -- the key is the base function, so partial and base share
    # one registration -- and the stored fn is the partial, with its args intact.
    spec = registry_[_dummy_algorithm_with_args]
    assert spec.fn is bound
    assert spec.fn.keywords == {"_arg": 1}


def test_resolve_keeps_arguments_of_a_partial(tiny_model: TinyModel) -> None:
    # GIVEN an algorithm registered by its base function
    registry_ = _AlgorithmRegistry()
    registry_.register(_dummy_algorithm_with_args, torch.nn.Linear, flows=make_flows())
    bound = functools.partial(_dummy_algorithm_with_args, _arg=1)

    # WHEN resolving a partial of that algorithm
    result = registry_.resolve(tiny_model, algorithm=bound)

    # THEN the partial is called, with its arguments intact
    assert result
    assert all(s.fn is bound for s in result)


def test_resolve_base_function_ignores_a_registered_partial(tiny_model: TinyModel) -> None:
    # GIVEN an algorithm registered by a partial
    registry_ = _AlgorithmRegistry()
    registry_.register(
        functools.partial(_dummy_algorithm_with_args, _arg=1), torch.nn.Linear, flows=make_flows()
    )

    # WHEN resolving the bare base function
    result = registry_.resolve(tiny_model, algorithm=_dummy_algorithm_with_args)

    # THEN the base function is called, without the registered partial's arguments
    assert result
    assert all(s.fn is _dummy_algorithm_with_args for s in result)


def test_spec_with_a_generator_target_resolves_more_than_once(tiny_model: TinyModel) -> None:
    # GIVEN an explicit spec whose target is a generator, which can be read only once
    registry = _AlgorithmRegistry()
    modules = (module for module in (tiny_model.linear1, tiny_model.conv))
    spec = AlgorithmSpec(fn=_dummy_algorithm, target=modules, flows=make_flows())

    # WHEN resolving the spec two times
    first = registry.resolve(tiny_model, specs=[spec])
    second = registry.resolve(tiny_model, specs=[spec])

    # THEN both give the same regions
    assert [s.region for s in first] == [s.region for s in second]
    assert {s.region for s in first} == {tiny_model.linear1, tiny_model.conv}


def test_registered_generator_target_resolves_more_than_once(tiny_model: TinyModel) -> None:
    # GIVEN an algorithm registered with a generator target
    registry = _AlgorithmRegistry()
    modules = (module for module in (tiny_model.linear1,))
    registry.register(_dummy_algorithm, modules, flows=make_flows())

    # WHEN resolving it two times, once through a functools.partial
    first = registry.resolve(tiny_model, algorithm=_dummy_algorithm)
    second = registry.resolve(tiny_model, algorithm=functools.partial(_dummy_algorithm))

    # THEN both give the registered region
    assert [s.region for s in first] == [s.region for s in second] == [tiny_model.linear1]


def test_spec_with_an_invalid_target_raises_when_made() -> None:
    # WHEN making a spec with a target that is not valid
    # THEN a TypeError is raised before any model is traced
    with pytest.raises(TypeError, match="Expected a torch.nn.Module subclass"):
        AlgorithmSpec(fn=_dummy_algorithm, target=int, flows=make_flows())  # type: ignore[arg-type]
