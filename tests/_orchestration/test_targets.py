# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import pytest
import torch

from fastforward import mpath
from fastforward._orchestration.graph_module import Group, Region, Span
from fastforward._orchestration.targets import TargetType, normalize

from ._models import TinyModel


@pytest.mark.parametrize(
    "target, expected_attrs",
    [
        (torch.nn.Linear, {"linear1", "linear2"}),
        ((torch.nn.Linear, torch.nn.Conv2d), {"linear1", "linear2", "conv"}),
        ([torch.nn.Linear, torch.nn.Conv2d], {"linear1", "linear2", "conv"}),
        (mpath.query("linear1"), {"linear1"}),
        ("conv", {"conv"}),
        (["linear2", "conv"], {"linear2", "conv"}),
        ([torch.nn.Conv2d, "linear1", mpath.query("linear2")], {"linear1", "linear2", "conv"}),
        ([torch.nn.Linear, "linear1"], {"linear1", "linear2"}),
    ],
    ids=[
        "single_type",
        "tuple_of_types",
        "list_of_types",
        "mpath_query",
        "module_instance",
        "list_of_instances",
        "heterogeneous_sequence",
        "overlap_once",
    ],
)
def test_normalize_module_targets(
    target: TargetType | str | list[object], expected_attrs: set[str], tiny_model: TinyModel
) -> None:
    # GIVEN a module target; a string is the name of a module instance of the model
    def instance(item: object) -> object:
        return getattr(tiny_model, item) if isinstance(item, str) else item

    resolved = [instance(t) for t in target] if isinstance(target, list) else instance(target)

    # WHEN normalizing the target and resolving it against the model
    regions = list(normalize(resolved)(tiny_model))  # pyrefly: ignore[bad-argument-type]

    # THEN each expected module is selected once
    assert len(regions) == len(expected_attrs)
    assert set(regions) == {getattr(tiny_model, attr) for attr in expected_attrs}


def test_normalize_never_selects_the_root() -> None:
    # GIVEN a model that is itself a Linear
    model = torch.nn.Linear(4, 4)

    # WHEN normalizing Linear
    # THEN no module is selected
    assert normalize(torch.nn.Linear)(model) == []

    # WHEN normalizing the model instance
    # THEN resolving it raises, as the root is not below the root
    with pytest.raises(ValueError, match="not found below the root"):
        normalize(model)(model)


def test_normalize_instance_not_on_the_model(tiny_model: TinyModel) -> None:
    # GIVEN a module instance that is not part of the model
    absent = torch.nn.Linear(4, 4)

    # WHEN normalizing it and resolving it against the model
    # THEN a ValueError is raised
    with pytest.raises(ValueError, match="not found below the root"):
        normalize(absent)(tiny_model)


def test_normalize_instances_partly_on_the_model(tiny_model: TinyModel) -> None:
    # GIVEN a sequence of instances where one is not part of the model
    absent = torch.nn.ReLU()

    # WHEN normalizing it and resolving it against the model
    # THEN a ValueError names the absent module
    with pytest.raises(ValueError, match=r"\['ReLU'\] not found below the root"):
        normalize([tiny_model.linear1, absent])(tiny_model)


def test_normalize_regions(tiny_model: TinyModel) -> None:
    # GIVEN a Span and a Group of the model
    span = Span(start=tiny_model.linear1, end=tiny_model.linear2)
    group = Group((tiny_model.linear1, tiny_model.linear2))

    # WHEN normalizing them and resolving them against the model
    # THEN each gives itself
    assert normalize(span)(tiny_model) == [span]
    assert normalize(group)(tiny_model) == [group]


def test_normalize_function(tiny_model: TinyModel) -> None:
    # GIVEN a function that gives the regions of a model
    def regions_of(model: torch.nn.Module) -> list[Region]:
        return [Span(start=model.linear1, end=model.conv)]  # pyrefly: ignore[bad-argument-type]

    # WHEN normalizing it and resolving it against the model
    # THEN the function gives the regions
    assert normalize(regions_of)(tiny_model) == [
        Span(start=tiny_model.linear1, end=tiny_model.conv)
    ]


@pytest.mark.parametrize(
    "target, match",
    [
        (int, "Expected a torch.nn.Module subclass"),
        ([], "Empty target sequence"),
        ([torch.nn.Linear, 42], "Invalid target"),
        ([int, str], "Expected a torch.nn.Module subclass"),
        ("layers/*/attention", "Invalid target"),
        (42, "Invalid target"),
        (
            [torch.nn.Linear, Span(start=torch.nn.Linear(1, 1), end=torch.nn.Linear(1, 1))],
            "only valid as the whole target",
        ),
    ],
    ids=[
        "non_module_type",
        "empty_sequence",
        "invalid_item_in_sequence",
        "non_module_types_in_sequence",
        "raw_string",
        "not_a_target",
        "span_in_sequence",
    ],
)
def test_normalize_raises(target: object, match: str) -> None:
    # WHEN normalizing an invalid target
    # THEN a TypeError is raised
    with pytest.raises(TypeError, match=match):
        normalize(target)  # pyrefly: ignore[bad-argument-type]
