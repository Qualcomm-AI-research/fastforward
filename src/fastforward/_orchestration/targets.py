# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Selects the regions of a model that an algorithm targets.

mpath selects the modules. A `Span`, a `Group`, or a function that returns regions selects the
regions that are not one module.
"""

from __future__ import annotations

import functools
import operator

from collections.abc import Callable, Iterable
from typing import TypeAlias

import torch

from fastforward import mpath
from fastforward._orchestration.graph_module import Group, Region, Span
from fastforward.mpath import fragments

ModuleTarget: TypeAlias = type[torch.nn.Module] | torch.nn.Module | mpath.selector.BaseSelector
ModuleTargets: TypeAlias = ModuleTarget | Iterable[ModuleTarget]
RegionsOf: TypeAlias = Callable[[torch.nn.Module], Iterable[Region]]
ModulesOf: TypeAlias = Callable[[torch.nn.Module], list[torch.nn.Module]]
TargetType: TypeAlias = ModuleTargets | Span | Group | RegionsOf


class NoTargetsFound(Exception):
    """The target of an algorithm matches no regions of the model."""


def normalize(target: TargetType) -> RegionsOf:
    """Return a function that gives the regions of a model that `target` selects.

    A target is one of:
    - module targets, see `modules_of`.
    - a `Span` or a `Group`: this region.
    - a function that takes the model and returns its regions.

    Args:
        target: A user provided target.

    Raises:
        TypeError: If the target is not valid.
    """
    match target:
        case Span() | Group():
            return lambda model: [target]
        case mpath.selector.BaseSelector() | type() | torch.nn.Module() | Iterable():
            return modules_of(target)
        case _ if callable(target):
            return target
        case _:
            msg = f"Invalid target: expected a Module type, Module instance, parsed mpath query, sequence thereof, Span, Group, or function; got {target!r}."  # type: ignore[unreachable]
            raise TypeError(msg)


def modules_of(target: ModuleTargets) -> ModulesOf:
    """Return a function that gives the modules of a model that `target` selects.

    The target is a module type, a module instance, an mpath query, or a sequence of them. It
    selects the modules that mpath finds below the root of the model, so the root itself is
    never selected.

    Args:
        target: A user provided module target.

    Raises:
        TypeError: If the target is not a module target.
    """
    items = _module_targets(target)
    instances = [item for item in items if isinstance(item, torch.nn.Module)]
    queries = [_module_query(item) for item in items if not isinstance(item, torch.nn.Module)]
    if instances:
        queries.append(_instances_query(instances))
    query = functools.reduce(operator.or_, queries)

    def select(model: torch.nn.Module) -> list[torch.nn.Module]:
        below_root = {id(module) for module in model.modules() if module is not model}
        if missing := [module for module in instances if id(module) not in below_root]:
            msg = f"Modules {[type(module).__name__ for module in missing]} not found below the root of model {type(model).__name__}."
            raise ValueError(msg)
        return list(mpath.search(query, model).modules())

    return select


def _module_targets(target: ModuleTargets) -> list[ModuleTarget]:
    """Return the module targets of `target` as a list, a single target as a list of one.

    Raises:
        TypeError: If the target is not a module target, or is an empty sequence.
    """
    # A query and a module container are iterable, so they come before the sequence case.
    match target:
        case mpath.selector.BaseSelector() | type() | torch.nn.Module():
            return [target]
        case Iterable() if not isinstance(target, str):  # type: ignore[unreachable]
            if not (items := list(target)):
                msg = "Empty target sequence"
                raise TypeError(msg)
            for item in items:
                if not isinstance(item, (mpath.selector.BaseSelector, type, torch.nn.Module)):
                    msg = f"Invalid target in sequence: expected a Module type, Module instance, or parsed mpath query; got {item!r}. A Span, Group, or function is only valid as the whole target."  # type: ignore[unreachable]
                    raise TypeError(msg)
            return items
        case _:
            msg = f"Invalid target: expected a Module type, Module instance, parsed mpath query, or sequence thereof; got {target!r}."  # type: ignore[unreachable]
            raise TypeError(msg)


def _module_query(target: mpath.selector.BaseSelector | type) -> mpath.selector.BaseSelector:
    """Return the mpath query that selects the modules of a query or a module type.

    Raises:
        TypeError: If the type is not a `torch.nn.Module` subclass.
    """
    if isinstance(target, mpath.selector.BaseSelector):
        return target
    if not issubclass(target, torch.nn.Module):
        msg = f"Expected a torch.nn.Module subclass, got {target!r}."
        raise TypeError(msg)
    return mpath.root / mpath.Selector(None, fragments.ClassFragment(target))


def _instances_query(instances: list[torch.nn.Module]) -> mpath.selector.BaseSelector:
    """Return the mpath query that selects the modules of `instances`, in one check per module."""
    ids = frozenset(id(instance) for instance in instances)
    fragment = fragments.PredicateFragment(lambda _, module: id(module) in ids)
    return mpath.root / mpath.Selector(None, fragment)
