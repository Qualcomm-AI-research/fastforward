# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Selects the regions of a model that an algorithm targets.

mpath selects the modules. A `Span`, a `Group`, or a function that returns regions selects the
regions that are not one module.
"""

from __future__ import annotations

import functools
import operator

from collections.abc import Callable, Iterable, Sequence
from typing import TypeAlias

import torch

from fastforward import mpath
from fastforward._orchestration.graph_module import Group, Region, Span
from fastforward.mpath import fragments

ModuleTarget: TypeAlias = type[torch.nn.Module] | torch.nn.Module | mpath.selector.BaseSelector
RegionsOf: TypeAlias = Callable[[torch.nn.Module], Sequence[Region]]
TargetType: TypeAlias = ModuleTarget | Iterable[ModuleTarget] | Span | Group | RegionsOf

# Matches at any depth below the root, like `**` in a query string.
_ANY_DEPTH = mpath.query("**")


def normalize(target: TargetType) -> RegionsOf:
    """Return a function that gives the regions of a model that `target` selects.

    A target is one of:
    - a module type, a module instance, an mpath query, or a sequence of them: the modules
      that mpath finds below the root of the model. The root itself is never a target.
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
            query = _module_query(target)
            return lambda model: list(mpath.search(query, model).modules())
        case _ if callable(target):
            return target
        case _:
            msg = f"Invalid target: expected a Module type, Module instance, parsed mpath query, sequence thereof, Span, Group, or function; got {target!r}."  # type: ignore[unreachable]
            raise TypeError(msg)


def _module_query(target: ModuleTarget | Iterable[ModuleTarget]) -> mpath.selector.BaseSelector:
    """Return the mpath query that selects the modules of `target`.

    Raises:
        TypeError: If the target is not a module target.
    """
    # A query and a module container are iterable, so they come before the sequence case.
    match target:
        case mpath.selector.BaseSelector():
            return target
        case type() if issubclass(target, torch.nn.Module):
            return _ANY_DEPTH / mpath.Selector(None, fragments.ClassFragment(target))
        case type():
            msg = f"Expected a torch.nn.Module subclass, got {target!r}."
            raise TypeError(msg)
        case torch.nn.Module():
            instance = target
            fragment = fragments.PredicateFragment(lambda _, module: module is instance)
            return _ANY_DEPTH / mpath.Selector(None, fragment)
        case Iterable() if not isinstance(target, str):  # type: ignore[unreachable]
            if not (items := list(target)):
                raise TypeError("Empty target sequence")
            return functools.reduce(operator.or_, (_module_query(item) for item in items))
        case _:
            msg = f"Invalid target: expected a Module type, Module instance, parsed mpath query, or sequence thereof; got {target!r}."  # type: ignore[unreachable]
            raise TypeError(msg)


class NoTargetsFound(Exception):
    """Raised when the target of an algorithm matches no regions of a model."""
