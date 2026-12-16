# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Orchestration-compatible algorithm interface.

An algorithm that is compatible with orchestration:

- Optimizes one `torch.nn.Module` or a subclass of it (like FF's `QuantizedModule`).
- Requires zero or more data parameters to do so (tensors or iterable data loaders).
- Has zero or more hyperparameters.

If your algorithm looks like this:

```python
def f(module, data_loader, tensor, alpha: float = ...): ...
```

it is compatible with our orchestrator once you declare its target and its data. One way to do
this is to subclass `ff.Algorithm`:

```python
class F(ff.Algorithm):
    module = ff.orchestration.target(ff.nn.QuantizedLinear)
    data_loader = ff.orchestration.data(InputActivations("original"))
    tensor = ff.orchestration.data(input_hessian)

    alpha: float = 0.6

    def __call__(
        self,
        module: ff.nn.QuantizedLinear,
        data_loader: Iterable[torch.Tensor],
        tensor: torch.Tensor,
    ) -> None:
        # Write the algorithm here, or call it:
        f(module, data_loader, tensor, self.alpha)
```

Orchestration gives the module to the target parameter, and the data of each flow to its data
parameter, by name. An alternative way to create an orchestratable algorithm is our handy
decorator `ff.orchestration.algorithm`:

```python
@ff.orchestration.algorithm(
    module=ff.orchestration.target(ff.nn.QuantizedLinear),
    data_loader=ff.orchestration.data(InputActivations("original")),
    tensor=ff.orchestration.data(input_hessian),
)
def f(module, data_loader, tensor, *, alpha: float = ...): ...
```

There is a caveat here: the orchestration-specific parameters must precede the `*`, and only the
hyperparameters of the algorithm can follow it. The decorator takes at most two data parameters;
for more, subclass `ff.Algorithm`.

Both ways give an algorithm class. Create an instance of it with its hyperparameters:

```python
my_algo = f(alpha=...)
```

You can also choose to create a different orchestration config on the go. `orchestrate` on an
instance returns a new instance with other values for its tags, and `|` joins algorithms that run
one after the other.

For example, take a model with five layers, `model.layers[0]` to `model.layers[4]`. Optimize the
first two layers with `f`, two times in order, and the last three layers with GPTQ:

```python
first_layers = [model.layers[0], model.layers[1]]
last_layers = [model.layers[2], model.layers[3], model.layers[4]]

# Optimize the first layers with the input Hessian.
algorithm1 = f(alpha=0.1).orchestrate(module=first_layers)

# When algorithm 1 completes, optimize the same layers again with the output Hessian.
algorithm2 = f(alpha=0.1).orchestrate(module=first_layers, tensor=output_hessian)

# Optimize the last layers with GPTQ only.
algorithm3 = gptq(block_size=128).orchestrate(module=last_layers)

# Bundle these together: run a single layer-wise optimization with the setup above.
algorithms = algorithm1 | algorithm2 | algorithm3

ff.layerwise_optimize(model, data, algorithms, sample_args=(data[0],))
```

A direct call runs the algorithm on a module and its data, without orchestration:

```python
f(alpha=0.1)(model.layers[0], data_loader, tensor)
```

A subclass keeps the tags and the hyperparameters of its parent, and can change each.

We have a range of orchestration-compatible algorithms available in `fastforward.algorithms`.
See how you can modify them for your needs.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect

from collections.abc import Callable, Iterator, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Concatenate,
    Protocol,
    Self,
    cast,
    dataclass_transform,
    overload,
    override,
)

import torch

from fastforward._orchestration.data_flow import DataFlow, FlowInput, FlowOp
from fastforward._orchestration.graph_module import SubgraphSpec
from fastforward._orchestration.targets import NoTargetsFound, RegionsOf, TargetType, normalize

_MAX_DATA = 2  # The most data parameters that the types of the decorator cover.


@dataclasses.dataclass(frozen=True)
class _Tag:
    """The default target or flow of a parameter. Make one with `target` or `data`."""

    value: Any


@dataclasses.dataclass(frozen=True)
class _Target(_Tag):
    """The target, with the function that gives its regions, which is made one time."""

    regions_of: RegionsOf = dataclasses.field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regions_of", normalize(self.value))

    @override
    def __reduce__(self) -> tuple[type[_Target], tuple[Any]]:
        """Copy and pickle only the value.

        `__post_init__` then makes `regions_of` from the new value.
        """
        return (_Target, (self.value,))


@dataclasses.dataclass(frozen=True)
class _Data(_Tag):
    """The flow that gives the data of a data parameter."""


def target(first: TargetType, /, *more: type[torch.nn.Module]) -> _Target:
    """Tag the parameter that gets the module to optimize, with its default target.

    Args:
        first: The target, or the first module type.
        more: More module types.

    Raises:
        TypeError: If the target is not valid.
    """
    value = (first, *more) if more else first

    # Make a tuple only from a generator, a list, or a set, because a `ModuleList` is iterable
    # but is one target. A generator gives its items only one time, and a list or a set can
    # change after `regions_of` is made.
    if isinstance(value, Iterator | list | set):  # pyrefly: ignore[implicit-any-type-argument]
        value = tuple(value)
    return _Target(value)


def data(source: FlowInput) -> _Data:
    """Tag a data parameter, with the default flow that gives its data.

    Args:
        source: The flow that gives the data.

    Raises:
        TypeError: If `source` is not a `DataFlow` or a `FlowOp`.
    """
    if not isinstance(source, DataFlow | FlowOp):
        msg = f"A data tag needs a DataFlow or a FlowOp, got {source!r}."
        raise TypeError(msg)
    return _Data(source)


@dataclass_transform(kw_only_default=True, frozen_default=True)
@dataclasses.dataclass(frozen=True, kw_only=True, repr=False)
class Algorithm:
    """An algorithm with its hyperparameters and its orchestration.

    A subclass implements `__call__`, gives each of its parameters a tag as a class attribute,
    and declares the hyperparameters as annotated attributes. A subclass without `__call__` is a
    base for other algorithms, and is not checked.

    Raises:
        TypeError: When Python makes a subclass, if the subclass does not have one target, if a
            name is a tag and a hyperparameter, if a parameter of `__call__` has no tag, or if a
            tag has no parameter.
    """

    # The tags that the body of the class sets, by name.
    _own_tags: ClassVar[dict[str, _Tag]] = {}

    # The default tags of the class, with the tags of its bases, by name.
    _tags: ClassVar[dict[str, _Tag]] = {}

    # The name of the target parameter.
    _target: ClassVar[str]

    # The names of the tagged parameters, in the order of `__call__`.
    _parameters: ClassVar[tuple[str, ...]] = ()

    # The tags that `orchestrate` changed on this instance, by name.
    _overrides: dict[str, _Tag] = dataclasses.field(
        default_factory=dict, init=False, repr=False, hash=False
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        # Collect the tags of this class, and move them out of the class, so that they are not
        # values of an instance.
        cls._own_tags = {name: tag for name, tag in vars(cls).items() if isinstance(tag, _Tag)}
        for name in cls._own_tags:
            delattr(cls, name)

        # The dataclass ignores an attribute without an annotation. It keeps the inherited default.
        # This class is not a dataclass yet. Thus, `fields` gives the fields of the bases.
        inherited = {field.name for field in dataclasses.fields(cls)}
        annotations = vars(cls).get("__annotations__", {})
        if unannotated := sorted(vars(cls).keys() & inherited - annotations.keys()):
            msg = f"The algorithm {cls.__name__} sets the hyperparameters {', '.join(unannotated)} without an annotation, so the dataclass ignores them. Annotate each, like `factor: float = 0.5`."
            raise TypeError(msg)

        # Merge the own tags of each class in the MRO, so that each tag comes from the first class
        # in the MRO that sets it, also with more than one base.
        cls._tags = {}
        for base in reversed(cls.__mro__):
            cls._tags.update(vars(base).get("_own_tags", {}))

        # Make the subclass a dataclass, as if it had the `@dataclass` decorator, so that its
        # hyperparameters become fields. `dataclass` changes the class in place and returns it.
        # `repr=False` keeps `Algorithm.__repr__`, which also shows the overrides.
        cls = dataclasses.dataclass(cls, frozen=True, kw_only=True, repr=False)

        # A name is a tag or a hyperparameter, not both. The two can come from different classes.
        fields = {field.name for field in dataclasses.fields(cls)}
        if both := sorted(cls._tags.keys() & fields):
            msg = f"The names {', '.join(both)} of the algorithm {cls.__name__} are tags and hyperparameters. Make each a tag or a hyperparameter, not both."
            raise TypeError(msg)

        # A hyperparameter must not hide a member of `Algorithm`, which orchestration reads.
        hyperparameters = fields - {field.name for field in dataclasses.fields(Algorithm)}
        if hidden := sorted(hyperparameters & set(dir(Algorithm))):
            msg = f"The hyperparameters {', '.join(hidden)} of the algorithm {cls.__name__} hide members of `ff.Algorithm`. Give them other names."
            raise TypeError(msg)

        # A class without `__call__` is a base for other algorithms, and is not checked.
        if cls.__call__ is Algorithm.__call__:
            return

        # Check that the class has one target.
        targets = [name for name, tag in cls._tags.items() if isinstance(tag, _Target)]
        if len(targets) != 1:
            msg = f"The algorithm {cls.__name__} needs one target, got {len(targets)}."
            raise TypeError(msg)

        # Check that each parameter of `__call__` has a tag, and that orchestration can give it
        # by name.
        parameters = list(inspect.signature(cls.__call__).parameters.values())[1:]  # No self.
        for parameter in parameters:
            if parameter.name not in cls._tags:
                msg = f"The parameter {parameter.name} of the algorithm {cls.__name__} has no tag."
                raise TypeError(msg)
            if parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
                msg = f"The parameter {parameter.name} of the algorithm {cls.__name__} must be a normal parameter, because orchestration gives it by name."
                raise TypeError(msg)

        # Check that each tag has a parameter.
        if unknown := sorted(cls._tags.keys() - {parameter.name for parameter in parameters}):
            msg = f"The algorithm {cls.__name__} has no parameter {', '.join(unknown)}."
            raise TypeError(msg)

        cls._target = targets[0]
        cls._parameters = tuple(parameter.name for parameter in parameters)

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Run the algorithm on a module and its data, without orchestration."""
        raise NotImplementedError

    @property
    def tags(self) -> dict[str, TargetType | FlowInput]:
        """The target and the flow of each data parameter, by name, in the order of `__call__`."""
        return {name: self._tag(name).value for name in self._parameters}

    @property
    def regions_of(self) -> RegionsOf:
        """The function that gives the regions of a model that the algorithm targets."""
        return cast(_Target, self._tag(self._target)).regions_of

    def orchestrate(self, **tags: TargetType | FlowInput) -> Self:
        """Return a new instance with other values for its tags.

        Args:
            tags: The target or the flows to change, by the name of their tag.

        Raises:
            TypeError: If a name is not a tag, or if a value does not fit its tag.
        """
        if unknown := sorted(tags.keys() - set(self._parameters)):
            msg = f"The algorithm {type(self).__name__} has no tag {', '.join(unknown)}."
            raise TypeError(msg)

        # Make a tag of each value, which checks that the value fits.
        overrides = {
            name: target(cast(TargetType, value))
            if name == self._target
            else data(cast(FlowInput, value))
            for name, value in tags.items()
        }

        # Keep only the overrides that change the tag of the class, so that two instances with the
        # same tags are equal.
        merged = {**self._overrides, **overrides}
        changed = {name: tag for name, tag in merged.items() if tag != self._tags[name]}

        # The instance is frozen, so set the overrides on a copy with `object.__setattr__`.
        result = dataclasses.replace(self)
        object.__setattr__(result, "_overrides", changed)
        return result

    def _tag(self, name: str) -> _Tag:
        """Return the tag `name` of this instance: its override, or the tag of its class."""
        return self._overrides[name] if name in self._overrides else self._tags[name]

    def __or__(self, other: Algorithm | AlgorithmGroup) -> AlgorithmGroup:
        return AlgorithmGroup((self,)) | other

    @override
    def __repr__(self) -> str:
        """Return the code that makes this instance: the constructor, then `orchestrate`."""
        fields = [field for field in dataclasses.fields(self) if field.repr]
        hyperparameters = ", ".join(
            f"{field.name}={getattr(self, field.name)!r}" for field in fields
        )
        text = f"{type(self).__qualname__}({hyperparameters})"

        if self._overrides:
            tags = ", ".join(f"{name}={tag.value!r}" for name, tag in self._overrides.items())
            text += f".orchestrate({tags})"
        return text


class FunctionAlgorithm[**OrchestrationParameters](Algorithm):
    """An algorithm that the `algorithm` decorator made from a function.

    Its type has the signature of the direct call: the parameters of the function before the `*`.
    """

    if TYPE_CHECKING:

        @override
        def __call__(  # pyrefly: ignore[bad-override]
            self, *args: OrchestrationParameters.args, **kwargs: OrchestrationParameters.kwargs
        ) -> None:
            """Run the function on a module and its data, without orchestration."""


def not_an_algorithm(value: object, expected: str) -> TypeError:
    """Return the error for a value that is not an algorithm, with a hint if it is a class."""
    got = type(value).__name__
    if isinstance(value, type) and issubclass(value, Algorithm):
        got = f"the class {value.__name__}. Make an instance: {value.__name__}()"
    msg = f"Expected {expected}, got {got}."
    return TypeError(msg)


@dataclasses.dataclass(frozen=True)
class AlgorithmGroup:
    """Algorithms that run one after the other, in order. Make one with `|`.

    If an algorithm targets a module, the algorithms on that module and on the regions in it
    run in this order. Each algorithm runs on its regions in graph order.

    Args:
        algorithms: The algorithms, in the order that they run.

    Raises:
        ValueError: If `algorithms` is empty.
        TypeError: If a member of `algorithms` is not an `Algorithm`.
    """

    algorithms: tuple[Algorithm, ...]

    def __post_init__(self) -> None:
        if not self.algorithms:
            msg = "An AlgorithmGroup must have at least one algorithm."
            raise ValueError(msg)
        for member in self.algorithms:
            if not isinstance(member, Algorithm):
                raise not_an_algorithm(member, "an Algorithm in the AlgorithmGroup")

    def __or__(self, other: Algorithm | AlgorithmGroup) -> AlgorithmGroup:
        match other:
            case Algorithm():
                return AlgorithmGroup((*self.algorithms, other))
            case AlgorithmGroup():
                return AlgorithmGroup((*self.algorithms, *other.algorithms))
            case _:
                return NotImplemented


class _AlgorithmClass[**Hyperparameters, **OrchestrationParameters](Protocol):
    """The class that the decorator makes. Its constructor takes the hyperparameters."""

    def __call__(
        self, *args: Hyperparameters.args, **kwargs: Hyperparameters.kwargs
    ) -> FunctionAlgorithm[OrchestrationParameters]: ...


class _Decorator(Protocol):
    # The decorator path is more restrictive in orchestration arguments.
    # This is primarily due to typing and allowing for pylance etc to give proper
    # type annotations.

    # An algorithm can be: single module, two data params, optional Hparams.
    @overload
    def __call__[Target, Data1, Data2, **Hyperparameters](
        self, fn: Callable[Concatenate[Target, Data1, Data2, Hyperparameters], None]
    ) -> _AlgorithmClass[Hyperparameters, [Target, Data1, Data2]]: ...

    # An algorithm can be: single module, single data, optional Hparams.
    @overload
    def __call__[Target, Data1, **Hyperparameters](
        self, fn: Callable[Concatenate[Target, Data1, Hyperparameters], None]
    ) -> _AlgorithmClass[Hyperparameters, [Target, Data1]]: ...

    # An algorithm can be: single module, no data, optional Hparams.
    @overload
    def __call__[Target, **Hyperparameters](
        self, fn: Callable[Concatenate[Target, Hyperparameters], None]
    ) -> _AlgorithmClass[Hyperparameters, [Target]]: ...


def algorithm(**tags: _Tag) -> _Decorator:
    """Turn a function into an `Algorithm` class.

    The class is the same as one written by hand. Each keyword is the tag of the parameter of the
    function with the same name. The parameters before the `*` are the target and the data
    parameters, and the keyword-only parameters are the hyperparameters.

    Args:
        tags: The tag of each parameter before the `*`, from `ff.orchestration.target` or
            `ff.orchestration.data`, by name.

    Raises:
        TypeError: If a value is not a tag, if the function has a parameter that is not a normal
            or a keyword-only parameter, if a parameter before the `*` has no tag, if a
            keyword-only parameter has a tag, if the function does not have one target, or if
            it has more than two data parameters.
    """
    if not_tags := sorted(name for name, tag in tags.items() if not isinstance(tag, _Tag)):
        msg = f"The decorator arguments {', '.join(not_tags)} are not tags. Wrap each value in `ff.orchestration.target(...)` or `ff.orchestration.data(...)`."
        raise TypeError(msg)

    def decorate(fn: Callable[..., None]) -> type[Algorithm]:
        parameters = list(inspect.signature(fn).parameters.values())

        supported = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        if unsupported := [p.name for p in parameters if p.kind not in supported]:
            msg = f"The function {fn.__name__} has the parameters {', '.join(unsupported)}, which orchestration cannot give by name. Use normal parameters for the tags, and keyword-only parameters after a `*` for the hyperparameters."
            raise TypeError(msg)

        tagged = [p for p in parameters if p.kind is not inspect.Parameter.KEYWORD_ONLY]
        hyperparameters = [p for p in parameters if p.kind is inspect.Parameter.KEYWORD_ONLY]

        if untagged := [p.name for p in tagged if p.name not in tags]:
            msg = f"The function parameters {', '.join(untagged)} of {fn.__name__} have no tag in the decorator. Give each a tag there, or make it a hyperparameter after a `*`."
            raise TypeError(msg)

        if misplaced := sorted(tags.keys() & {p.name for p in hyperparameters}):
            msg = f"The algorithm {fn.__name__} has tags on the keyword-only parameters {', '.join(misplaced)}. Put the tagged parameters before the `*`."
            raise TypeError(msg)

        if len(tagged) - 1 > _MAX_DATA:
            msg = f"The algorithm {fn.__name__} has {len(tagged) - 1} data parameters, but the decorator takes at most {_MAX_DATA}. Write the algorithm as an `ff.Algorithm` subclass."
            raise TypeError(msg)

        # `__init_subclass__` reads the tagged parameters from the signature of `__call__`.
        call_self = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)
        signature = inspect.Signature([call_self, *tagged])

        def __call__(self: Algorithm, *args: Any, **kwargs: Any) -> None:
            arguments = signature.bind(self, *args, **kwargs).arguments
            del arguments["self"]
            fn(**arguments, **{p.name: getattr(self, p.name) for p in hyperparameters})

        __call__.__signature__ = signature  # pyrefly: ignore[missing-attribute]
        namespace: dict[str, Any] = {
            **tags,
            "__call__": __call__,
            "__annotations__": {
                p.name: Any if p.annotation is inspect.Parameter.empty else p.annotation
                for p in hyperparameters
            },
            **{p.name: p.default for p in hyperparameters if p.default is not p.empty},
            "__doc__": fn.__doc__,
            "__module__": fn.__module__,
            "__qualname__": fn.__qualname__,
        }
        return type(fn.__name__, (FunctionAlgorithm,), namespace)

    return cast(_Decorator, decorate)


def as_delegate(algorithm: Algorithm) -> tuple[Callable[..., None], list[FlowInput]]:
    """Return the algorithm as a function `fn(module, *data, layer_name)`, and its data flows.

    The engine gives the module and then the data by position. The function gives each to the
    parameter of its tag, by name. If the algorithm has a hyperparameter `layer_name` that is not
    set, the function sets it to the `layer_name` of the call.
    """
    names = [name for name in algorithm._parameters if name != algorithm._target]
    flows = [cast(FlowInput, algorithm.tags[name]) for name in names]
    hyperparameters = {field.name for field in dataclasses.fields(algorithm)}
    needs_layer_name = "layer_name" in hyperparameters and not getattr(algorithm, "layer_name")

    def run(module: torch.nn.Module, *values: Any, layer_name: str) -> None:
        instance = algorithm
        if needs_layer_name:
            # Not `dataclasses.replace`, which loses the `_overrides` of `orchestrate`.
            instance = copy.copy(algorithm)
            object.__setattr__(instance, "layer_name", layer_name)
        instance(**{algorithm._target: module, **dict(zip(names, values, strict=True))})

    run.__name__ = type(algorithm).__name__  # For the instructions in debug output.
    return run, flows


def subgraph_specs(model: torch.nn.Module, algorithms: Sequence[Algorithm]) -> list[SubgraphSpec]:
    """Return one spec for each region that each algorithm targets, in the order given.

    Raises:
        NoTargetsFound: If the target of an algorithm matches no regions of `model`.
    """
    specs: list[SubgraphSpec] = []
    # The name is `member`, because `algorithm` is the decorator of this module.
    for group_index, member in enumerate(algorithms):
        if not (regions := list(member.regions_of(model))):
            msg = f"The target of {member!r} matched no regions on {type(model).__name__}."
            raise NoTargetsFound(msg)
        fn, flows = as_delegate(member)
        specs.extend(
            SubgraphSpec(region=region, fn=fn, flows=flows, group_index=group_index)
            for region in regions
        )
    return specs
