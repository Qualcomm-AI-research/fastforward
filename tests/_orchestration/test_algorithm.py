# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import copy
import dataclasses
import pickle

from typing import Any, assert_type, override

import fastforward as ff
import pytest
import torch

from fastforward._orchestration.algorithm import AlgorithmGroup, FunctionAlgorithm, as_delegate
from fastforward._orchestration.data_flow import InputActivations

from ._models import TinyModel

_ORIGINAL = InputActivations("original")
_QUANTIZED = InputActivations("quantized")


def _record(module: torch.nn.Module, *values: Any) -> None:
    """Record a call of an algorithm on the module that the call got."""
    vars(module).setdefault("calls", []).append(values)


def _calls(module: torch.nn.Module) -> list[tuple[Any, ...]]:
    """The calls of the algorithms on `module`, in order."""
    calls: list[tuple[Any, ...]] = vars(module).get("calls", [])
    return calls


class Scale(ff.Algorithm):
    """Record the call on the module."""

    module = ff.orchestration.target(torch.nn.Linear)
    inputs = ff.orchestration.data(_ORIGINAL)

    factor: float = 2.0

    def __call__(self, module: torch.nn.Module, inputs: torch.Tensor) -> None:
        _record(module, inputs, self.factor)


class SmallScale(Scale):
    factor: float = 0.5


class ScaleTwice(Scale):
    def __call__(self, module: torch.nn.Module, inputs: torch.Tensor) -> None:
        super().__call__(module, inputs)
        super().__call__(module, inputs)


@ff.orchestration.algorithm(
    module=ff.orchestration.target(torch.nn.Linear), inputs=ff.orchestration.data(_ORIGINAL)
)
def scale(module: torch.nn.Module, inputs: torch.Tensor, *, factor: float = 2.0) -> None:
    """Record the call on the module."""
    _record(module, inputs, factor)


@ff.orchestration.algorithm(module=ff.orchestration.target(torch.nn.Conv2d))
def data_free(module: torch.nn.Module) -> None:
    _record(module)


@ff.orchestration.algorithm(
    module=ff.orchestration.target(torch.nn.Linear),
    original=ff.orchestration.data(_ORIGINAL),
    quantized=ff.orchestration.data(_QUANTIZED),
)
def compare(module: torch.nn.Module, original: torch.Tensor, quantized: torch.Tensor) -> None:
    _record(module, original, quantized)


class MixedScale(ff.Algorithm):
    """Record the call on the module, with the data first and another name for the target."""

    inputs = ff.orchestration.data(_ORIGINAL)
    where = ff.orchestration.target(torch.nn.Linear)

    def __call__(self, inputs: torch.Tensor, where: torch.nn.Linear) -> None:
        _record(where, inputs)


@ff.orchestration.algorithm(
    where=ff.orchestration.target(torch.nn.Linear), inputs=ff.orchestration.data(_ORIGINAL)
)
def mixed_scale(inputs: torch.Tensor, where: torch.nn.Linear) -> None:
    _record(where, inputs)


_TARGET = ff.orchestration.target(torch.nn.Linear)
_DATA = ff.orchestration.data(_ORIGINAL)

both_forms = pytest.mark.parametrize("algorithm", [Scale, scale], ids=["class", "decorator"])


@both_forms
def test_constructor_takes_the_hyperparameters(algorithm: Any) -> None:
    # GIVEN an algorithm
    # WHEN we make instances with and without hyperparameters
    default = algorithm()
    custom = algorithm(factor=3.0)

    # THEN the instances have the values, and the repr shows them
    assert (default.factor, custom.factor) == (2.0, 3.0)
    assert repr(custom) == f"{algorithm.__name__}(factor=3.0)"


def test_decorator_makes_an_algorithm_class() -> None:
    # GIVEN an algorithm made with the decorator
    # WHEN we make an instance
    instance = scale()

    # THEN the class is an Algorithm with the name and docstring of the function
    assert isinstance(instance, ff.Algorithm)
    assert type(instance).__name__ == "scale"
    assert type(instance).__doc__ == "Record the call on the module."


@both_forms
@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((3.0,), {}, "positional argument"),
        ((), {"fctor": 3.0}, "unexpected keyword argument 'fctor'"),
        ((), {"module": _QUANTIZED}, "unexpected keyword argument 'module'"),
        ((), {"inputs": _QUANTIZED}, "unexpected keyword argument 'inputs'"),
    ],
    ids=["positional", "unknown", "target", "data"],
)
def test_constructor_takes_only_hyperparameters_by_name(
    algorithm: Any, args: tuple[Any, ...], kwargs: dict[str, Any], match: str
) -> None:
    # GIVEN an argument that is not a hyperparameter by name
    # WHEN we make an instance with it
    # THEN it raises a TypeError, because `orchestrate` changes the tags
    with pytest.raises(TypeError, match=match):
        algorithm(*args, **kwargs)


def test_hyperparameter_without_a_default_is_required() -> None:
    # GIVEN an algorithm with a hyperparameter that has no default
    @ff.orchestration.algorithm(module=ff.orchestration.target(torch.nn.Linear))
    def fn(module: torch.nn.Module, *, factor: float) -> None: ...

    # WHEN we make an instance without it
    # THEN it raises a TypeError that names the hyperparameter
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'factor'"):
        fn()  # pyrefly: ignore[missing-argument]
    assert fn(factor=2.0).factor == 2.0  # pyrefly: ignore[missing-attribute]


def test_decorator_takes_a_hyperparameter_without_an_annotation() -> None:
    # GIVEN a function with a hyperparameter that has no annotation
    @ff.orchestration.algorithm(module=ff.orchestration.target(torch.nn.Linear))
    # pyrefly: ignore[implicit-any-parameter]
    def fn(module, *, factor=2.0):  # noqa: ANN001, ANN202
        _record(module, factor)

    module = torch.nn.Linear(2, 2)

    # WHEN we make instances and call them
    fn()(module)
    fn(factor=3.0)(module)

    # THEN the function gets the default and the given value
    assert _calls(module) == [(2.0,), (3.0,)]


def test_hyperparameters_are_frozen() -> None:
    # GIVEN an instance
    algorithm = Scale()

    # WHEN we set a hyperparameter
    # THEN it raises, because a change makes a new instance
    with pytest.raises(dataclasses.FrozenInstanceError):
        algorithm.factor = 3.0  # pyrefly: ignore[read-only]


@both_forms
def test_direct_call_runs_the_algorithm_without_orchestration(algorithm: Any) -> None:
    # GIVEN an instance and a module with its data
    module = torch.nn.Linear(2, 2)
    inputs = torch.ones(2)

    # WHEN we call the instance
    algorithm(factor=3.0)(module, inputs)

    # THEN the algorithm gets the module, the data and the hyperparameters
    assert _calls(module) == [(inputs, 3.0)]


def test_direct_call_gives_each_data_parameter_its_data() -> None:
    # GIVEN an algorithm with two data parameters
    module = torch.nn.Linear(2, 2)
    original, quantized = torch.zeros(2), torch.ones(2)

    # WHEN we call it by position, and by name in another order
    compare()(module, original, quantized)
    # The types of a decorated direct call are positional-only, so a call by name is untyped.
    by_name: Any = compare()
    by_name(quantized=quantized, module=module, original=original)

    # THEN each parameter gets its data
    assert _calls(module) == [(original, quantized)] * 2


@both_forms
def test_direct_call_rejects_a_missing_data_argument(algorithm: Any) -> None:
    # GIVEN an instance
    # WHEN we call it without its data
    # THEN it raises a TypeError that names the data parameter
    with pytest.raises(TypeError, match="inputs"):
        algorithm()(torch.nn.Linear(2, 2))


def test_decorator_types_the_constructor_and_the_direct_call() -> None:
    # GIVEN an algorithm made with the decorator
    # WHEN we make an instance
    instance = scale(factor=3.0)

    # THEN mypy knows the hyperparameters and the parameters of the direct call
    assert_type(instance, FunctionAlgorithm[[torch.nn.Module, torch.Tensor]])
    assert_type(data_free(), FunctionAlgorithm[[torch.nn.Module]])
    assert_type(compare(), FunctionAlgorithm[[torch.nn.Module, torch.Tensor, torch.Tensor]])
    scale(factor="3.0")  # pyrefly: ignore[bad-argument-type]


def test_decorator_types_an_instance_as_an_algorithm_for_a_data_parameter_of_type_any() -> None:
    # GIVEN a function with a data parameter of type Any, which makes mypy give up on the
    # overloads of the decorator
    @ff.orchestration.algorithm(
        module=ff.orchestration.target(torch.nn.Linear), inputs=ff.orchestration.data(_ORIGINAL)
    )
    def any_data(module: torch.nn.Module, inputs: Any, *, factor: float = 2.0) -> None:
        pass

    # WHEN we make an instance
    instance = any_data()

    # THEN mypy still knows that it is an algorithm, and it is one
    assert_type(instance, FunctionAlgorithm[Any])  # pyrefly: ignore[assert-type]
    assert isinstance(instance | instance, AlgorithmGroup)


def test_class_takes_three_data_parameters() -> None:
    # GIVEN a class with three data parameters
    class Three(ff.Algorithm):
        module = ff.orchestration.target(torch.nn.Linear)
        first = ff.orchestration.data(_ORIGINAL)
        second = ff.orchestration.data(_QUANTIZED)
        third = ff.orchestration.data(_ORIGINAL)

        def __call__(
            self,
            module: torch.nn.Module,
            first: torch.Tensor,
            second: torch.Tensor,
            third: torch.Tensor,
        ) -> None:
            _record(module, first, second, third)

    module = torch.nn.Linear(2, 2)
    values = [torch.full((2,), float(index)) for index in range(3)]

    # WHEN we call it
    instance = Three()
    instance(module, *values)

    # THEN each data parameter gets its data, and each has a tag
    assert _calls(module) == [tuple(values)]
    assert list(instance.tags) == ["module", "first", "second", "third"]


@both_forms
def test_default_tags(algorithm: Any, tiny_model: TinyModel) -> None:
    # GIVEN an instance with the default tags
    instance = algorithm()

    # THEN it has the default target and flows
    assert instance.regions_of(tiny_model) == [tiny_model.linear1, tiny_model.linear2]
    assert instance.tags == {"module": torch.nn.Linear, "inputs": _ORIGINAL}


def test_tags_are_in_the_order_of_the_parameters() -> None:
    # GIVEN algorithms without data and with two data parameters
    # THEN their tags are in the order of the parameters
    assert list(data_free().tags) == ["module"]
    assert list(compare().tags) == ["module", "original", "quantized"]


@pytest.mark.parametrize("algorithm", [MixedScale, mixed_scale], ids=["class", "decorator"])
def test_tags_match_the_parameters_by_name_in_any_order(
    algorithm: Any, tiny_model: TinyModel
) -> None:
    # GIVEN an algorithm with the data before the target, and a target that is not `module`
    instance = algorithm()
    module = torch.nn.Linear(2, 2)
    inputs = torch.ones(2)

    # WHEN we call it by position and by name
    instance(inputs, module)
    instance(where=module, inputs=inputs)

    # THEN each call gives the module to the target and the data to the data parameter
    assert _calls(module) == [(inputs,)] * 2
    assert list(instance.tags) == ["inputs", "where"]
    assert instance.regions_of(tiny_model) == [tiny_model.linear1, tiny_model.linear2]


class LinearOrConvScale(Scale):
    module = ff.orchestration.target(torch.nn.Linear, torch.nn.Conv2d)


@ff.orchestration.algorithm(module=ff.orchestration.target(torch.nn.Linear, torch.nn.Conv2d))
def linear_or_conv(module: torch.nn.Module) -> None: ...


@pytest.mark.parametrize(
    "algorithm", [LinearOrConvScale, linear_or_conv], ids=["class", "decorator"]
)
def test_target_takes_more_than_one_module_type(algorithm: Any, tiny_model: TinyModel) -> None:
    # GIVEN an algorithm whose target is two module types
    # WHEN we resolve its regions on a model with both types
    # THEN it gives the modules of both types
    assert algorithm().regions_of(tiny_model) == [
        tiny_model.linear1,
        tiny_model.linear2,
        tiny_model.conv,
    ]


def test_target_takes_an_mpath_query_and_a_function(tiny_model: TinyModel) -> None:
    # GIVEN algorithms whose target is an mpath query, and a function
    def last(model: torch.nn.Module) -> list[torch.nn.Module]:
        return [list(model.children())[-1]]

    by_query = Scale().orchestrate(module=ff.mpath.query("conv"))
    by_function = Scale().orchestrate(module=last)

    # WHEN we resolve them on the model
    # THEN each gives the module of its target
    assert by_query.regions_of(tiny_model) == [tiny_model.conv]
    assert by_function.regions_of(tiny_model) == [tiny_model.conv]


def test_a_generator_target_resolves_more_than_once(tiny_model: TinyModel) -> None:
    # GIVEN an instance whose target is a generator, which can be read only once
    algorithm = Scale().orchestrate(module=(module for module in [tiny_model.conv]))

    # WHEN we resolve its regions two times
    # THEN both give the module
    assert algorithm.regions_of(tiny_model) == [tiny_model.conv]
    assert algorithm.regions_of(tiny_model) == [tiny_model.conv]


def test_a_generator_target_is_kept_as_a_tuple(tiny_model: TinyModel) -> None:
    # GIVEN an instance whose target is a generator, which can be read only once
    algorithm = Scale().orchestrate(module=(module for module in [tiny_model.conv]))

    # WHEN we make a new instance from its tags
    copy = Scale().orchestrate(**algorithm.tags)

    # THEN the tag keeps the modules as a tuple, and the new instance is equal
    assert algorithm.tags["module"] == (tiny_model.conv,)
    assert copy == algorithm
    assert copy.regions_of(tiny_model) == [tiny_model.conv]


@pytest.mark.parametrize("make_value", [list, set], ids=["list", "set"])
def test_a_list_or_set_target_is_kept_as_a_tuple(make_value: Any, tiny_model: TinyModel) -> None:
    # GIVEN an instance whose target is a list or a set, which can change
    value = make_value([tiny_model.conv])
    algorithm = Scale().orchestrate(module=value)

    # WHEN the value changes after the tag is made
    value.clear()

    # THEN the tag keeps the modules as a tuple, and is equal to the tag of that tuple
    assert algorithm.tags["module"] == (tiny_model.conv,)
    assert algorithm == Scale().orchestrate(module=(tiny_model.conv,))
    assert algorithm.regions_of(tiny_model) == [tiny_model.conv]


def test_a_deep_copy_targets_the_copied_modules(tiny_model: TinyModel) -> None:
    # GIVEN an instance whose target is a module of the model
    algorithm = Scale().orchestrate(module=tiny_model.conv)

    # WHEN we copy the model and the instance together
    model_copy, algorithm_copy = copy.deepcopy((tiny_model, algorithm))

    # THEN the copy targets the module of the copied model
    assert algorithm_copy.regions_of(model_copy) == [model_copy.conv]


def test_pickle_keeps_the_target(tiny_model: TinyModel) -> None:
    # GIVEN an instance with another target
    algorithm = Scale().orchestrate(module=torch.nn.Conv2d)

    # WHEN we pickle and unpickle it
    loaded = pickle.loads(pickle.dumps(algorithm))  # noqa: S301

    # THEN it is equal and gives the same regions
    assert loaded == algorithm
    assert loaded.regions_of(tiny_model) == [tiny_model.conv]


@pytest.mark.parametrize(
    ("make_tag", "value", "match"),
    [
        (ff.orchestration.target, 3, "Invalid target"),
        (ff.orchestration.data, torch.nn.Linear, "A data tag needs a DataFlow or a FlowOp"),
    ],
    ids=["target", "data"],
)
def test_tags_reject_a_value_of_the_wrong_kind(make_tag: Any, value: Any, match: str) -> None:
    # GIVEN a value that does not fit the tag
    # WHEN we make the tag with it
    # THEN it raises a TypeError
    with pytest.raises(TypeError, match=match):
        make_tag(value)


@both_forms
def test_data_takes_a_flow_op(algorithm: Any) -> None:
    # GIVEN a flow op
    def first(activations: Any) -> Any:
        return next(iter(activations))

    op = ff.orchestration.FlowOp(first, activations=_ORIGINAL)

    # WHEN we give it to a data parameter
    changed = algorithm().orchestrate(inputs=op)

    # THEN the data parameter has the flow op
    assert changed.tags["inputs"] is op


def test_subclass_keeps_the_tags_and_changes_a_default() -> None:
    # GIVEN a subclass with another default
    # WHEN we make an instance
    algorithm = SmallScale()

    # THEN it has the new default and the tags of its parent
    assert algorithm.factor == 0.5
    assert algorithm.tags == Scale().tags


def test_subclass_changes_a_tag_and_keeps_the_other(tiny_model: TinyModel) -> None:
    # GIVEN subclasses with another target, and with another flow
    class ConvScale(Scale):
        module = ff.orchestration.target(torch.nn.Conv2d)

    class QuantizedScale(Scale):
        inputs = ff.orchestration.data(_QUANTIZED)

    # THEN each has its new tag and the other tag of its parent
    assert ConvScale().tags == {"module": torch.nn.Conv2d, "inputs": _ORIGINAL}
    assert ConvScale().regions_of(tiny_model) == [tiny_model.conv]
    assert QuantizedScale().tags == {"module": torch.nn.Linear, "inputs": _QUANTIZED}


def test_subclass_adds_a_data_parameter() -> None:
    # GIVEN a subclass with one more data parameter
    class ScaleBoth(Scale):
        quantized = ff.orchestration.data(_QUANTIZED)

        def __call__(
            self, module: torch.nn.Module, inputs: torch.Tensor, quantized: torch.Tensor
        ) -> None:
            _record(module, inputs, quantized, self.factor)

    module = torch.nn.Linear(2, 2)
    original, quantized = torch.zeros(2), torch.ones(2)

    # WHEN we call it
    ScaleBoth()(module, original, quantized)

    # THEN it gets the data of both flows, and has the tags of its parent and the new tag
    assert _calls(module) == [(original, quantized, 2.0)]
    assert ScaleBoth().tags == {
        "module": torch.nn.Linear,
        "inputs": _ORIGINAL,
        "quantized": _QUANTIZED,
    }


def test_subclass_calls_its_parent() -> None:
    # GIVEN a subclass whose `__call__` calls the one of its parent
    module = torch.nn.Linear(2, 2)
    inputs = torch.ones(2)

    # WHEN we call it
    ScaleTwice(factor=3.0)(module, inputs)

    # THEN the parent ran two times with the hyperparameters of the subclass
    assert _calls(module) == [(inputs, 3.0), (inputs, 3.0)]


def test_subclass_of_a_decorator_algorithm_changes_a_default() -> None:
    # GIVEN a subclass of an algorithm that the decorator made, with another default
    class SmallFunctionScale(scale):  # pyrefly: ignore[invalid-inheritance, not-a-type]
        factor: float = 0.5

    module = torch.nn.Linear(2, 2)
    inputs = torch.ones(2)

    # WHEN we call an instance
    SmallFunctionScale()(module, inputs)

    # THEN the function gets the new default, and the subclass has the tags of its parent
    assert _calls(module) == [(inputs, 0.5)]
    assert SmallFunctionScale().tags == scale().tags


@both_forms
def test_subclass_rejects_a_default_without_an_annotation(algorithm: Any) -> None:
    # GIVEN the body of a subclass that sets an inherited hyperparameter without an annotation
    namespace = {"factor": 0.5}

    # WHEN Python makes the class
    # THEN it raises a TypeError that names the hyperparameter, because the dataclass would
    # ignore the new default
    with pytest.raises(TypeError, match="hyperparameters factor without an annotation"):
        type("Bad", (algorithm,), namespace)


def test_class_without_call_is_a_base(tiny_model: TinyModel) -> None:
    # GIVEN a class with tags and a hyperparameter, without `__call__`
    class Base(ff.Algorithm):
        module = ff.orchestration.target(torch.nn.Conv2d)
        inputs = ff.orchestration.data(_ORIGINAL)

        factor: float = 1.0

    # WHEN a subclass adds `__call__`
    class Child(Base):
        def __call__(self, module: torch.nn.Module, inputs: torch.Tensor) -> None: ...

    # THEN the subclass has the tags and the hyperparameters of the base
    assert Child(factor=2.0).factor == 2.0
    assert Child().tags == {"module": torch.nn.Conv2d, "inputs": _ORIGINAL}
    assert Child().regions_of(tiny_model) == [tiny_model.conv]


def test_subclass_keeps_the_tags_of_each_base() -> None:
    # GIVEN two bases, each with one tag
    class HasModule(ff.Algorithm):
        module = ff.orchestration.target(torch.nn.Linear)

    class HasInputs(ff.Algorithm):
        inputs = ff.orchestration.data(_ORIGINAL)

    # WHEN a subclass of both adds `__call__`
    class Child(HasModule, HasInputs):
        def __call__(self, module: torch.nn.Module, inputs: torch.Tensor) -> None: ...

    # THEN the subclass has the tags of both bases
    assert Child().tags == {"module": torch.nn.Linear, "inputs": _ORIGINAL}


def test_subclass_takes_each_tag_from_the_first_class_in_the_mro() -> None:
    # GIVEN a diamond: a base with a tag, and two subclasses, of which only the second changes it
    class Base(ff.Algorithm):
        module = ff.orchestration.target(torch.nn.Linear)
        inputs = ff.orchestration.data(_ORIGINAL)

    class Keeps(Base):
        pass

    class Changes(Base):
        inputs = ff.orchestration.data(_QUANTIZED)

    # WHEN a subclass of both adds `__call__`
    class Child(Keeps, Changes):
        def __call__(self, module: torch.nn.Module, inputs: torch.Tensor) -> None: ...

    # THEN the tag comes from `Changes`, which is before `Base` in the MRO
    assert Child().tags["inputs"] == _QUANTIZED


@pytest.mark.parametrize(
    ("namespace", "match"),
    [
        ({"__call__": lambda self, module: None}, "needs one target, got 0"),
        (
            {
                "module": _TARGET,
                "other": ff.orchestration.target(torch.nn.Conv2d),
                "__call__": lambda self, module, other: None,
            },
            "needs one target, got 2",
        ),
        (
            {"module": _TARGET, "__call__": lambda self, module, inputs: None},
            "parameter inputs of the algorithm Bad has no tag",
        ),
        (
            {"module": _TARGET, "inputs": _DATA, "__call__": lambda self, module: None},
            "has no parameter inputs",
        ),
        (
            {
                "module": _TARGET,
                "inputs": _DATA,
                "__annotations__": {"inputs": torch.Tensor},
                "__call__": lambda self, module, inputs: None,
            },
            "names inputs .* are tags and hyperparameters",
        ),
        (
            {"module": _TARGET, "__call__": lambda self, module, /: None},
            "module .* must be a normal parameter",
        ),
    ],
    ids=["no-target", "two-targets", "untagged", "unknown-tag", "annotated-tag", "positional-only"],
)
def test_class_rejects_a_call_that_does_not_fit_its_tags(
    namespace: dict[str, Any], match: str
) -> None:
    # GIVEN the body of a class whose `__call__` does not fit its tags
    # WHEN Python makes the class
    # THEN it raises a TypeError
    with pytest.raises(TypeError, match=match):
        type("Bad", (ff.Algorithm,), namespace)


@pytest.mark.parametrize(
    ("base", "child"),
    [
        (
            {"__annotations__": {"inputs": float}, "inputs": 1.0},
            {"module": _TARGET, "inputs": _DATA},
        ),
        (
            {"module": _TARGET, "inputs": _DATA},
            {"__annotations__": {"inputs": float}, "inputs": 1.0},
        ),
    ],
    ids=["tag-on-inherited-hyperparameter", "hyperparameter-on-inherited-tag"],
)
def test_subclass_rejects_a_name_that_is_a_tag_and_a_hyperparameter(
    base: dict[str, Any], child: dict[str, Any]
) -> None:
    # GIVEN a base that makes `inputs` one of a tag or a hyperparameter
    base_class = type("Base", (ff.Algorithm,), base)

    # WHEN a subclass makes `inputs` the other
    # THEN it raises a TypeError that names `inputs`
    with pytest.raises(TypeError, match="names inputs .* are tags and hyperparameters"):
        type("Bad", (base_class,), {**child, "__call__": lambda self, module, inputs: None})


@pytest.mark.parametrize(
    ("tags", "fn", "match"),
    [
        (
            {"module": torch.nn.Linear},
            lambda module: None,
            "decorator arguments module are not tags",
        ),
        (
            {"module": _TARGET},
            lambda module, factor=2.0: None,
            "function parameters factor of .* no tag.*after a `\\*`",
        ),
        ({"module": _TARGET, "inputs": _DATA}, lambda module, *, inputs: None, "keyword-only"),
        ({"module": _TARGET, "inputs": _DATA}, lambda module: None, "has no parameter inputs"),
        ({"inputs": _DATA}, lambda inputs: None, "needs one target, got 0"),
        (
            {"module": _TARGET, "a": _DATA, "b": _DATA, "c": _DATA},
            lambda module, a, b, c: None,
            "has 3 data parameters.*`ff.Algorithm` subclass",
        ),
        ({"module": _TARGET}, lambda module, *rest: None, "parameters rest, which orchestration"),
        (
            {"module": _TARGET},
            lambda module, *, factor=2.0, **extra: None,
            "parameters extra, which orchestration",
        ),
        (
            {"module": _TARGET, "inputs": _DATA},
            lambda module, inputs, /: None,
            "parameters module, inputs, which orchestration",
        ),
    ],
    ids=[
        "not-a-tag",
        "untagged",
        "tagged-hyperparameter",
        "unknown-tag",
        "no-target",
        "three-data",
        "var-positional",
        "var-keyword",
        "positional-only",
    ],
)
def test_decorator_rejects_a_function_that_does_not_fit_its_tags(
    tags: dict[str, Any], fn: Any, match: str
) -> None:
    # GIVEN tags and a function that does not fit them
    # WHEN we decorate the function
    # THEN it raises a TypeError
    with pytest.raises(TypeError, match=match):
        ff.orchestration.algorithm(**tags)(fn)


@pytest.mark.parametrize("name", ["tags", "regions_of", "orchestrate"])
def test_class_rejects_a_hyperparameter_that_hides_a_member(name: str) -> None:
    # GIVEN the body of a subclass with a hyperparameter that has the name of a member
    namespace = {"__annotations__": {name: int}, name: 1}

    # WHEN Python makes the class
    # THEN it raises a TypeError that names the hyperparameter
    with pytest.raises(TypeError, match=f"hyperparameters {name} .* hide members"):
        type("Bad", (Scale,), namespace)


def test_decorator_rejects_a_hyperparameter_that_hides_a_member() -> None:
    # GIVEN a function with a hyperparameter that has the name of a member
    def fn(module: torch.nn.Module, *, tags: int = 3) -> None: ...

    # WHEN we decorate the function
    # THEN it raises a TypeError that names the hyperparameter
    with pytest.raises(TypeError, match="hyperparameters tags .* hide members"):
        ff.orchestration.algorithm(module=_TARGET)(fn)


@both_forms
def test_orchestrate_returns_a_new_instance(algorithm: Any, tiny_model: TinyModel) -> None:
    # GIVEN an instance with a hyperparameter
    module = tiny_model.conv
    instance = algorithm(factor=3.0)

    # WHEN we change the tags
    changed = instance.orchestrate(module=module, inputs=_QUANTIZED)

    # THEN the new instance has the new values and the same hyperparameters
    assert changed.regions_of(tiny_model) == [module]
    assert changed.tags == {"module": module, "inputs": _QUANTIZED}
    assert type(changed) is type(instance)
    assert changed.factor == 3.0
    # THEN the old instance did not change
    assert instance.tags == {"module": torch.nn.Linear, "inputs": _ORIGINAL}


@pytest.mark.parametrize("algorithm", [MixedScale, mixed_scale], ids=["class", "decorator"])
def test_orchestrate_changes_a_target_with_another_name(
    algorithm: Any, tiny_model: TinyModel
) -> None:
    # GIVEN an instance whose target is not `module`
    # WHEN we change the target by its name
    changed = algorithm().orchestrate(where=tiny_model.conv)

    # THEN the new instance has the new target
    assert changed.regions_of(tiny_model) == [tiny_model.conv]
    assert changed.tags == {"inputs": _ORIGINAL, "where": tiny_model.conv}


def test_repr_shows_the_overrides(tiny_model: TinyModel) -> None:
    # GIVEN instances with and without overrides
    module = tiny_model.conv

    # WHEN we read the repr
    # THEN it is the code that makes the instance, so that equal instances print the same
    assert repr(Scale()) == "Scale(factor=2.0)"
    assert repr(Scale().orchestrate(module=torch.nn.Linear)) == "Scale(factor=2.0)"
    assert repr(Scale().orchestrate(module=module, inputs=_QUANTIZED)) == (
        f"Scale(factor=2.0).orchestrate(module={module!r}, inputs={_QUANTIZED!r})"
    )


def test_orchestrate_keeps_earlier_overrides(tiny_model: TinyModel) -> None:
    # GIVEN an instance with another target
    module = tiny_model.conv
    algorithm = Scale().orchestrate(module=module)

    # WHEN we change only a flow
    changed = algorithm.orchestrate(inputs=_QUANTIZED)

    # THEN the target stays
    assert changed.regions_of(tiny_model) == [module]
    assert changed.tags["inputs"] == _QUANTIZED


@pytest.mark.parametrize(
    ("tags", "match"),
    [
        ({"input": _QUANTIZED}, "has no tag input"),
        ({"module": _QUANTIZED}, "Invalid target"),
        ({"inputs": torch.nn.Linear}, "A data tag needs a DataFlow or a FlowOp"),
    ],
    ids=["unknown-tag", "flow-for-target", "target-for-data"],
)
def test_orchestrate_rejects_a_value_that_does_not_fit(tags: dict[str, Any], match: str) -> None:
    # GIVEN an instance
    # WHEN we give a name that is not a tag, or a value that does not fit its tag
    # THEN it raises a TypeError
    with pytest.raises(TypeError, match=match):
        Scale().orchestrate(**tags)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (Scale(factor=3.0), Scale(factor=3.0)),
        (Scale().orchestrate(module=torch.nn.Conv2d), Scale().orchestrate(module=torch.nn.Conv2d)),
        (Scale().orchestrate(module=torch.nn.Linear), Scale()),
        (Scale().orchestrate(inputs=_QUANTIZED).orchestrate(inputs=_ORIGINAL), Scale()),
    ],
    ids=[
        "hyperparameters",
        "overrides",
        "override-with-the-default",
        "override-back-to-the-default",
    ],
)
def test_instances_with_the_same_values_are_equal(first: Any, second: Any) -> None:
    # GIVEN two instances of the same class, with the same hyperparameters and tags
    # THEN they are equal, with an equal hash
    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (Scale(factor=3.0), Scale()),
        (Scale().orchestrate(inputs=_QUANTIZED), Scale()),
        (SmallScale(factor=2.0), Scale(factor=2.0)),
    ],
    ids=["hyperparameter", "override", "class"],
)
def test_instances_with_other_values_are_not_equal(first: Any, second: Any) -> None:
    # GIVEN two instances that differ in the class, the hyperparameters or the tags
    # THEN they are not equal
    assert first != second


def test_or_makes_an_ordered_group() -> None:
    # GIVEN three instances, from a class and from functions
    first, second, third = Scale(), data_free(), scale(factor=3.0)

    # WHEN we join them with `|`
    group = first | second | third

    # THEN the group has them in order, joining groups keeps the order, and the groups are equal
    assert group.algorithms == (first, second, third)
    assert first | (second | third) == group
    assert hash(first | (second | third)) == hash(group)


@pytest.mark.parametrize("left", [Scale(), Scale() | Scale()], ids=["algorithm", "group"])
def test_or_rejects_a_value_that_is_not_an_algorithm(left: Any) -> None:
    # GIVEN an instance or a group
    # WHEN we join a value that is not an algorithm
    # THEN it raises a TypeError
    with pytest.raises(TypeError, match="unsupported operand"):
        left | 3


def test_group_rejects_no_algorithms() -> None:
    # GIVEN no algorithms
    # WHEN we make a group of them
    # THEN it raises a ValueError instead of a group that runs nothing
    with pytest.raises(ValueError, match="at least one algorithm"):
        AlgorithmGroup(())


@pytest.mark.parametrize(
    ("member", "match"),
    [
        (Scale, r"got the class Scale\. Make an instance: Scale\(\)\."),
        (lambda module: None, "got function"),
    ],
)
def test_group_rejects_a_member_that_is_not_an_algorithm(member: Any, match: str) -> None:
    # GIVEN a value that is not an algorithm instance
    # WHEN we make a group with it
    # THEN it raises a TypeError instead of a group that fails after tracing
    with pytest.raises(TypeError, match=match):
        AlgorithmGroup((Scale(), member))


class NamedScale(Scale):
    """Record the call on the module, with the layer name and the overrides of the instance."""

    layer_name: str = ""

    @override
    def __call__(self, module: torch.nn.Module, inputs: torch.Tensor) -> None:
        _record(module, inputs, self.layer_name, repr(self))


@pytest.mark.parametrize(
    ("layer_name", "expected"), [("", "layers.1.q_proj"), ("mine", "mine")], ids=["unset", "set"]
)
def test_delegate_sets_an_unset_layer_name(
    layer_name: str, expected: str, tiny_model: TinyModel
) -> None:
    # GIVEN the delegate of an algorithm with a `layer_name` hyperparameter and an override
    algorithm = NamedScale(layer_name=layer_name).orchestrate(module=tiny_model.linear1)
    fn, _ = as_delegate(algorithm)

    # WHEN the scheduler calls it with the name of the region
    fn(tiny_model.linear1, "inputs", layer_name="layers.1.q_proj")

    # THEN the call gets the layer name of the user, else the name of the region
    [(_, called_layer_name, text)] = _calls(tiny_model.linear1)
    assert called_layer_name == expected

    # THEN the call keeps the override, and the algorithm does not change
    assert ".orchestrate(module=" in text
    assert algorithm.layer_name == layer_name


def test_delegate_ignores_the_layer_name_without_the_hyperparameter(
    tiny_model: TinyModel,
) -> None:
    # GIVEN the delegate of an algorithm without a `layer_name` hyperparameter
    fn, _ = as_delegate(scale())

    # WHEN the scheduler calls it with the name of the region
    fn(tiny_model.linear1, "inputs", layer_name="linear1")

    # THEN the algorithm runs with its own hyperparameters
    assert _calls(tiny_model.linear1) == [("inputs", 2.0)]
