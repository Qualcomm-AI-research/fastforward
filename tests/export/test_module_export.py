# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import dataclasses
import json
import pathlib
import pickle

from typing import Any, TypeAlias, override

import fastforward as ff
import optree
import pytest
import torch
import torch.utils._pytree as pytree

from fastforward.export._export_schemas import LegacySchemaHandler, V1SchemaHandler, V2SchemaHandler
from fastforward.export.module_export import ModuleIORecorder, _deep_dequantize, export_modules
from fastforward.quantization.quant_init import QuantizerCollection
from fastforward.quantization.strict_quantization import strict_quantization_for_module
from fastforward.testing.initialization import initialize_quantizers_to_linear_quantizer

from tests._core_package_version_utils import OPSET_VERSION

QuantizedModelFixture: TypeAlias = tuple[torch.nn.Module, QuantizerCollection, QuantizerCollection]
_WEIGHT_NAME_CANDIDATES = {"weight", "permute", "transpose", "t"}
ONNX_EXPORT_OPTIONS = {"opset_version": OPSET_VERSION}


@dataclasses.dataclass
class _ModelOutputLike:
    """A non-tuple, dict-like output container mimicking HF `ModelOutput`.

    Registered as a pytree node so it flattens the way HF outputs do during
    export. Used to verify the recorder strips such containers from stored IO.
    """

    logits: torch.Tensor
    hidden: torch.Tensor


pytree.register_pytree_node(
    _ModelOutputLike,
    lambda out: ([out.logits, out.hidden], None),
    lambda children, _context: _ModelOutputLike(*children),
)


def test_module_io_recorder(
    simple_model: QuantizedModelFixture, tmp_path: pathlib.Path, _seed_prngs: int
) -> None:
    """Test that the ModuleIORecorder can record the input and output of a module."""
    data = torch.randn(2, 32, 10)
    model, *_ = simple_model
    model_name = "test_linear_model"
    with ModuleIORecorder(model, model_name) as recorder:
        with strict_quantization_for_module(False, model):
            model(data)
        recorder.store_io_as_dict(tmp_path / f"{model_name}_input_output.pickle")
        _check_module_input_output_has_been_stored(tmp_path, model_name)


def test_module_io_recorder_flattens_structured_output(tmp_path: pathlib.Path) -> None:
    """Structured (non-tuple) outputs are flattened to a tuple of plain tensors.

    Mirrors the HF `ModelOutput` case: the deployment graph (ONNX/QNN) emits a
    flat tuple of tensors, so the recorded reference IO must do the same and must
    not retain the framework-specific container (which would also force that
    framework to be importable at unpickle time).
    """

    # GIVEN: a module whose forward returns a dict-like dataclass holding a
    # quantized and an unquantized tensor.
    class StructuredOutputModule(torch.nn.Module):
        @override
        def forward(self, x: torch.Tensor) -> _ModelOutputLike:
            return _ModelOutputLike(logits=ff.random.random_quantized((2, 2)), hidden=x)

    module = StructuredOutputModule()
    module_name = "structured_output_module"
    data = torch.randn(2, 2)

    # WHEN: recording the module IO and storing it.
    with ModuleIORecorder(module, module_name) as recorder:
        module(data)
        recorder.store_io_as_dict(tmp_path / f"{module_name}_input_output.pickle")

    # THEN: the in-memory record is a flat tuple of plain tensors with aligned
    # quantizer settings (the quantized leaf has settings, the plain one does not).
    assert isinstance(recorder.output, tuple)
    assert len(recorder.output) == 2
    assert all(not isinstance(leaf, ff.QuantizedTensor) for leaf in recorder.output)
    assert len(recorder.output_quantizer_settings) == 2
    assert recorder.output_quantizer_settings[0] is not None
    assert recorder.output_quantizer_settings[1] is None

    # THEN: the stored output is a flat tuple of plain tensors and contains no
    # `_ModelOutputLike` container.
    with open(tmp_path / f"{module_name}_input_output.pickle", "rb") as fp:
        stored = pickle.load(fp)

    assert isinstance(stored["output"], tuple)
    assert len(stored["output"]) == 2
    for leaf in stored["output"]:
        assert isinstance(leaf, torch.Tensor)
        assert not isinstance(leaf, (ff.QuantizedTensor, _ModelOutputLike))


@pytest.mark.parametrize(
    "schema_handler_type", [LegacySchemaHandler, V1SchemaHandler, V2SchemaHandler]
)
@pytest.mark.slow
def test_module_export(
    simple_model: QuantizedModelFixture,
    tmp_path: pathlib.Path,
    _seed_prngs: int,
    schema_handler_type: type,
) -> None:
    # GIVEN: a model with quantizers and a collection of modules of interest
    # (in this case linear and relu)
    data = torch.randn(2, 32, 10)
    model, activation_quantizers, parameter_quantizers = simple_model
    model_name = "test_linear_model"

    estimate_model_ranges = initialize_quantizers_to_linear_quantizer(
        model, activation_quantizers, parameter_quantizers
    )
    estimate_model_ranges(data)
    model.eval()

    # WHEN: exporting the individual modules AND the entire model.
    linear_modules = ff.mpath.search("**/[cls:torch.nn.Linear]", model)
    relu_modules = ff.mpath.search("**/[cls:torch.nn.ReLU]", model)

    modules = linear_modules | relu_modules
    schema_handler = schema_handler_type()
    paths = export_modules(
        model,
        (data,),
        modules,
        model_name,
        tmp_path,
        encoding_schema_handler=schema_handler,
        onnx_export_options=ONNX_EXPORT_OPTIONS,
    )
    model_path = export_modules(
        model,
        (data,),
        model,
        model_name,
        tmp_path,
        encoding_schema_handler=schema_handler,
        onnx_export_options=ONNX_EXPORT_OPTIONS,
    )[model_name]

    # THEN: the number of exported modules paths should match the number
    # of modules of interest.
    assert len(modules) == len(paths)

    # THEN: the individual modules should be have been exported (i.e. there
    # exists an ONNX file and an encodings file for each of them) and input
    # encodings should have been added to the modules that did not have
    # an activated input quantizer. Also, pickle files containing inputs/outputs/kwargs
    # gathered from torch hooks should be present and have a set structure.
    # Also the stem of each exported module's path should be the same as the name of
    # the module.
    for module, path in zip(modules, paths):
        assert module.full_name == paths[path].stem
        _check_module_files(paths[path], module.full_name)
        _check_module_input_output_has_been_stored(paths[path], module.full_name)

        if module.full_name != "fc1":
            _check_input_encodings_have_been_added(
                paths[path], module.full_name, schema_handler_type
            )

    # THEN: the above checks should also work when exporting the full model.
    # NB: Input encodings are not altered, since the full model has an activated
    # input quantizer, so no need to check that.
    _check_module_files(model_path, model_name)
    _check_module_input_output_has_been_stored(model_path, model_name)


def _check_module_files(path: pathlib.Path, module_name: str) -> None:
    encodings_file = path / f"{module_name}.encodings"
    onnx_file = path / f"{module_name}.onnx"

    assert encodings_file.is_file() and encodings_file.stat().st_size > 0
    assert onnx_file.is_file() and onnx_file.stat().st_size > 0


def _check_input_encodings_have_been_added(
    path: pathlib.Path, module_name: str, schema_handler_type: type
) -> None:
    encodings_file = path / f"{module_name}.encodings"

    with open(encodings_file) as fp:
        encodings_dictionary = json.load(fp)

    if schema_handler_type is LegacySchemaHandler:
        assert "input" in encodings_dictionary["activation_encodings"]
    elif schema_handler_type is V1SchemaHandler:
        assert "input" in [enc["name"] for enc in encodings_dictionary["activation_encodings"]]
    else:
        assert "input" in [enc["name"] for enc in encodings_dictionary["encodings"]]


def _check_module_input_output_has_been_stored(path: pathlib.Path, module_name: str) -> None:
    input_output_location = path / f"{module_name}_input_output.pickle"
    expected_keys = ["input", "output", "kwargs"]

    with open(input_output_location, "rb") as fp:
        input_output_dictionary = pickle.load(fp)

    assert isinstance(input_output_dictionary, dict)
    assert set(expected_keys) <= set(input_output_dictionary.keys())

    assert len(input_output_dictionary["input"]) == 1
    assert len(input_output_dictionary["output"]) == 1

    assert isinstance(input_output_dictionary["input"][0], torch.Tensor)
    assert isinstance(input_output_dictionary["output"][0], torch.Tensor)
    assert input_output_dictionary["kwargs"] == {}


@pytest.mark.parametrize(
    "schema_handler_type", [LegacySchemaHandler, V1SchemaHandler, V2SchemaHandler]
)
@pytest.mark.slow
def test_schema_handler_cleared_between_modules(
    simple_model: QuantizedModelFixture,
    tmp_path: pathlib.Path,
    schema_handler_type: type,
) -> None:
    # GIVEN a model dummy data and a schema handler
    data = torch.randn(2, 32, 10)
    model, activation_quantizers, parameter_quantizers = simple_model

    estimate_ranges = initialize_quantizers_to_linear_quantizer(
        model, activation_quantizers, parameter_quantizers
    )
    estimate_ranges(data)
    model.eval()

    linear_modules = ff.mpath.search("**/[cls:torch.nn.Linear]", model)

    schema_handler = schema_handler_type()

    # WHEN exporting the module through the export_modules function with a schema handler
    export_modules(
        model,
        (data,),
        linear_modules,
        "model",
        tmp_path,
        encoding_schema_handler=schema_handler,
        onnx_export_options=ONNX_EXPORT_OPTIONS,
    )

    # THEN the stored file should be filled with relevant encodings and the handler should be cleared.
    for layer_name in ("fc1", "fc2", "fc3"):
        stored_encodings_file = tmp_path / "model" / layer_name / f"{layer_name}.encodings"

        with open(stored_encodings_file, "r") as f:
            stored_dictionary = json.load(f)

        match schema_handler:
            case LegacySchemaHandler():
                param_names = set(stored_dictionary["param_encodings"].keys())
                assert "bias" in param_names
                assert any(name in param_names for name in _WEIGHT_NAME_CANDIDATES)
                # Always-on propagation may add at least 1 activation encoding.
                assert len(stored_dictionary["activation_encodings"]) > 0
            case V1SchemaHandler():
                param_names = {enc["name"] for enc in stored_dictionary["param_encodings"]}
                assert "bias" in param_names
                assert any(name in param_names for name in _WEIGHT_NAME_CANDIDATES)
                # Always-on propagation may add at least 1 activation encoding.
                assert len(stored_dictionary["activation_encodings"]) > 0
            case V2SchemaHandler():
                # V2 stores params/activations together; ensure weight/bias are present and
                all_names = {enc["name"] for enc in stored_dictionary["encodings"]}
                assert "bias" in all_names
                assert any(name in all_names for name in _WEIGHT_NAME_CANDIDATES)
                # At least 2 because weight and bias should always be present + any activation encodings.
                assert len(stored_dictionary["encodings"]) > 2

    cleared_dictionary = schema_handler.build_encodings_dictionary()
    if not isinstance(schema_handler, V2SchemaHandler):
        assert len(cleared_dictionary["param_encodings"]) == 0
        assert len(cleared_dictionary["activation_encodings"]) == 0
    else:
        assert len(cleared_dictionary["encodings"]) == 0


@pytest.mark.parametrize(
    "schema_handler_type", [LegacySchemaHandler, V1SchemaHandler, V2SchemaHandler]
)
@pytest.mark.slow
def test_module_export_with_module_kwargs(
    model_with_kwargs: QuantizedModelFixture,
    tmp_path: pathlib.Path,
    _seed_prngs: int,
    schema_handler_type: type,
) -> None:
    # GIVEN: a simple model that accepts kwargs containing quantized tensors
    # Note, some of the custom module submodules also accept kwargs.
    model, activation_quantizers, parameter_quantizers = model_with_kwargs
    model_name = "test_module_kwargs_model"

    data = torch.randn(2, 10)
    module_kwargs = {
        "first_kwarg": torch.randn(2, 10),
        "second_kwarg": torch.randn(2, 10),
    }

    estimate_model_ranges = initialize_quantizers_to_linear_quantizer(
        model, activation_quantizers, parameter_quantizers
    )
    estimate_model_ranges(data, **module_kwargs)

    model(data, **module_kwargs)
    model.eval()

    # WHEN exporting the full model through the export_modules function with kwargs
    schema_handler = schema_handler_type()

    paths = export_modules(
        model,
        (data,),
        model,
        model_name,
        tmp_path,
        kwargs=module_kwargs,
        encoding_schema_handler=schema_handler,
        onnx_export_options=ONNX_EXPORT_OPTIONS,
    )

    full_model_path = paths[model_name]
    # THEN the module files should be present,
    # the correct number of inputs should be found (in this case 1)
    # the correct number of kwargs should be found(in this case 2)
    _check_module_files(full_model_path, model_name)
    _check_kwarg_module_inputs_have_been_stored(full_model_path, model_name, expected_num_inputs=1)
    _check_module_kwargs_handled(full_model_path, model_name, tuple(module_kwargs.keys()))

    # WHEN: exporting the linear layer
    linear_module_path = export_modules(
        model,
        (data,),
        model.get_submodule("fc1"),
        model_name,
        tmp_path,
        kwargs=module_kwargs,
        encoding_schema_handler=schema_handler,
        onnx_export_options=ONNX_EXPORT_OPTIONS,
    )

    # THEN the module files should be present,
    # the correct number of inputs should be found (in this case 1)
    # the correct number of kwargs should be found(in this case 0)
    _check_module_files(linear_module_path[model_name], model_name)
    _check_kwarg_module_inputs_have_been_stored(
        linear_module_path[model_name], model_name, expected_num_inputs=1
    )
    _check_module_kwargs_handled(
        linear_module_path[model_name], model_name, original_kwargs_names=()
    )

    custom_mul_module_path = export_modules(
        model,
        (data,),
        model.get_submodule("mul_module"),
        model_name,
        tmp_path,
        kwargs=module_kwargs,
        encoding_schema_handler=schema_handler,
        onnx_export_options=ONNX_EXPORT_OPTIONS,
    )

    # WHEN: exporting the custom mul layer
    # THEN the module files should be present,
    # the correct number of inputs should be found (in this case 1)
    # the correct number of kwargs should be found(in this case 1)
    _check_module_files(custom_mul_module_path[model_name], model_name)
    _check_kwarg_module_inputs_have_been_stored(
        custom_mul_module_path[model_name], model_name, expected_num_inputs=1
    )
    _check_module_kwargs_handled(
        custom_mul_module_path[model_name], model_name, original_kwargs_names=("other",)
    )


def _check_kwarg_module_inputs_have_been_stored(
    path: pathlib.Path, module_name: str, expected_num_inputs: int
) -> None:
    input_output_location = path / f"{module_name}_input_output.pickle"

    with open(input_output_location, "rb") as fp:
        input_output_dictionary = pickle.load(fp)

    assert len(input_output_dictionary["input"]) == expected_num_inputs

    for entry in input_output_dictionary["input"]:
        assert isinstance(entry[0], torch.Tensor)


def _check_module_kwargs_handled(
    path: pathlib.Path, module_name: str, original_kwargs_names: tuple[str, ...]
) -> None:
    """Verify module kwargs with quantized tensors are properly handled."""
    input_output_location = path / f"{module_name}_input_output.pickle"

    with open(input_output_location, "rb") as fp:
        input_output_dict = pickle.load(fp)

    # verify kwargs were captured and processed
    assert "kwargs" in input_output_dict
    kwargs = input_output_dict["kwargs"]
    assert sorted(original_kwargs_names) == sorted(kwargs)

    # check that quantized tensor kwargs were dequantized
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            assert not isinstance(value, ff.QuantizedTensor), f"kwarg {key} should be dequantized"


def _pytree_compare(original: Any, processed: Any) -> None:
    """Recursively compare two tree structures, dequantizing tensors for comparison."""
    original_values, original_spec = optree.tree_flatten(original)
    processed_values, processed_spec = optree.tree_flatten(processed)

    assert original_spec == processed_spec, "structue of original and processed must match"

    for original_value, processed_value in zip(original_values, processed_values):
        if isinstance(original_value, torch.Tensor):
            torch.testing.assert_close(original_value.dequantize(), processed_value)
        else:
            assert original_value == processed_value


def test_deep_dequantize_kwargs() -> None:
    # GIVEN a dictionary of kwargs, containing different types.
    quantized_tensors_list = [ff.random.random_quantized((5, 5)) for _ in range(5)]
    quantized_tensors_tuple = tuple([ff.random.random_quantized((5, 5)) for _ in range(5)])
    unquantized_tensors_list = [torch.randn(2, 2) for _ in range(5)]
    unquantized_tensors_tuple = tuple([torch.randn(2, 2) for _ in range(5)])

    single_quantized_tensor = ff.random.random_quantized((5, 5))
    single_unquantized_tensor = torch.randn(5, 5)

    # Additional test data for complex structures
    nested_quantized_list = [
        [ff.random.random_quantized((3, 3)), ff.random.random_quantized((2, 2))]
    ]
    mixed_nested_list = [[single_quantized_tensor, single_unquantized_tensor], [42, "string"]]
    nested_dict = {
        "inner": {"quantized": ff.random.random_quantized((4, 4)), "regular": torch.randn(3, 3)}
    }
    complex_nested_structure = {
        "tensors": [
            ff.random.random_quantized((2, 2)),
            [ff.random.random_quantized((3, 3)), single_unquantized_tensor],
        ],
        "metadata": {"count": 2, "nested_tensors": [ff.random.random_quantized((1, 1))]},
    }

    kwargs = {
        "single_quantized_tensor": single_quantized_tensor,
        "single_unquantized_tensor": single_unquantized_tensor,
        "quantized_tensors_list": quantized_tensors_list,
        "quantized_tensors_tuple": quantized_tensors_tuple,
        "unquantized_tensors_list": unquantized_tensors_list,
        "unquantized_tensors_tuple": unquantized_tensors_tuple,
        "list_int": [1, 2, 3],
        "none_val": None,
        "empty_list": list[Any](),
        "boolean": False,
        "string": "sth",
        "float": 0.5,
        "none": None,
        # More complex cases
        "nested_quantized_list": nested_quantized_list,
        "mixed_nested_list": mixed_nested_list,
        "nested_dict": nested_dict,
        "complex_nested_structure": complex_nested_structure,
    }

    to_dequantize_keys = set([
        "single_quantized_tensor",
        "quantized_tensors_list",
        "quantized_tensors_tuple",
        "nested_quantized_list",
        "mixed_nested_list",
        "nested_dict",
        "complex_nested_structure",
    ])

    # WHEN calling the `_deep_dequantize` function
    result_kwargs, result_quantizers = _deep_dequantize(kwargs)

    # THEN the dictionary keys should be the same
    assert result_kwargs.keys() == kwargs.keys()
    # THEN quantizer values should be collected only for the keys that contain quantized tensors
    for key, quant_params in result_quantizers.items():
        if key not in to_dequantize_keys:
            assert quant_params is None or not any(quant_params)

    # THEN the two dictionary should match exactly when the quantized tensors are dequantized
    for key, value in kwargs.items():
        new_value = result_kwargs[key]
        _pytree_compare(value, new_value)


def test_deep_dequantize_on_tensors() -> None:
    # GIVEN: quantized and unquantized tensors
    quantized_tensor = ff.random.random_quantized((3, 3))
    unquantized_tensor = torch.randn(2, 2)

    # WHEN calling the `_deep_dequantize`` operation.
    result_tensors, result_settings = _deep_dequantize((quantized_tensor,))

    # THEN for the quantized tensor there should be one tensor and one quantizer
    # settings in the returned variables. The tensor should NOT be a quantized tensor and
    # it should match the original tensor when that is dequantized.
    assert len(result_tensors) == len(result_settings) == 1
    assert not isinstance(result_tensors[0], ff.QuantizedTensor)
    torch.testing.assert_close(result_tensors[0], quantized_tensor.dequantize())
    assert result_settings[0] is not None

    # WHEN calling the `_deeP_dequantize` operation.
    result_tensors, result_settings = _deep_dequantize((unquantized_tensor,))

    # THEN for the quantized tensor there should be one tensor and one quantizer
    # settings in the output. The tensor should be left untouched, and the sole
    # entry in the quantizer settings should be None.
    assert len(result_tensors) == len(result_settings) == 1
    assert result_settings[0] is None
    assert isinstance(result_tensors[0], torch.Tensor)
    torch.testing.assert_close(result_tensors[0], unquantized_tensor)


def test_deep_dequantize_on_tensors_mixed_tuple() -> None:
    # GIVEN: A tuple of 5 tensors with mixed quantized and unquantized tensors
    tensor1 = ff.random.random_quantized((2, 2))
    tensor2 = torch.randn(3, 3)
    tensor3 = ff.random.random_quantized((4, 4))
    tensor4 = torch.randn(1, 5)
    tensor5 = ff.random.random_quantized((3, 2))

    input_tensors = (tensor1, tensor2, tensor3, tensor4, tensor5)
    is_input_quantized = (True, False, True, False, True)

    # WHEN calling the `_deep_dequantize` operation
    result_tensors, result_settings = _deep_dequantize(input_tensors)

    # THEN the result should have 5 tensors and 5 quantizer settings (with None for unquantized)
    assert len(result_tensors) == len(result_settings) == 5

    # THEN verify each tensor is properly processed
    for tensor, org_tensor, setting, is_quant in zip(
        result_tensors, input_tensors, result_settings, is_input_quantized
    ):
        # No quantized tensors should be present
        assert not isinstance(tensor, ff.QuantizedTensor)
        # The tensors should always much (regardless if they were quant or non-quant)
        torch.testing.assert_close(tensor, org_tensor.dequantize())
        if is_quant:
            assert setting is not None
        else:
            assert setting is None
