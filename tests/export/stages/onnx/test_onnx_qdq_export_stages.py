# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

from typing import Any

import pytest
import torch

from fastforward.exceptions import ExportError
from fastforward.export.stages.onnx.onnx_qdq_export_stages import (
    _QDQ_MIN_OPSET_VERSION,
    _check_integer_offsets,
    _resolve_qdq_lowerings,
    _with_ff_qdq_lowerings,
)


def test_with_ff_qdq_lowerings_injects_ff_lowerings_without_mutating_input() -> None:
    # GIVEN a user context for exporting
    user_table = {"sentinel_op": "sentinel_lowering"}
    user_options = {"opset_version": 21, "custom_translation_table": user_table}
    user_context = {"onnx_export_options": user_options, "model_name": "m"}

    # WHEN applying the QDQ lowerings and returning the new context
    new_context = _with_ff_qdq_lowerings(user_context)
    # THEN the new context is not the original context and the onnx epxort options do
    # not match the original (new translations have been added)
    assert new_context is not user_context
    assert new_context["onnx_export_options"] is not user_options
    assert new_context["onnx_export_options"]["custom_translation_table"] is not user_table
    # FF lowerings are present in the merged table; user entries survive.
    # The lowerings are produced by `_resolve_qdq_lowerings(opset_version)`
    # which is `lru_cache`-d, so identity comparison against a fresh resolve
    # call at the same opset is well-defined.
    expected_q, expected_dq = _resolve_qdq_lowerings(_QDQ_MIN_OPSET_VERSION)
    merged_table = new_context["onnx_export_options"]["custom_translation_table"]
    assert merged_table[torch.ops.fastforward.affine_static_quantize.default] is expected_q
    assert merged_table[torch.ops.fastforward.affine_dequantize.default] is expected_dq
    assert merged_table["sentinel_op"] == "sentinel_lowering"

    # THEN the user context remains unchanged
    assert user_context == {
        "onnx_export_options": {
            "opset_version": 21,
            "custom_translation_table": {"sentinel_op": "sentinel_lowering"},
        },
        "model_name": "m",
    }
    assert "custom_translation_table" in user_options
    assert user_table == {"sentinel_op": "sentinel_lowering"}
    assert new_context["model_name"] == "m"
    assert new_context["onnx_export_options"]["opset_version"] == 21


def test_with_ff_qdq_lowerings_preserves_user_override_for_ff_op() -> None:
    # GIVEN a user context with a custom Q lowering for the affine_static_quantize op.
    def _custom_q_lowering(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    user_context = {
        "onnx_export_options": {
            "custom_translation_table": {
                torch.ops.fastforward.affine_static_quantize.default: _custom_q_lowering,
            },
        },
    }

    # WHEN applying the QDQ lowerings.
    new_context = _with_ff_qdq_lowerings(user_context)

    # THEN the user-supplied lowering for the overridden op wins, while the FF
    # default is still applied for the op the user did not override.
    table = new_context["onnx_export_options"]["custom_translation_table"]
    assert table[torch.ops.fastforward.affine_static_quantize.default] is _custom_q_lowering
    _, expected_dq = _resolve_qdq_lowerings(_QDQ_MIN_OPSET_VERSION)
    assert table[torch.ops.fastforward.affine_dequantize.default] is expected_dq


@pytest.mark.parametrize(
    "bad_options",
    ["not-a-dict", 42, ["list", "of", "things"]],
)
def test_with_ff_qdq_lowerings_raises_on_non_dict_options(bad_options: Any) -> None:
    # GIVEN a context where onnx_export_options is not a dict.
    # WHEN/THEN applying QDQ lowerings raises a TypeError.
    with pytest.raises(TypeError, match="`onnx_export_options` must be a dictionary"):
        _with_ff_qdq_lowerings({"onnx_export_options": bad_options})


def test_with_ff_qdq_lowerings_defaults_opset_version_when_unset() -> None:
    # GIVEN a context with no opset_version set.
    # WHEN applying QDQ lowerings.
    new_context = _with_ff_qdq_lowerings({})

    # THEN opset_version defaults to the QDQ minimum.
    assert new_context["onnx_export_options"]["opset_version"] == _QDQ_MIN_OPSET_VERSION


def test_with_ff_qdq_lowerings_preserves_user_supplied_opset_at_or_above_minimum() -> None:
    # GIVEN a context with an opset_version above the minimum.
    # WHEN applying QDQ lowerings.
    new_context = _with_ff_qdq_lowerings({
        "onnx_export_options": {"opset_version": _QDQ_MIN_OPSET_VERSION + 2}
    })

    # THEN the user-supplied opset_version is preserved unchanged.
    assert new_context["onnx_export_options"]["opset_version"] == _QDQ_MIN_OPSET_VERSION + 2


@pytest.mark.parametrize("bad_opset", [_QDQ_MIN_OPSET_VERSION - 1, 18, 17, 13])
def test_with_ff_qdq_lowerings_rejects_opset_below_minimum(bad_opset: int) -> None:
    # GIVEN a context with an opset_version below the QDQ minimum.
    # WHEN/THEN applying QDQ lowerings raises an ExportError.
    with pytest.raises(ExportError, match="opset_version >= 21"):
        _with_ff_qdq_lowerings({"onnx_export_options": {"opset_version": bad_opset}})


def _module_with_quantize_op(
    offset_value: float, derive_rounded_offset: bool
) -> torch.fx.GraphModule:
    root = torch.nn.Module()
    root.register_buffer("scale", torch.tensor([0.5]))
    root.register_buffer("offset", torch.tensor([offset_value]))
    graph = torch.fx.Graph()
    input_node = graph.placeholder("x")
    scale_node = graph.get_attr("scale")
    offset_node = graph.get_attr("offset")
    if derive_rounded_offset:
        offset_node = graph.call_function(torch.ops.aten.round.default, args=(offset_node,))
    quantize_node = graph.call_function(
        torch.ops.fastforward.affine_static_quantize.default,
        args=(input_node, scale_node, (1,), 8.0, torch.int8, offset_node),
    )
    dequantize_node = graph.call_function(
        torch.ops.fastforward.affine_dequantize.default,
        args=(quantize_node, scale_node, (1,), offset_node, torch.float32),
    )
    graph.output(dequantize_node)
    return torch.fx.GraphModule(root, graph)


@pytest.mark.parametrize(
    ("offset_value", "derive_rounded_offset"),
    [(10.0, False), (10.4, True)],
    ids=["integer_offset", "rounded_offset"],
)
def test_check_integer_offsets_accepts_integer_valued_offsets(
    offset_value: float, derive_rounded_offset: bool
) -> None:
    # GIVEN a graph with Q/DQ ops whose (evaluated) offset is integer valued
    module = _module_with_quantize_op(offset_value, derive_rounded_offset)

    # WHEN/THEN checking the offsets does not raise
    _check_integer_offsets(module)


def test_check_integer_offsets_rejects_non_integer_offsets() -> None:
    # GIVEN a graph with Q/DQ ops whose offset is not integer valued
    module = _module_with_quantize_op(10.4, derive_rounded_offset=False)

    # WHEN/THEN checking the offsets raises an ExportError
    with pytest.raises(ExportError, match="integer-valued offsets"):
        _check_integer_offsets(module)


def test_check_integer_offsets_skips_offsets_that_cannot_be_evaluated() -> None:
    # GIVEN a graph where the offset is a graph input
    graph = torch.fx.Graph()
    input_node = graph.placeholder("x")
    scale_node = graph.placeholder("scale")
    offset_node = graph.placeholder("offset")
    quantize_node = graph.call_function(
        torch.ops.fastforward.affine_static_quantize.default,
        args=(input_node, scale_node, (1,), 8.0, torch.int8, offset_node),
    )
    graph.output(quantize_node)
    module = torch.fx.GraphModule(torch.nn.Module(), graph)

    # WHEN/THEN checking the offsets does not raise, as the offset has no known value
    _check_integer_offsets(module)
