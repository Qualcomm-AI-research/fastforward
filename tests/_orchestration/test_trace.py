# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

# pylint: disable=missing-function-docstring
import dataclasses
import gc
import importlib.util
import operator
import weakref

from collections.abc import Callable

import pytest
import torch
import torch.fx._pytree as fx_pytree
import torch.utils._pytree as pytree

from fastforward._orchestration.graph_module import (
    Const,
    GraphModule,
    Op,
    reduce_resolution,
)
from fastforward._orchestration.instruction_engine import InstructionEngine, Offload, runtime_device
from fastforward._orchestration.scheduler import schedule
from fastforward._orchestration.trace import (
    _MIN_TORCH_VERSION,
    _after,
    _Call,
    _CallRecorder,
    _CallSplitter,
    _is_export_guard,
    _make_dict,
    _make_list,
    _make_slice,
    _make_tuple,
    _SplitTrace,
    _strip_export_artifacts,
    trace,
)
from packaging.version import Version
from torch import fx, nn

from ._models import (
    BufferCounter,
    Calls,
    CastingBlock,
    CastingBlockStack,
    CatModel,
    CpuFirstInputFactoryModel,
    DeviceCastModel,
    DeviceDtypeCastModel,
    DeviceSpecModel,
    ExplicitDeviceModel,
    HiddenStateModel,
    IndexedLayerModel,
    InPlacePairBlock,
    InPlaceReadBetweenWrites,
    InPlaceRotary,
    IntInputRotaryModel,
    KeylessStateModel,
    KwargForward,
    MixedOps,
    ModeAndShapeBranches,
    ModuleReadsBetweenWrites,
    ModuleReadsSnapshot,
    MultiAxisIndex,
    NestedMLP,
    NestedWithTensorOps,
    NoAutocastLeaf,
    NoGradInFold,
    NoGradLeaf,
    NoTensorInputModel,
    OffloadedFactoryModel,
    PairBlock,
    PairLayerModel,
    PairOuter,
    ReadsAfterCastingCall,
    ReadsAfterInPlaceCall,
    ReadsWeightAfterCastingCall,
    RotaryScaled,
    ScaledLeaf,
    ScalesByTensorAttribute,
    ScalesChildWeightInPlace,
    SecondInputCastModel,
    SharedChild,
    SumOfCalls,
    TinyMLP,
    ToyDecoderLayer,
    ToyLlama,
    TupleOut,
    WithBuffer,
)

pytestmark = pytest.mark.skipif(
    Version(torch.__version__.split("+", 1)[0]) < _MIN_TORCH_VERSION,
    reason=f"requires PyTorch >= {_MIN_TORCH_VERSION}",
)

# Transformers and torchvision are not in the project's test deps (only docs).
skip_without_torchvision = pytest.mark.skipif(
    importlib.util.find_spec("torchvision") is None,
    reason="torchvision is not installed",
)


def _has_transformers_min_version(min_version: str) -> bool:
    if importlib.util.find_spec("transformers") is None:
        return False
    import transformers

    from packaging.version import Version

    return Version(transformers.__version__) >= Version(min_version)


skip_without_transformers = pytest.mark.skipif(
    not _has_transformers_min_version("4.51"),
    reason="transformers >= 4.51 is not installed",
)


def test_trace_tiny_mlp_returns_graph_module(tiny_mlp: TinyMLP) -> None:
    # GIVEN a tiny MLP module and an example input
    model = tiny_mlp.eval()
    x = torch.randn(2, 8)

    # WHEN the module is traced
    graph = trace(model, x)

    # THEN the returned object is a GraphModule with at least one input
    assert isinstance(graph, GraphModule)
    assert graph.input_names


def test_trace_tiny_mlp_preserves_module_nodes(tiny_mlp: TinyMLP) -> None:
    # GIVEN a tiny MLP module with three submodules (fc1, act, fc2)
    model = tiny_mlp.eval()
    x = torch.randn(2, 8)

    # WHEN the module is traced
    graph = trace(model, x)

    # THEN each submodule is represented as a torch_module node
    module_nodes = {node.name: node for node in graph._nodes.values() if node.op == Op.torch_module}
    assert "fc1" in module_nodes
    assert "act" in module_nodes
    assert "fc2" in module_nodes


def test_trace_recovers_leaf_modules_by_identity(tiny_mlp: TinyMLP) -> None:
    # GIVEN a tiny MLP with parametric and parameter-free leaf submodules
    model = tiny_mlp.eval()
    x = torch.randn(2, 8)

    # WHEN the module is traced
    graph = trace(model, x)

    # THEN each leaf submodule is the original object (not a copy), reachable both
    # via dotted-path submodule lookup and via reverse module-to-NodeRef lookup
    assert graph.get_submodule("fc1") is model.fc1
    assert graph.get_submodule("fc2") is model.fc2
    assert graph.get_submodule("act") is model.act

    # node_ref(module) is the canonical reverse lookup used by SubgraphSpec etc.
    assert graph.node_ref(model.fc1).name == "fc1"
    assert graph.node_ref(model.fc2).name == "fc2"
    assert graph.node_ref(model.act).name == "act"


def test_trace_recovers_nested_modules_by_dotted_path(nested_mlp: NestedMLP) -> None:
    # GIVEN a model with a nested submodule (block.fc1, block.fc2, ...)
    model = nested_mlp.eval()
    x = torch.randn(2, 8)

    # WHEN the module is traced
    graph = trace(model, x)

    # THEN leaf modules at any depth are recoverable via dotted lookup
    # (add_subgraph scopes the inner module names with the parent prefix)
    assert graph.get_submodule("block.fc1") is model.block.fc1
    assert graph.get_submodule("block.fc2") is model.block.fc2
    assert graph.get_submodule("block.act") is model.block.act
    assert graph.get_submodule("head") is model.head

    # And the reverse lookup (module -> NodeRef) finds nested modules too —
    # add_subgraph inlines subgraph nodes into the parent's flat _nodes dict
    assert graph.node_ref(model.block.fc1).name == "block.fc1"
    assert graph.node_ref(model.block.fc2).name == "block.fc2"
    assert graph.node_ref(model.head).name == "head"


def test_trace_recovers_module_list_children_by_numeric_dotted_path() -> None:
    # GIVEN a model with nn.ModuleList (layers.0, layers.1, ...)
    model = ToyLlama(dim=16, n_layers=2).eval()
    x = torch.randn(1, 16)

    # WHEN the module is traced
    graph = trace(model, x)
    layer0 = model.layers[0]
    layer1 = model.layers[1]
    assert isinstance(layer0, ToyDecoderLayer)
    assert isinstance(layer1, ToyDecoderLayer)

    # THEN leaf modules behind numeric indices are recoverable via dotted lookup
    assert graph.get_submodule("layers.0.self_attn.q_proj") is layer0.self_attn.q_proj
    assert graph.get_submodule("layers.1.mlp.gate_proj") is layer1.mlp.gate_proj

    # And the reverse lookup resolves numeric path segments correctly
    assert graph.node_ref(layer0.self_attn.q_proj).name == "layers.0.self_attn.q_proj"
    assert graph.node_ref(layer1.mlp.gate_proj).name == "layers.1.mlp.gate_proj"


def test_trace_nested_model_forward_matches_eager(nested_mlp: NestedMLP) -> None:
    # GIVEN a nested model with a sub-block of submodules
    model = nested_mlp.eval()
    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = model(x)

    # WHEN the nested model is traced and the graph is run
    graph = trace(model, x)
    with torch.no_grad():
        got = graph(x)

    # THEN the graph output matches the eager output (subgraph wiring is correct)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_trace_tiny_mlp_forward_matches_eager(tiny_mlp: TinyMLP) -> None:
    # GIVEN a tiny MLP module and the eager-mode forward output for an example input
    model = tiny_mlp.eval()
    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = model(x)

    # WHEN the module is traced and the resulting graph is run with the same input
    graph = trace(model, x)
    with torch.no_grad():
        got = graph(x)

    # THEN the graph's forward output matches the eager forward output element-wise
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_trace_preserves_output_structure_tuple(tuple_out: TupleOut) -> None:
    # GIVEN a module whose forward returns a 1-tuple of tensors
    model = tuple_out.eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        expected = model(x)

    # WHEN the module is traced and the graph is run
    graph = trace(model, x)
    with torch.no_grad():
        got = graph(x)

    # THEN the graph returns a tuple (not a flat tensor) with the same content
    assert type(got) is type(expected)
    assert isinstance(got, tuple)
    assert len(got) == 1
    torch.testing.assert_close(got[0], expected[0], atol=1e-5, rtol=1e-5)


def test_trace_kwarg_input_names_match_module_signature(kwarg_forward: KwargForward) -> None:
    # GIVEN a module whose forward signature includes a keyword-only argument `scale`
    model = kwarg_forward.eval()
    x = torch.randn(2, 4)
    scale = torch.randn(4)
    with torch.no_grad():
        expected = model(x, scale=scale)

    # WHEN the module is traced with the kwarg and the graph is invoked the same way
    graph = trace(model, x, scale=scale)
    with torch.no_grad():
        got = graph(x, scale=scale)

    # THEN the graph exposes the input under its original name (no l_kw_*_ leakage)
    #      and the forward output matches the eager output
    assert "scale" in graph.input_names
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "model_type", [PairLayerModel, HiddenStateModel, KeylessStateModel, IndexedLayerModel]
)
def test_reduced_graph_passes_typed_containers_through_preserved_calls(
    model_type: type[torch.nn.Module],
) -> None:
    # GIVEN a preserved `layer` with a container that argument conversion cannot rebuild
    model = model_type().eval()
    graph = trace(model, torch.randn(2, 4), torch.randn(2, 4))

    # WHEN reducing the graph to calls of the original wrappers
    reduced, _ = reduce_resolution(graph, [])

    # THEN the reduced graph calls `layer` and matches eager on new inputs
    assert any(node.target is model.layer for node in reduced._nodes.values())
    new_x, new_y = torch.randn(2, 4), torch.randn(2, 4)
    with torch.no_grad():
        expected = model(new_x, new_y)
        torch.testing.assert_close(graph(new_x, new_y), expected)
        torch.testing.assert_close(reduced(new_x, new_y), expected)


def test_trace_constant_indexing_via_unflatten_arg(multi_axis_index: MultiAxisIndex) -> None:
    # GIVEN a module that indexes into a tensor with a multi-axis None/slice key
    model = multi_axis_index.eval()
    x = torch.randn(8)
    with torch.no_grad():
        expected = model(x)

    # WHEN the module is traced (which forces _unflatten_arg to wrap the indexing tuple)
    graph = trace(model, x)
    with torch.no_grad():
        got = graph(x)

    # THEN the graph's forward output matches the eager output
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_trace_with_buffer_forward_matches_eager(with_buffer: WithBuffer) -> None:
    # GIVEN a module that reads from a registered buffer during forward
    model = with_buffer.eval()
    x = torch.randn(4)
    with torch.no_grad():
        expected = model(x)

    # WHEN the module is traced and the graph is run
    graph = trace(model, x)
    with torch.no_grad():
        got = graph(x)

    # THEN the buffer was resolved correctly and the output matches eager
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    # THEN calling .to() on the resulting graph does not raise
    moved = graph.to("cpu")
    assert isinstance(moved, GraphModule)


def test_trace_shares_weights_by_identity(tiny_mlp: TinyMLP) -> None:
    # GIVEN a tiny MLP that has been traced into a graph
    model = tiny_mlp.eval()
    x = torch.randn(2, 8)
    graph = trace(model, x)

    # WHEN a parameter on the original module is mutated in-place after tracing
    with torch.no_grad():
        model.fc1.weight.zero_()

    # THEN re-running the graph reflects the mutation (weights are shared by identity)
    with torch.no_grad():
        got = graph(x)
        expected = model(x)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_trace_backward_matches_eager(tiny_mlp: TinyMLP) -> None:
    # GIVEN a tiny MLP in train mode and the eager gradients of `loss = model(x).sum()`
    model = tiny_mlp
    x = torch.randn(2, 8)
    eager_out = model(x).sum()
    eager_grads = torch.autograd.grad(eager_out, list(model.parameters()))

    # WHEN the module is traced and the same loss is computed through the graph,
    #      gradients are collected via torch.autograd.grad (no in-place accumulation)
    graph = trace(model, x)
    graph_out = graph(x).sum()
    graph_grads = torch.autograd.grad(graph_out, list(model.parameters()))

    # THEN each parameter's gradient through the graph matches its eager gradient
    for eg, gg in zip(eager_grads, graph_grads, strict=True):
        torch.testing.assert_close(eg, gg, atol=1e-5, rtol=1e-5)


def test_trace_module_calls_emit_torch_module_op_with_module_callable(mixed_ops: MixedOps) -> None:
    # GIVEN a model mixing nn.Module calls, tensor ops, and a buffer read
    model = mixed_ops.eval()
    x = torch.randn(2, 8)

    # WHEN the model is traced
    graph = trace(model, x)
    torch_module_nodes = [n for n in graph._nodes.values() if n.op is Op.torch_module]

    # THEN every torch_module node carries an actual nn.Module instance, and the
    # set of those instances is exactly the user's leaf modules — not aten ops
    assert len(torch_module_nodes) == 2  # fc + act
    for node in torch_module_nodes:
        assert isinstance(node.target, nn.Module), (
            f"Op.torch_module node {node.name!r} has non-Module callable "
            f"{type(node.target).__name__}"
        )
    assert {id(n.target) for n in torch_module_nodes} == {id(model.fc), id(model.act)}


def test_trace_tensor_ops_emit_call_function_op_with_non_module_callable(
    mixed_ops: MixedOps,
) -> None:
    # GIVEN a traced model with torch.transpose and aten.mul calls
    model = mixed_ops.eval()
    x = torch.randn(2, 8)
    graph = trace(model, x)

    # WHEN we filter for call_function nodes
    call_function_nodes = [n for n in graph._nodes.values() if n.op is Op.call_function]

    # THEN there is at least one call_function node and none of them are nn.Modules
    assert len(call_function_nodes) >= 3  # 2x transpose + mul (transpose may decompose further)
    for node in call_function_nodes:
        assert callable(node.target), f"call_function node {node.name!r} not callable"
        assert not isinstance(node.target, nn.Module), (
            f"call_function node {node.name!r} should not wrap an nn.Module "
            f"(got {type(node.target).__name__})"
        )


def test_trace_buffer_access_emits_get_attr_op_with_closure_callable(mixed_ops: MixedOps) -> None:
    # GIVEN a traced model with a registered buffer read in forward
    model = mixed_ops.eval()
    x = torch.randn(2, 8)
    graph = trace(model, x)

    # WHEN we collect get_attr nodes
    get_attr_nodes = [n for n in graph._nodes.values() if n.op is Op.get_attr]

    # THEN there is one get_attr node for the buffer, its callable is a no-arg
    # closure, and calling it returns the original buffer tensor
    assert len(get_attr_nodes) == 1
    [node] = get_attr_nodes
    module = node.target
    assert callable(module)
    assert not isinstance(module, nn.Module)
    resolved = module()
    assert isinstance(resolved, torch.Tensor)
    assert isinstance(model.scale, torch.Tensor)
    assert resolved.data_ptr() == model.scale.data_ptr()


def test_trace_node_op_invariants_hold_for_every_node(mixed_ops: MixedOps) -> None:
    # GIVEN a traced model with a representative mix of operations
    model = mixed_ops.eval()
    x = torch.randn(2, 8)
    graph = trace(model, x)

    # WHEN we walk every node in the graph
    seen_ops: set[Op] = set()
    for node in graph._nodes.values():
        seen_ops.add(node.op)

        # THEN each node satisfies the contract for its op kind
        match node.op:
            case Op.torch_module:
                assert isinstance(node.target, nn.Module), (
                    f"{node.name!r} has Op.torch_module but module is {type(node.target).__name__}"
                )
            case Op.call_function | Op.call_method | Op.get_attr:
                assert callable(node.target), f"{node.name!r} module is not callable"
                assert not isinstance(node.target, nn.Module), (
                    f"{node.name!r} has {node.op} but module is an nn.Module "
                    f"({type(node.target).__name__}); only Op.torch_module should "
                    f"carry an nn.Module"
                )

    # THEN the tracer exercised at least these three Op kinds for this model
    assert {Op.torch_module, Op.call_function, Op.get_attr}.issubset(seen_ops)


def test_trace_node_op_invariants_hold_through_add_subgraph_inlining(
    nested_with_tensor_ops: NestedWithTensorOps,
) -> None:
    # GIVEN a NESTED model where tensor ops live inside a submodule. add_subgraph
    # used to drop the `op` field of inlined nodes — so an aten op (call_function)
    # nested inside `block` would surface in the parent graph as Op.torch_module
    # with an OpOverload as its `module`. That breaks Offload (it tries to
    # .to(device) the OpOverload) and any code that assumes torch_module nodes
    # wrap real nn.Modules. This test walks the inlined parent graph and pins
    # the op contract for every node.
    model = nested_with_tensor_ops.eval()
    x = torch.randn(2, 8)
    graph = trace(model, x)

    # WHEN we walk every node post-inlining (block.* are all in graph._nodes)
    op_kinds: set[Op] = set()
    for node in graph._nodes.values():
        op_kinds.add(node.op)
        match node.op:
            case Op.torch_module:
                assert isinstance(node.target, nn.Module), (
                    f"{node.name!r} has Op.torch_module after inlining but module "
                    f"is {type(node.target).__name__} (likely an aten op leaked from "
                    f"the subgraph; add_subgraph must preserve node.op)"
                )
            case Op.call_function | Op.call_method | Op.get_attr:
                assert not isinstance(node.target, nn.Module), (
                    f"{node.name!r} has {node.op} but module is an nn.Module "
                    f"({type(node.target).__name__})"
                )

    # THEN the inlined graph still exposes call_function nodes (e.g. transpose,
    # mul) at the parent level — they didn't get re-tagged as torch_module
    assert {Op.torch_module, Op.call_function, Op.get_attr}.issubset(op_kinds)


@pytest.mark.slow
@skip_without_torchvision
def test_trace_resnet18_forward_matches_eager() -> None:
    import torchvision  # pyrefly: ignore[missing-import]

    # GIVEN a fresh, untrained ResNet18 in eval mode and an example input
    model = torchvision.models.resnet18(weights=None).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = model(x)

    # WHEN the model is traced and the resulting graph is run with the same input
    graph = trace(model, x)
    with torch.no_grad():
        got = graph(x)

    # THEN the graph's forward output matches the eager forward output
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.slow
@skip_without_transformers
def test_trace_llama_7b_forward_matches_eager() -> None:
    from transformers import AutoConfig
    from transformers.models.llama.modeling_llama import (
        LlamaForCausalLM,
    )

    # GIVEN a config-only Llama-7B causal LM
    config = AutoConfig.from_pretrained("huggyllama/llama-7b")
    model = LlamaForCausalLM(config).eval()

    inputs = {**model.dummy_inputs, "use_cache": False}

    with torch.no_grad():
        expected = model(**inputs)

    # WHEN the full model is traced and the graph is invoked with the same inputs
    graph = trace(model, **inputs)
    with torch.no_grad():
        got = graph(**inputs)

    # THEN the graph returns the same dataclass type and logits match tightly
    assert type(got) is type(expected)
    torch.testing.assert_close(got.logits, expected.logits)


@pytest.mark.slow
@skip_without_transformers
def test_trace_qwen3_8b_forward_matches_eager() -> None:
    from transformers import AutoConfig, AutoModelForCausalLM

    # GIVEN a config-only Qwen3-8B causal LM
    config = AutoConfig.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_config(config).eval()
    inputs = {**model.dummy_inputs, "use_cache": False}
    with torch.no_grad():
        expected = model(**inputs)

    # WHEN the full model is traced and the graph is invoked with the same inputs
    graph = trace(model, **inputs)
    with torch.no_grad():
        got = graph(**inputs)

    # THEN the graph returns the same output type and its logits match
    assert type(got) is type(expected)
    torch.testing.assert_close(got.logits, expected.logits, atol=0.05, rtol=0.01)


@pytest.mark.slow
@skip_without_transformers
def test_trace_tiny_llama_forward_matches_eager() -> None:
    """The rotary embedding of HuggingFace runs without autograd and without autocast."""
    from transformers import LlamaConfig, LlamaForCausalLM

    # GIVEN a tiny random Llama causal LM, made without a download
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config).eval()
    inputs = {"input_ids": torch.randint(0, 64, (1, 8)), "use_cache": False}
    with torch.no_grad():
        expected = model(**inputs)

    # WHEN the model is traced and the graph is invoked with the same inputs
    graph = trace(model, **inputs)
    with torch.no_grad():
        got = graph(**inputs)

    # THEN the graph returns the same output type and its logits match
    assert type(got) is type(expected)
    torch.testing.assert_close(got.logits, expected.logits)


def test_trace_keeps_dtype_layout_cast_device_agnostic(device_cast_model: DeviceCastModel) -> None:
    """torch.export bakes x.device as a cpu literal; ff.trace reads the device at runtime."""
    # GIVEN a module whose forward follows x's runtime device via .float().to(x.device)
    model = device_cast_model.eval()
    example = torch.randn(1, 4)

    # WHEN torch.export captures the cast, x.device is resolved to a literal cpu kwarg
    exported = torch.export.export(model, args=(example,), strict=False)
    unflattened = torch.export.unflatten(exported)
    pre_casts = [n for n in unflattened.graph.nodes if "dtype" in n.kwargs and "device" in n.kwargs]
    assert len(pre_casts) >= 1, "torch.export should bake at least one hardcoded device kwarg"
    for node in pre_casts:
        assert node.kwargs["dtype"] is torch.float32
        assert node.kwargs["device"] == torch.device("cpu")

    # THEN ff.trace replaces the literal, so the cast takes the input's runtime device
    graph = trace(model, example)
    matches = [n for n in graph._nodes.values() if "dtype" in n.kwargs]
    assert len(matches) >= 1
    for post_cast in matches:
        assert not isinstance(post_cast.kwargs.get("device"), torch.device)

    # AND the forward pass through the GraphModule matches eager DeviceCastModel.forward()
    with torch.no_grad():
        expected = model(example)
        got = graph(example)

    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("model_type", [DeviceCastModel, DeviceDtypeCastModel])
def test_trace_casts_an_offloaded_buffer_to_the_device_of_the_input(
    model_type: type[torch.nn.Module],
) -> None:
    # GIVEN a model that casts its buffer to the device of its input, traced on CPU
    model = model_type().eval()
    x = torch.randn(2, 4)
    graph = trace(model, x)

    # WHEN we run the graph with the input on cuda and the buffer on CPU, as with offloading
    with torch.no_grad():
        got = graph(x.cuda())
        expected = model(x.cuda())

    # THEN the cast moved the buffer to the device of the input, as in eager
    torch.testing.assert_close(got, expected)


def test_trace_makes_the_tensor_of_a_factory_op_on_the_device_of_the_run() -> None:
    # GIVEN a model that makes a tensor with `torch.full` on the device of its input, traced on CPU
    model = OffloadedFactoryModel().eval()
    x, positions = torch.randn(2, 4), torch.arange(4)
    graph = trace(model, x, positions)

    # WHEN we run the graph with the model and the inputs on the meta device
    model.to("meta")
    with torch.no_grad():
        got, _ = graph(x.to("meta"), positions.to("meta"))

    # THEN the factory op made its tensor on the meta device, not on the trace device
    assert got.device == torch.device("meta")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_trace_makes_the_tensor_of_a_factory_op_on_the_device_of_the_first_input() -> None:
    # GIVEN a model that makes a tensor with `torch.full` after it reads CPU tensors, traced on CPU
    model = OffloadedFactoryModel().eval()
    x, positions = torch.randn(2, 4), torch.arange(4)
    graph = trace(model, x, positions)

    # WHEN we run the graph with `x` on cuda, and the second input and the buffer on CPU
    with torch.no_grad():
        got = graph(x.cuda(), positions)
        expected = model(x.cuda(), positions)

    # THEN the factory op made its tensor on the device of `x`, as in eager
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("trace_device", "run_device"), [("cpu", "cuda"), ("cuda", "cpu")])
def test_trace_makes_the_tensor_of_a_factory_op_on_the_device_of_the_module_without_input(
    trace_device: str, run_device: str
) -> None:
    # GIVEN a model with a fold that takes only an int and makes a tensor on its buffer device
    model = IntInputRotaryModel().eval().to(trace_device)
    x = torch.randn(3, 4, device=trace_device)
    graph = trace(model, x)

    # WHEN we run the graph and the model on another device
    model.to(run_device)
    x = x.to(run_device)
    with torch.no_grad():
        got = graph(x)
        expected = model(x)

    # THEN the factory op made its tensor on the device of the buffer, as in eager
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize(
    "model_type", [DeviceCastModel, DeviceDtypeCastModel, ExplicitDeviceModel, DeviceSpecModel]
)
def test_trace_gives_each_traced_device_by_one_run_device_node(
    model_type: type[torch.nn.Module],
) -> None:
    # GIVEN a model whose ops or child calls name a device
    model = model_type().eval()

    # WHEN we trace it
    graph = trace(model, torch.randn(2, 4))

    # THEN no node keeps a device as a constant, and one node gives the device of the run
    for node in graph._nodes.values():
        for arg in (*node.args, *node.kwargs.values()):
            assert not (isinstance(arg, Const) and isinstance(arg.value, torch.device))
    devices = [node for node in graph._nodes.values() if node.target is runtime_device]
    assert len(devices) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_trace_makes_a_tensor_with_a_named_device_on_the_device_of_the_run() -> None:
    # GIVEN a model that makes a tensor on the CPU by name, traced on CPU
    model = ExplicitDeviceModel().eval()
    graph = trace(model, torch.randn(2, 4))

    # WHEN we run the graph with the input on cuda
    with torch.no_grad():
        got = graph(torch.zeros(2, 4, device="cuda"))

    # THEN orchestration placed the tensor on the device of the run, and not on the CPU
    assert got.device.type == "cuda"
    torch.testing.assert_close(got.cpu(), torch.arange(4.0).expand(2, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_trace_runs_on_the_accelerator_after_a_cpu_first_input() -> None:
    # GIVEN a model that makes a tensor on the device of its second input, traced on CPU
    model = CpuFirstInputFactoryModel().eval()
    positions, x = torch.arange(4), torch.randn(2, 4)
    graph = trace(model, positions, x)

    # WHEN we run the graph with the first input on CPU and the second input on cuda
    with torch.no_grad():
        got, _ = graph(positions, x.cuda())
        expected, _ = model(positions, x.cuda())

    # THEN the tensor is on cuda, as in eager mode, because the accelerator wins over the CPU
    assert got.device.type == "cuda"
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_trace_casts_a_second_input_to_the_device_of_the_run() -> None:
    # GIVEN a model that casts its second input to its own device, traced on CPU
    model = SecondInputCastModel().eval()
    x, p = torch.randn(2, 4), torch.randn(3)
    graph = trace(model, x, p)

    # WHEN we run the graph with the first input on cuda and the second input on CPU
    with torch.no_grad():
        _, got = graph(x.cuda(), p)

    # THEN the cast moved the second input to the device of the run, the first input
    assert got.device.type == "cuda"
    torch.testing.assert_close(got.cpu(), p.double())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_trace_gives_the_device_of_the_run_to_a_child_call() -> None:
    # GIVEN a model that gives the device of its input, inside a tuple, to a child module
    model = DeviceSpecModel().eval()
    x = torch.randn(2, 4)
    graph = trace(model, x)

    # WHEN we run the graph with the input on cuda
    with torch.no_grad():
        got = graph(x.cuda())
        expected = model(x.cuda())

    # THEN the child made its tensor on cuda, as in eager
    torch.testing.assert_close(got, expected)


def test_trace_without_a_tensor_input_uses_the_default_device() -> None:
    # GIVEN a model that takes only an int, traced on CPU
    graph = trace(NoTensorInputModel().eval(), 3)

    # WHEN we run the graph with the meta device as the default device
    with torch.no_grad(), torch.device("meta"):
        got = graph(3)

    # THEN the factory op made its tensor on the default device
    assert got.device == torch.device("meta")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_trace_under_offloading_gives_the_compute_device_to_each_traced_device() -> None:
    # GIVEN a model that makes a tensor on the device of its input, traced on CPU
    model = OffloadedFactoryModel().eval()
    x, positions = torch.randn(2, 4), torch.arange(4)
    graph = trace(model, x, positions)
    program = schedule(graph)
    offload = Offload(compute="cuda").create_instruction_pass(graph)
    program = dataclasses.replace(program, instructions=offload(program.instructions))

    # WHEN we run the program with the model and the inputs on CPU, and compute on cuda
    with torch.no_grad():
        (outputs,) = InstructionEngine().run(program, x, positions).values()
    ((got, _),) = outputs

    # THEN the factory op made its tensor on the compute device, so the add ran there
    expected, _ = model(x, positions)
    torch.testing.assert_close(got.cpu(), expected)


def test_trace_runs_the_original_module_that_reads_an_input_for_its_dtype_only() -> None:
    # GIVEN a model with a module that reads its first input for the dtype only
    model = RotaryScaled().eval()
    x, position_ids = torch.randn(1, 3, 4), torch.arange(3)[None]

    # WHEN we trace it
    graph = trace(model, x, position_ids)

    # THEN the node runs the original module
    target = graph.node(next(ref for ref in graph.topo_order if ref.name == "rotary")).target
    assert target is model.rotary

    # AND the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x, position_ids), model(x, position_ids))


def _module_nodes(graph: GraphModule) -> dict[str, nn.Module]:
    """The module of each module node, by node name, in topological order."""
    return {
        ref.name: target
        for ref in graph.topo_order
        if isinstance(target := graph.node(ref).target, nn.Module)
    }


def _block_called_twice(block: nn.Module) -> Calls:
    """Calls `block(x, y=sin(x))` twice with different scales, so that the graphs differ."""
    return Calls(block, {"y": torch.sin, "scale": 1.0}, {"y": torch.sin, "scale": 0.5})


@pytest.mark.parametrize(
    "model",
    [Calls(nn.Linear(4, 4), {}, {}), Calls(ScaledLeaf(), {"scale": 1.0}, {"scale": 0.5})],
    ids=["same_graph", "different_graphs"],
)
def test_trace_names_each_call_of_a_leaf_and_runs_the_original(model: Calls) -> None:
    """With different graphs, the two calls of the leaf run different ops, but one module."""
    # GIVEN a model that calls one leaf twice
    model = model.eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN each call has its own node, and both nodes run the original leaf
    nodes = _module_nodes(graph)
    assert list(nodes) == ["child", "child@1"]
    assert all(module is model.child for module in nodes.values())

    # AND the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


@pytest.mark.parametrize(
    "model",
    [
        Calls(ScaledLeaf(), {"scale": 0.5}),
        Calls(ScaledLeaf(), {}, {"scale": 0.5}),
        Calls(ScaledLeaf(), {}, {"negate": True}),
    ],
    ids=["once", "twice", "flag"],
)
def test_trace_leaf_called_with_a_constant_that_is_not_its_default_matches_eager(
    model: Calls,
) -> None:
    """Export bakes the constant into the graph, so the call node does not pass it to the leaf."""
    # GIVEN a model that calls a leaf with a non-tensor argument that is not its default
    model = model.eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


@pytest.mark.parametrize("second", [1.0, 0.5], ids=["same", "different"])
def test_trace_block_called_twice_opens_each_call(second: float) -> None:
    """Each call of the block gets the subgraph of that call, also when the graphs differ."""
    # GIVEN a model that calls one block with a child and two inputs twice
    model = Calls(PairBlock(), {"y": torch.sin, "scale": 1.0}, {"y": torch.sin, "scale": second})
    model = model.eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN each call is a subgraph with its own node for the child, which is the original child
    nodes = _module_nodes(graph)
    assert nodes["child.fc"] is model.child.fc
    assert nodes["child@1.fc"] is model.child.fc

    # AND repeated forward passes match eager, so no call runs the graph of another call
    with torch.no_grad():
        expected = model(x)
        for _ in range(3):
            torch.testing.assert_close(graph(x), expected)


def test_trace_block_called_twice_has_no_pytree_glue() -> None:
    # GIVEN a model that calls one block with two inputs twice
    model = _block_called_twice(PairBlock()).eval()

    # WHEN we trace it
    graph = trace(model, torch.randn(2, 4))

    # THEN no call of the block packs or unpacks its inputs with pytree ops
    glue = (fx_pytree.tree_flatten_spec, pytree.tree_unflatten, operator.getitem)
    calls = [node for node in graph._nodes.values() if node.name.startswith(("child.", "child@1."))]
    assert {node.name.split(".")[0] for node in calls} == {"child", "child@1"}
    assert [node.name for node in calls if node.target in glue] == []


def test_trace_block_called_twice_runs_in_place_writes_before_their_reads() -> None:
    # GIVEN a model that calls a block twice, and the block writes a buffer in place
    model = _block_called_twice(InPlacePairBlock()).eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        expected = model(x)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the writes of each call are one node, so no loose in-place op is left
    assert _in_place_ops(graph) == []

    # AND the forward pass equals eager, with no uninitialised memory read
    with torch.no_grad():
        torch.testing.assert_close(graph(x), expected, atol=0, rtol=0)


def test_trace_block_called_with_different_signatures_matches_eager() -> None:
    # GIVEN a model that calls one block with two inputs, then with two inputs and a mask
    model = Calls(PairBlock(), {"y": torch.sin}, {"y": torch.cos, "mask": torch.sigmoid}).eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


@pytest.mark.parametrize("same_inputs", [True, False], ids=["same_inputs", "other_inputs"])
def test_trace_child_of_module_called_twice_runs_the_graph_of_each_call(same_inputs: bool) -> None:
    """Each call of the wrapper must open the call of its child, not the first call of it."""
    # GIVEN a model that calls a wrapper twice with different scales for its child
    model = Calls(PairOuter(1, same_inputs), {"scale": 1.0}, {"scale": 0.5}).eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN each call of the wrapper has its own call of the child, which is the original child
    nodes = _module_nodes(graph)
    assert list(nodes) == ["child.block.fc", "child@1.block.fc"]
    assert all(module is model.get_submodule("child.block.fc") for module in nodes.values())

    # AND the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def test_trace_child_called_twice_in_module_called_twice() -> None:
    # GIVEN a model that calls a wrapper twice, which calls its child twice
    model = Calls(PairOuter(2, same_inputs=False), {"scale": 1.0}, {"scale": 0.5}).eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN each of the four calls of the child has its own node, in call order
    nodes = _module_nodes(graph)
    assert list(nodes) == [
        "child.block.fc",
        "child.block@1.fc",
        "child@1.block.fc",
        "child@1.block@1.fc",
    ]
    assert all(module is model.get_submodule("child.block.fc") for module in nodes.values())

    # AND the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


@pytest.mark.parametrize(
    "model",
    [
        _block_called_twice(PairBlock()),
        Calls(PairOuter(2, same_inputs=False), {"scale": 1.0}, {"scale": 0.5}),
    ],
    ids=["block", "nested"],
)
def test_trace_state_dict_has_one_key_per_tensor_of_a_module_called_twice(model: Calls) -> None:
    # GIVEN a model that calls modules more than once
    model = model.eval()

    # WHEN we trace it
    graph = trace(model, torch.randn(2, 4))

    # THEN the graph has the keys of the model, with no alias for a later call
    assert set(graph.state_dict()) == set(model.state_dict())


def test_trace_module_called_on_inputs_of_different_shapes() -> None:
    # GIVEN a model that calls one MLP on two inputs of different shapes
    model = SumOfCalls(TinyMLP()).eval()
    a, b = torch.randn(2, 8), torch.randn(3, 5, 8)

    # WHEN we trace it
    graph = trace(model, a, b)

    # THEN each call has its own nodes, and they run the original layers
    nodes = _module_nodes(graph)
    assert set(nodes) == {
        f"{call}.{leaf}" for call in ("child", "child@1") for leaf in ("fc1", "act", "fc2")
    }
    assert all(
        module is model.child.get_submodule(name.split(".")[1]) for name, module in nodes.items()
    )

    # AND the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(a, b), model(a, b))


def test_trace_removes_export_guards_so_blocks_stay_non_leaf() -> None:
    """torch.export emits a side-effect-only guard beside each cast; ff.trace removes it."""
    # GIVEN a stack of blocks that each cast a tensor mid-forward
    model = CastingBlockStack(dim=8, n_blocks=2).eval()
    x = torch.randn(1, 8)
    temb = torch.randn(8, dtype=torch.float16)

    # WHEN torch.export captures the casts, it emits one guard next to each of them
    exported = torch.export.export(model, args=(x, temb))
    guards = [node for node in exported.graph_module.graph.nodes if _is_export_guard(node)]
    assert len(guards) == 2, "torch.export should emit one guard per cast"

    # THEN ff.trace removes the guards, so none of them reaches the graph
    graph = trace(model, x, temb)
    assert [node for node in graph._nodes.values() if "_assert" in str(node.target)] == []

    # AND each block stays a non-leaf graph module, so its children keep their own nodes
    block0, block1 = model.blocks[0], model.blocks[1]
    assert isinstance(block0, CastingBlock)
    assert isinstance(block1, CastingBlock)
    assert graph.get_submodule("blocks.0.fc1") is block0.fc1
    assert graph.get_submodule("blocks.1.fc2") is block1.fc2
    assert graph.node_ref(block0.fc1).name == "blocks.0.fc1"
    assert graph.node_ref(block1.fc2).name == "blocks.1.fc2"

    # AND the forward pass through the GraphModule matches eager CastingBlockStack.forward()
    with torch.no_grad():
        expected = model(x, temb)
        got = graph(x, temb)

    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("child", [NoGradLeaf(), NoAutocastLeaf()], ids=["no_grad", "autocast"])
def test_trace_child_that_changes_the_grad_mode_matches_eager(child: nn.Module) -> None:
    # GIVEN a model whose child runs its op without autograd or without autocast
    model = Calls(child, {}).eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the child is a node, and the forward pass matches eager
    assert _module_nodes(graph) == {"child": child}
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def test_trace_runs_the_pre_hooks_of_the_user_once() -> None:
    # GIVEN a model whose child has a forward pre-hook that doubles the input
    model = Calls(ScaledLeaf(), {}).eval()
    model.child.register_forward_pre_hook(lambda _, args: (args[0] * 2,))
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the forward pass matches eager, so the hook doubles the input once
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def test_trace_passes_a_tensor_that_the_trace_did_not_make_as_a_constant() -> None:
    # GIVEN a model that passes a tensor to its child that is not an input, parameter or buffer
    model = Calls(ScaledLeaf(), {"scale": torch.tensor(0.5)}).eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def test_trace_keeps_the_path_of_a_module_that_a_layer_calls_but_does_not_own() -> None:
    # GIVEN a model that passes one of its modules to each of its layers
    model = SharedChild().eval()
    paths = [path for path, _ in model.named_modules()]
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN each call of the module is a node in its layer, and both run the module
    nodes = _module_nodes(graph)
    assert nodes["layers.0.shared"] is nodes["layers.1.shared"] is model.shared

    # THEN the graph has the keys of the model, and the model keeps its modules
    assert list(graph.state_dict()) == list(model.state_dict())
    assert [path for path, _ in model.named_modules()] == paths

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def test_trace_reads_a_tensor_after_the_call_that_writes_it_in_place() -> None:
    # GIVEN a model that reads a tensor after its child writes the tensor in place
    model = ReadsAfterInPlaceCall().eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


@pytest.mark.filterwarnings("ignore:Node 'mul_' writes in place to a buffer")
def test_trace_calls_a_module_after_its_weight_is_written_in_place() -> None:
    # GIVEN a model that scales the weight of its child in place before it calls the child
    model = ScalesChildWeightInPlace().eval()
    x = torch.randn(2, 4)
    state = {key: value.clone() for key, value in model.state_dict().items()}

    # WHEN we trace it
    with torch.no_grad():
        graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        model.load_state_dict(state)
        actual = graph(x)
        model.load_state_dict(state)
        torch.testing.assert_close(actual, model(x))


def test_trace_reads_a_tensor_attribute_when_the_graph_runs() -> None:
    # GIVEN a traced model that reads a plain tensor attribute
    model = ScalesByTensorAttribute().eval()
    x = torch.randn(2, 4)
    graph = trace(model, x)

    # WHEN the attribute gets a new tensor after the trace
    model.scale = torch.full((4,), 2.0)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def test_trace_reads_a_tensor_after_the_call_that_casts_it_to_its_own_dtype() -> None:
    # GIVEN a model that reads a tensor after its child casts the tensor to its own dtype
    model = ReadsAfterCastingCall().eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def test_trace_reads_a_weight_after_the_call_that_casts_it_to_its_own_dtype() -> None:
    # GIVEN a model that reads a weight, also in a fold, after its child casts it to its own dtype
    model = ReadsWeightAfterCastingCall().eval()
    x = torch.randn(2, 4)

    # WHEN we trace it
    graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))


def _in_place_ops(graph: GraphModule) -> list[str]:
    """Names of the nodes that overwrite a tensor in place."""
    return [
        node.name
        for node in graph._nodes.values()
        if (schema := getattr(node.target, "_schema", None)) is not None and schema.is_mutable
    ]


def test_trace_runs_in_place_writes_before_their_reads(in_place_rotary: InPlaceRotary) -> None:
    # GIVEN a block that allocates a buffer, writes its lanes in place, and then reads it
    model = in_place_rotary.eval()
    x, cos, sin = torch.randn(2, 3, 8), torch.randn(2, 3, 4), torch.randn(2, 3, 4)
    with torch.no_grad():
        expected = model(x, cos, sin)

    # WHEN the model is traced
    graph = trace(model, x, cos, sin)

    # THEN the allocation and the writes are one node, so no loose in-place op is left
    assert _in_place_ops(graph) == []
    order = [ref.name for ref in graph.topo_order]
    assert [name for name in order if name.endswith("_writes_call_function")] == [
        "empty_like_writes_call_function"
    ]

    # THEN that node runs before the node that reads the buffer
    assert order.index("empty_like_writes_call_function") < order.index("type_as_call_function")
    assert order.index("type_as_call_function") < order.index("fc_out")

    # THEN the forward pass through the graph equals eager, with no uninitialised memory read
    with torch.no_grad():
        got = graph(x, cos, sin)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_trace_keeps_tensor_op_that_reads_between_in_place_writes(
    in_place_read_between_writes: InPlaceReadBetweenWrites,
) -> None:
    # GIVEN a block that sums a half-written buffer before it writes the other half
    model = in_place_read_between_writes.eval()
    x = torch.randn(2, 3, 8)
    with torch.no_grad():
        expected = model(x)

    # WHEN the model is traced
    graph = trace(model, x)

    # THEN the sum runs inside the fused node, so it sees the half-written buffer
    assert _in_place_ops(graph) == []
    with torch.no_grad():
        got = graph(x)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_trace_rejects_module_that_reads_between_in_place_writes(
    module_reads_between_writes: ModuleReadsBetweenWrites,
) -> None:
    # GIVEN a block that passes a half-written buffer to a child module before the last write
    model = module_reads_between_writes.eval()

    # WHEN the model is traced
    # THEN the trace fails, because a child module cannot run inside the fused node
    with pytest.raises(NotImplementedError, match="reads it between two writes"):
        trace(model, torch.randn(2, 3, 8))


def test_trace_keeps_module_that_reads_independent_snapshot(
    module_reads_snapshot: ModuleReadsSnapshot,
) -> None:
    # GIVEN a block that passes an independent clone of a buffer to a child module
    model = module_reads_snapshot.eval()
    x = torch.randn(2, 3, 8)
    with torch.no_grad():
        expected = model(x)

    # WHEN the model is traced
    graph = trace(model, x)

    # THEN the module stays outside the fused node and the result matches eager
    with torch.no_grad():
        got = graph(x)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_trace_warns_about_in_place_write_to_buffer(buffer_counter: BufferCounter) -> None:
    # GIVEN a block that updates a registered buffer in place
    model = buffer_counter.eval()

    # WHEN the model is traced
    # THEN the trace warns that it does not order the write against the reads of the buffer
    with pytest.warns(UserWarning, match=r"writes in place to a buffer \('count'\)"):
        trace(model, torch.randn(2, 8))


def test_trace_synthesizes_container_node_for_list_arg(cat_model: CatModel) -> None:
    # GIVEN a model that passes a list of tensors as an op argument
    model = cat_model.eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        expected = model(x)

    # WHEN the model is traced
    graph = trace(model, x)

    # THEN a _make_list container node is synthesized to rebuild the list argument
    make_list_nodes = [
        n for n in graph._nodes.values() if n.op == Op.call_function and n.target is _make_list
    ]
    assert len(make_list_nodes) == 1

    # THEN the forward pass through the graph still matches eager
    with torch.no_grad():
        got = graph(x)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_make_container_helpers_round_trip_values() -> None:
    # GIVEN the container constructors the tracer wires into call_function nodes
    # WHEN each is called the way the engine calls it
    # THEN it reconstructs the corresponding Python container
    assert _make_tuple(1, 2, 3) == (1, 2, 3)
    assert _make_list(1, 2, 3) == [1, 2, 3]
    assert _make_slice(1, 5, 2) == slice(1, 5, 2)
    assert _make_dict(a=1, b=2) == {"a": 1, "b": 2}


def _record(model: nn.Module, *args: torch.Tensor) -> _Call:
    with _CallRecorder(model) as recorder:
        torch.export.export(model, args, strict=False)
    assert recorder.root is not None
    return recorder.root


def test_record_gives_each_call_of_a_module_its_own_call() -> None:
    # GIVEN a model that calls its child twice
    model = Calls(ScaledLeaf(), {}, {})

    # WHEN the export of the model is recorded
    root = _record(model, torch.randn(2, 4))

    # THEN each call of the child is a call of its own, with the ops that it made
    assert [call.name for call in root.children] == ["child", "child@1"]
    assert all(call.module is model.child for call in root.children)
    assert all(any(isinstance(item, fx.Node) for item in call.body) for call in root.children)

    # THEN the recorder removes its hooks
    assert not any(module._forward_pre_hooks or module._forward_hooks for module in model.modules())


def test_record_binds_the_arguments_of_a_call_to_its_signature() -> None:
    # GIVEN a model that passes an argument of its child by keyword
    model = Calls(ScaledLeaf(), {"scale": 2.0})

    # WHEN the export of the model is recorded
    root = _record(model, torch.randn(2, 4))

    # THEN the call has the argument at its position in the signature
    (call,) = root.children
    assert call.kwargs == {}
    assert call.args[0].nodes == root.args[0].nodes
    assert call.args[1].leaves == [2.0]


def test_record_marks_the_output_of_a_call_that_makes_no_op() -> None:
    # GIVEN a model whose first child returns its input
    model = nn.Sequential(nn.Identity(), nn.Linear(4, 4))

    # WHEN the export of the model is recorded
    root = _record(model, torch.randn(2, 4))

    # THEN the first call returns an alias of its input, and the second call reads the alias
    identity, linear = root.children
    assert identity.output is not None
    (marker,) = identity.output.nodes
    assert marker.target is torch.ops.aten.alias.default
    assert identity.markers == {marker}
    assert linear.args[0].nodes == [marker]


@pytest.mark.parametrize("child", [NoGradLeaf(), NoAutocastLeaf()], ids=["no_grad", "autocast"])
def test_record_keeps_the_nodes_of_a_call_that_changes_the_grad_mode(child: nn.Module) -> None:
    # GIVEN a model whose child runs its op without autograd or without autocast
    model = Calls(child, {})

    # WHEN the export of the model is recorded
    with _CallRecorder(model) as recorder:
        exported = torch.export.export(model, (torch.randn(2, 4),), strict=False)

    # THEN the exported graph has the recorded op of the child, and no grad-mode or autocast node
    assert recorder.root is not None
    (call,) = recorder.root.children
    (op,) = call.body
    assert isinstance(op, fx.Node)
    assert op in exported.graph.nodes
    assert [node.op for node in exported.graph.nodes] == ["placeholder", "call_function", "output"]


def test_record_warns_for_a_fold_that_changes_the_grad_mode() -> None:
    # GIVEN a model that runs an op of its own forward without autograd
    model = NoGradInFold()

    # WHEN the export of the model is recorded
    # THEN the recorder warns that the call of the model loses the grad mode
    with pytest.warns(UserWarning, match="'of the model' changes the grad mode"):
        _record(model, torch.randn(2, 4))


def test_record_takes_the_arguments_of_a_call_before_the_pre_hooks_of_the_user() -> None:
    # GIVEN a model whose child has a forward pre-hook that doubles the input
    model = Calls(ScaledLeaf(), {})
    model.child.register_forward_pre_hook(lambda _, args: (args[0] * 2,))

    # WHEN the export of the model is recorded
    root = _record(model, torch.randn(2, 4))

    # THEN the call takes the input of the model, and the op of the hook is in the call
    (call,) = root.children
    assert call.args[0].nodes == root.args[0].nodes
    (hook_op, *_) = call.body
    assert isinstance(hook_op, fx.Node)
    assert hook_op.args == (root.args[0].nodes[0], 2)


def test_record_keeps_a_tensor_that_the_trace_did_not_make_as_a_constant() -> None:
    # GIVEN a model that passes a tensor to its child that is not an input, parameter or buffer
    scale = torch.tensor(0.5)
    model = Calls(ScaledLeaf(), {"scale": scale})

    # WHEN the export of the model is recorded
    root = _record(model, torch.randn(2, 4))

    # THEN the call has the tensor as a constant
    (call,) = root.children
    assert call.args[1].leaves[0] is scale
    assert call.args[1].nodes == []


def test_record_keeps_the_node_of_an_argument_that_an_op_of_the_call_returns_itself() -> None:
    # GIVEN a model whose child casts its float32 input to float32, which returns the input itself
    model = ReadsAfterCastingCall()

    # WHEN the export of the model is recorded
    root = _record(model, torch.randn(2, 4))

    # THEN the call maps the node of the cast to the node of its argument
    child = root.children[1]
    (cast, *_) = child.body
    assert child.relinked == {cast: child.args[0].nodes[0]}


def test_record_keeps_the_node_of_a_weight_that_an_op_of_the_call_returns_itself() -> None:
    # GIVEN a model whose child casts its float32 weight to float32, which returns the weight itself
    model = ReadsWeightAfterCastingCall()

    # WHEN the export of the model is recorded
    root = _record(model, torch.randn(2, 4))

    # THEN the call maps the node of the cast to the node of the weight
    lin = root.children[0]
    (cast, *_) = lin.body
    assert lin.relinked == {cast: cast.args[0]}


def _split(model: nn.Module, *args: torch.Tensor) -> tuple[_Call, _SplitTrace]:
    with _CallRecorder(model) as recorder:
        exported = torch.export.export(model, args, strict=False)
    assert recorder.root is not None
    _strip_export_artifacts(exported.graph)
    return recorder.root, _CallSplitter(exported).split(recorder.root)


def test_split_gives_each_call_of_a_leaf_one_call_module_node() -> None:
    # GIVEN a model that calls its leaf child twice
    model = Calls(ScaledLeaf(), {}, {})

    # WHEN the recorded export is split
    root, split = _split(model, torch.randn(2, 4))

    # THEN only the model has a graph, with one node per call of the child
    assert list(split.graphs) == [root]
    graph = split.graphs[root]
    call_nodes = [node for node in graph.nodes if node.op == "call_module"]
    assert [node.target for node in call_nodes] == ["child", "child@1"]
    assert [split.calls[node] for node in call_nodes] == root.children

    # THEN the graph takes the input by its name in the signature and returns the second call
    assert [node.target for node in graph.nodes if node.op == "placeholder"] == ["x"]
    assert list(graph.nodes)[-1].args[0] is call_nodes[1]


def test_split_gives_each_call_of_a_fold_its_own_graph() -> None:
    # GIVEN a model that calls a child twice, which calls a leaf
    model = Calls(Calls(ScaledLeaf(), {}), {}, {})

    # WHEN the recorded export is split
    root, split = _split(model, torch.randn(2, 4))

    # THEN each call of the child is a fold with its own graph
    assert [call.name for call in split.graphs] == ["", "child", "child@1"]
    for call in root.children:
        graph = split.graphs[call]
        assert [node.target for node in graph.nodes if node.op == "call_module"] == ["child"]


def test_split_reads_a_tensor_after_the_call_that_writes_it_in_place() -> None:
    # GIVEN a model that reads a tensor after its child writes the tensor in place
    model = ReadsAfterInPlaceCall()

    # WHEN the recorded export is split
    root, split = _split(model, torch.randn(2, 4))

    # THEN the model reads the tensor through a node that runs after the child call
    graph = split.graphs[root]
    (child,) = [node for node in graph.nodes if node.target == "child"]
    (after,) = [node for node in graph.nodes if node.target is _after]
    assert after.args[1] is child
    (add,) = after.users
    assert add.args == (child, after)


@pytest.mark.filterwarnings("ignore:Node 'mul_' writes in place to a buffer")
def test_split_calls_a_module_after_its_weight_is_written_in_place() -> None:
    # GIVEN a model that scales the weight of its child in place before it calls the child
    model = ScalesChildWeightInPlace()

    # WHEN the recorded export is split
    with torch.no_grad():
        root, split = _split(model, torch.randn(2, 4))

    # THEN the child call takes its input through a node that runs after the write
    graph = split.graphs[root]
    (write,) = [node for node in graph.nodes if node.target is torch.ops.aten.mul_.Tensor]
    (fc,) = [node for node in graph.nodes if node.target == "fc"]
    (after,) = [node for node in graph.nodes if node.target is _after]
    assert fc.args[0] is after
    assert after.args[1:] == (write,)


def test_split_flattens_an_output_without_key_paths_once() -> None:
    # GIVEN a model that reads two fields of a typed output without key paths
    model = KeylessStateModel()

    # WHEN the recorded export is split
    root, split = _split(model, torch.randn(2, 4), torch.randn(2, 4))

    # THEN the graph of the model flattens the output once, and reads each field at its index
    graph = split.graphs[root]
    (leaves,) = [node for node in graph.nodes if node.target is pytree.tree_leaves]
    indices: list[int] = []
    for user in leaves.users:
        index = user.args[1]
        assert isinstance(index, int)
        indices.append(index)
    assert sorted(indices) == [0, 1]


@pytest.mark.parametrize(
    ("make_model", "inputs"),
    [
        (TinyMLP, (torch.randn(2, 8),)),
        (lambda: CastingBlock(8), (torch.randn(2, 8), torch.randn(8))),
    ],
    ids=["modules", "parameter_read_by_the_model"],
)
def test_trace_does_not_keep_the_model_alive(
    make_model: Callable[[], nn.Module], inputs: tuple[torch.Tensor, ...]
) -> None:
    # GIVEN a traced model
    model = make_model().eval()
    trace(model, *inputs)

    # WHEN the last reference to the model is dropped
    model_ref = weakref.ref(model)
    del model
    gc.collect()

    # THEN the model is freed
    assert model_ref() is None


@pytest.mark.parametrize(
    ("train", "rows"), [(True, 2), (False, 3)], ids=["training_mode", "control_flow"]
)
def test_trace_again_follows_the_training_mode_and_the_inputs(train: bool, rows: int) -> None:
    # GIVEN a model that was traced in eval mode on two rows
    model = ModeAndShapeBranches().eval()
    trace(model, torch.randn(2, 4))

    # WHEN we trace it again in another mode or on an input that takes another branch
    model.train(train)
    x = torch.randn(rows, 4)
    graph = trace(model, x)

    # THEN the forward pass matches eager
    with torch.no_grad():
        torch.testing.assert_close(graph(x), model(x))
