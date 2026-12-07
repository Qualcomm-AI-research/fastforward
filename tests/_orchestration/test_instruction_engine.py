# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import dataclasses
import functools
import uuid

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterator

import pytest
import syrupy
import torch

from fastforward._orchestration.data_flow import FlowOp, Gradient, InputActivations, ModelOutputs
from fastforward._orchestration.graph_module import (
    Const,
    FlowOpRef,
    GraphModule,
    InputRef,
    LossGradRef,
    NamedRef,
    NodeRef,
    Op,
    _BaseRef,
)
from fastforward._orchestration.instruction_engine import (
    ActivationBundle,
    ActivationDataset,
    ActivationRegister,
    BundleSpec,
    Call,
    CallFunction,
    CallMethod,
    CallModule,
    CallVJP,
    Capture,
    DeleteRegisterEntries,
    EndOfChunk,
    InstructionEngine,
    InstructionPasses,
    InstructionProgram,
    LoadAttribute,
    MoveModule,
    Offload,
    ProgramInputs,
    ReturnOutputs,
    RunDelegate,
    StoreValue,
    _activation_offloading_pass,
    _cancel_module_round_trips,
    _weight_offloading_pass,
    assemble_grad_output,
    call_combining_flow_op,
    call_flow_op,
    lifetime_management_pass,
    loss_grad_outputs,
    runtime_device,
    sum_grad_outputs,
)
from fastforward._orchestration.location import DeviceLocation, DiskLocation, Location
from fastforward._orchestration.scheduler import ref_load_instructions, schedule
from typing_extensions import override

from ._models import Add, AddConstant, ReturnTuple


def _noop_context(_: Any) -> nullcontext[None]:
    return nullcontext()


def _noop_context_alt(_: Any) -> nullcontext[None]:
    return nullcontext()


class _RecordingLocation(Location):
    """Location that appends its name to `events` for each tensor it places, and copies it."""

    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    def receive(self, tensor: torch.Tensor) -> torch.Tensor:
        self.events.append(self.name)
        return tensor.clone()

    @override
    def holds(self, tensor: torch.Tensor) -> bool:
        return False


def test_merge_zips_datasets_together() -> None:
    """Test that merge correctly zips multiple datasets element-wise."""
    # GIVEN three datasets with identical lengths
    ds1 = ActivationDataset([1, 2, 3])
    ds2 = ActivationDataset(["a", "b", "c"])
    ds3 = ActivationDataset([10, 20, 30])

    # WHEN we merge them
    merged = ActivationDataset.merge([ds1, ds2, ds3])

    # THEN batches are zipped into tuples element-wise
    assert len(merged) == 3
    assert merged.batches == [(1, "a", 10), (2, "b", 20), (3, "c", 30)]


def test_merge_with_mismatched_lengths_raises() -> None:
    """Test that merge raises ValueError when dataset lengths don't match."""
    # GIVEN datasets with different lengths
    ds1 = ActivationDataset([1, 2])
    ds2 = ActivationDataset(["a", "b", "c"])
    ds3 = ActivationDataset([10, 20])

    # WHEN we try to merge them
    # THEN it should raise ValueError
    with pytest.raises(ValueError):
        ActivationDataset.merge([ds1, ds2, ds3])


def test_broadcast_repeats_single_batch_to_match_n_batches() -> None:
    # GIVEN a 1-batch dataset and a 3-batch dataset
    single = ActivationDataset([torch.tensor(10.0)])
    multi = ActivationDataset([torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0)])

    # WHEN broadcast aligns them
    result = ActivationDataset.broadcast([single, multi])

    # THEN the 1-batch dataset is repeated to length 3, the 3-batch is unchanged
    assert len(result[0]) == 3
    assert len(result[1]) == 3
    assert all(torch.equal(b, torch.tensor(10.0)) for b in result[0])


def test_broadcast_raises_on_incompatible_lengths() -> None:
    # GIVEN datasets with genuinely incompatible lengths (2 vs 3)
    ds_a = ActivationDataset([1, 2])
    ds_b = ActivationDataset([10, 20, 30])

    # WHEN / THEN broadcasting raises
    with pytest.raises(ValueError, match="Dataset length mismatch"):
        ActivationDataset.broadcast([ds_a, ds_b])


def test_broadcast_is_noop_when_all_lengths_match() -> None:
    # GIVEN datasets that already have the same length
    ds_a = ActivationDataset([1, 2, 3])
    ds_b = ActivationDataset([4, 5, 6])

    # WHEN broadcast is called
    result = ActivationDataset.broadcast([ds_a, ds_b])

    # THEN the original datasets are returned unchanged
    assert result[0] is ds_a
    assert result[1] is ds_b


def test_call_module_broadcasts_single_batch_to_match_n_batches() -> None:
    """Test that a 1-batch dataset is broadcast to N when paired with an N-batch dataset."""
    # GIVEN a graph with a module that takes two inputs
    graph = GraphModule()

    input1 = graph.add_input("x")
    input2 = graph.add_input("y")
    node = graph.add_node("add", Add(), [input1, input2])
    graph.add_output(node)

    # WHEN we pass a 3-batch dataset and a 1-batch dataset (batch-invariant value)
    dataset1 = [torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0)]
    dataset2 = [torch.tensor(10.0)]

    # THEN the 1-batch is broadcast to 3 and the graph runs successfully
    result = graph(dataset1, dataset2)

    # THEN there is only a single output (of length 3) in the dict
    _, (out1, out2, out3) = result.popitem()
    assert result == {}
    # THEN the outputs are exactly as expected
    assert out1.item() == 1.0 + 10.0
    assert out2.item() == 2.0 + 10.0
    assert out3.item() == 3.0 + 10.0


def test_call_module_with_no_inputs_calls_module_once() -> None:
    # GIVEN a CallModule with no positional and no keyword refs
    context = _noop_context
    target = NodeRef(id=uuid.uuid4(), name="const_producer")

    sentinel = torch.tensor([42.0])

    def produce() -> torch.Tensor:
        return sentinel

    instr = CallModule(caller=produce, args=[], kwargs={}, target=target, context=context)  # type: ignore[arg-type]
    register = ActivationRegister()

    # WHEN the instruction executes
    instr.execute(register)

    # THEN the module is called exactly once and its single output is stored
    stored = register.load(target, context)
    assert isinstance(stored, ActivationDataset)
    assert list(stored) == [sentinel]


def test_call_module_single_tensor_arg() -> None:
    """Test that CallModule correctly handles a single tensor argument without unpacking tensor elements."""
    # GIVEN a simple linear module
    module = torch.nn.Linear(5, 3)

    # GIVEN a register with a single tensor batch stored under one context
    input_ref = InputRef(uuid.uuid4(), "input")
    target_ref = NodeRef(uuid.uuid4(), "target")
    context = _noop_context
    register = ActivationRegister()
    register.store(input_ref, context, ActivationDataset([torch.randn(2, 5)]))

    # GIVEN a CallModule instruction with a single arg and one context
    instruction = CallModule(
        caller=module,
        args=[input_ref],
        kwargs={},
        target=target_ref,
        context=context,
    )

    # WHEN we execute the instruction
    instruction.execute(register)

    # THEN the output should be computed correctly
    assert target_ref in register
    output_dataset = register.load(target_ref, context)
    assert len(output_dataset) == 1
    assert output_dataset.batches[0].shape == (2, 3)


def test_call_function_enters_its_own_context_across_ambient_no_grad() -> None:
    # GIVEN every step in the chain asks for gradients to be turned on
    def enable_grad_context(_: torch.nn.Module | None) -> ContextManager[None]:
        return torch.enable_grad()

    fc1 = torch.nn.Linear(4, 4)
    fc2 = torch.nn.Linear(4, 4)
    input_ref = InputRef(uuid.uuid4(), "x")
    fc1_out = NodeRef(uuid.uuid4(), "fc1_out")
    relu_out = NodeRef(uuid.uuid4(), "relu_out")
    fc2_out = NodeRef(uuid.uuid4(), "fc2_out")

    register = ActivationRegister()
    register.store(input_ref, enable_grad_context, ActivationDataset([torch.randn(2, 4)]))

    call_fc1 = CallModule(
        caller=fc1, args=[input_ref], kwargs={}, target=fc1_out, context=enable_grad_context
    )
    call_relu = CallFunction(
        caller=torch.relu,
        args=[fc1_out],
        kwargs={},
        target=relu_out,
        context=enable_grad_context,
    )
    call_fc2 = CallModule(
        caller=fc2, args=[relu_out], kwargs={}, target=fc2_out, context=enable_grad_context
    )

    # WHEN we run the chain inside a block that turns gradients off
    with torch.no_grad():
        call_fc1.execute(register)
        call_relu.execute(register)
        call_fc2.execute(register)

    # THEN the relu step keeps its gradients, because it asked for them itself
    relu_result = register.load(relu_out, enable_grad_context).batches[0]
    assert relu_result.requires_grad
    assert relu_result.grad_fn is not None

    # AND the step after it can still trace its gradients back through relu
    fc2_result = register.load(fc2_out, enable_grad_context).batches[0]
    assert fc2_result.requires_grad
    assert fc2_result.grad_fn is not None


def test_call_method_enters_its_own_context_across_ambient_no_grad() -> None:
    # GIVEN every step in the chain asks for gradients to be turned on
    def enable_grad_context(_: torch.nn.Module | None) -> ContextManager[None]:
        return torch.enable_grad()

    fc1 = torch.nn.Linear(4, 4)
    fc2 = torch.nn.Linear(4, 4)
    input_ref = InputRef(uuid.uuid4(), "x")
    fc1_out = NodeRef(uuid.uuid4(), "fc1_out")
    relu_out = NodeRef(uuid.uuid4(), "relu_out")
    fc2_out = NodeRef(uuid.uuid4(), "fc2_out")

    register = ActivationRegister()
    register.store(input_ref, enable_grad_context, ActivationDataset([torch.randn(2, 4)]))

    call_fc1 = CallModule(
        caller=fc1, args=[input_ref], kwargs={}, target=fc1_out, context=enable_grad_context
    )
    call_relu = CallMethod(
        caller=torch.Tensor.relu,
        args=[fc1_out],
        kwargs={},
        target=relu_out,
        context=enable_grad_context,
    )
    call_fc2 = CallModule(
        caller=fc2, args=[relu_out], kwargs={}, target=fc2_out, context=enable_grad_context
    )

    # WHEN we run the chain inside a block that turns gradients off
    with torch.no_grad():
        call_fc1.execute(register)
        call_relu.execute(register)
        call_fc2.execute(register)

    # THEN the relu step keeps its gradients, because it asked for them itself
    relu_result = register.load(relu_out, enable_grad_context).batches[0]
    assert relu_result.requires_grad
    assert relu_result.grad_fn is not None

    # AND the step after it can still trace its gradients back through relu
    fc2_result = register.load(fc2_out, enable_grad_context).batches[0]
    assert fc2_result.requires_grad
    assert fc2_result.grad_fn is not None


def test_activation_register_keeps_one_entry_per_context() -> None:
    # GIVEN two producers writing the same ref under different contexts
    ref = NodeRef(id=uuid.uuid4(), name="shared")
    original = _noop_context
    quantized = _noop_context_alt
    original_data = ActivationDataset([torch.tensor([1.0])])
    quantized_data = ActivationDataset([torch.tensor([2.0])])

    register = ActivationRegister()

    # WHEN each producer stores under its own context
    register.store(ref, original, original_data)
    register.store(ref, quantized, quantized_data)

    # THEN both contexts remain readable; the second write did not overwrite
    # the first.
    assert register.load(ref, original) is original_data
    assert register.load(ref, quantized) is quantized_data


def test_activation_register_delete_drops_every_context_for_ref() -> None:
    # GIVEN a ref stored under two contexts
    ref = NodeRef(id=uuid.uuid4(), name="shared")
    original = _noop_context
    quantized = _noop_context_alt
    register = ActivationRegister()
    register.store(ref, original, ActivationDataset([torch.tensor([1.0])]))
    register.store(ref, quantized, ActivationDataset([torch.tensor([2.0])]))

    # WHEN the ref is deleted without a context (the whole-ref mode)
    register.delete(ref)

    # THEN both contexts are gone
    assert ref not in register


def test_activation_register_delete_targeted_drops_only_one_context() -> None:
    # GIVEN a ref stored under two contexts
    ref = NodeRef(id=uuid.uuid4(), name="shared")
    original = _noop_context
    quantized = _noop_context_alt
    original_data = ActivationDataset([torch.tensor([1.0])])
    quantized_data = ActivationDataset([torch.tensor([2.0])])
    register = ActivationRegister()
    register.store(ref, original, original_data)
    register.store(ref, quantized, quantized_data)

    # WHEN one context is deleted
    register.delete(ref, original)

    # THEN the other context is still readable, and the ref itself remains
    assert ref in register
    assert register.load(ref, quantized) is quantized_data

    # AND deleting the last context drops the ref entirely
    register.delete(ref, quantized)
    assert ref not in register


def test_prepare_input_register_validates_inputs() -> None:
    """Test that prepare_input_register validates args/kwargs and wraps in ActivationDatasets."""
    # GIVEN a graph with three inputs
    graph = GraphModule()
    x = graph.add_input("x")
    y = graph.add_input("y")
    z = graph.add_input("z")

    # WHEN we bind with mixed positional and keyword args
    context = _noop_context
    register = InstructionEngine.prepare_input_register(
        graph._inputs, args=(10, 20), kwargs={"z": 30}, contexts=[context]
    )

    # THEN all inputs are wrapped as ActivationDatasets with correct IDs
    assert x in register
    assert y in register
    assert z in register
    assert register.load(x, context).batches == [10]
    assert register.load(y, context).batches == [20]
    assert register.load(z, context).batches == [30]

    # AND missing inputs raise TypeError
    with pytest.raises(TypeError, match="Missing required inputs"):
        InstructionEngine.prepare_input_register(
            graph._inputs, args=(10,), kwargs={}, contexts=[context]
        )

    # AND duplicate bindings raise TypeError
    with pytest.raises(TypeError, match="Multiple values for argument"):
        InstructionEngine.prepare_input_register(
            graph._inputs, args=(10, 20), kwargs={"x": 99}, contexts=[context]
        )

    # AND unknown kwargs raise TypeError
    with pytest.raises(TypeError, match="Unexpected keyword argument"):
        InstructionEngine.prepare_input_register(
            graph._inputs, args=(10,), kwargs={"unknown": 99}, contexts=[context]
        )


def test_return_outputs_unpacking() -> None:
    """Test ReturnOutputs behavior: always returns dict[context, tuple[batches]]."""
    context = _noop_context
    ref1 = NodeRef(id=uuid.uuid4(), name="n1")
    ref2 = NodeRef(id=uuid.uuid4(), name="n2")

    # Single output, single batch -> dict with tuple containing single batch
    register = ActivationRegister()
    register.store(ref1, context, ActivationDataset([1]))
    result = ReturnOutputs([ref1]).execute(register)
    assert context in result
    assert result[context] == (1,)

    # Single output, multiple batches -> dict with tuple containing all batches
    register = ActivationRegister()
    register.store(ref1, context, ActivationDataset([1, 2]))
    result = ReturnOutputs([ref1]).execute(register)
    assert context in result
    assert result[context] == (1, 2)

    # Multiple outputs, single batch -> dict with tuple containing single zipped batch
    register = ActivationRegister()
    register.store(ref1, context, ActivationDataset([1]))
    register.store(ref2, context, ActivationDataset([2]))
    result = ReturnOutputs([ref1, ref2]).execute(register)
    assert context in result
    assert result[context] == ((1, 2),)

    # Multiple outputs, multiple batches -> dict with tuple of zipped batches
    register = ActivationRegister()
    register.store(ref1, context, ActivationDataset([1, 2]))
    register.store(ref2, context, ActivationDataset([3, 4]))
    result = ReturnOutputs([ref1, ref2]).execute(register)
    assert context in result
    assert result[context] == ((1, 3), (2, 4))


def test_instruction_generator_linear_layers(snapshot: syrupy.assertion.SnapshotAssertion) -> None:
    """Test instruction generation for simple linear chain: input -> node1 -> node2."""
    # GIVEN an execution plan with two nodes in sequence
    graph = GraphModule()
    inputs = graph.add_input("inputs")
    node_1 = graph.add_node("node_1", torch.nn.Identity(), [inputs])
    node_2 = graph.add_node("node_1", torch.nn.Identity(), [node_1])
    graph.add_output(node_2)

    # WHEN we schedule execution
    program = schedule(graph)

    # THEN the engine contains: CallModule(node1), CallModule(node2), ReturnOutputs
    assert snapshot == "\n".join(repr(instruction) for instruction in program.instructions)


def test_instruction_generator_with_attribute_ref(
    snapshot: syrupy.assertion.SnapshotAssertion,
) -> None:
    """Test instruction generation when AttributeRef is used."""
    # GIVEN a graph where a node returns a tuple and we extract an element for next node
    graph = GraphModule()

    inputs = graph.add_input("x")
    tuple_node = graph.add_node("tuple_node", ReturnTuple(), [inputs])
    identity_node = graph.add_node("identity", torch.nn.Identity(), [tuple_node[0]])
    graph.add_output(identity_node)

    # WHEN we schedule execution
    program = schedule(graph)

    # THEN the engine contains: CallModule(tuple_node), LoadAttribute(extract [0]),
    # CallModule(identity), ReturnOutputs
    assert snapshot == "\n".join(repr(instruction) for instruction in program.instructions)


def test_lifetime_management_pass(snapshot: syrupy.assertion.SnapshotAssertion) -> None:
    """Test that lifetime_management_pass inserts ClearRegister after last use."""
    # GIVEN a sequential graph x -> node_1 -> node_2 -> out
    graph = GraphModule()
    inputs = graph.add_input("x")
    node_1 = graph.add_node("node_1", torch.nn.Identity(), [inputs])
    node_2 = graph.add_node("node_2", torch.nn.Identity(), [node_1])
    graph.add_output(node_2)

    # WHEN instructions are scheduled with the lifetime_management_pass
    program = schedule(graph)
    program = InstructionPasses.apply(program, [lifetime_management_pass])
    instructions = program.instructions

    # THEN the resulting instructions should be exactly
    # CallM(node_1) -> Del(inp) -> CallM(node_2) -> Del(node_1) -> Ret(node_2)
    assert snapshot == "\n".join(repr(instruction) for instruction in instructions)


def test_instruction_passes_no_passes() -> None:
    """Test that applying no passes leaves the program's instructions unchanged."""
    # GIVEN a sequential graph x -> node_1 -> node_2 -> out
    graph = GraphModule()
    inputs = graph.add_input("x")
    node_1 = graph.add_node("node_1", torch.nn.Identity(), [inputs])
    node_2 = graph.add_node("node_2", torch.nn.Identity(), [node_1])
    graph.add_output(node_2)

    program = schedule(graph)

    # WHEN no passes are applied (passes defaulting to None)
    result = InstructionPasses.apply(program)

    # THEN the instructions are unchanged
    assert result.instructions == program.instructions


def test_graph_execution_with_const_argument() -> None:
    """Test end-to-end execution of a graph with a Const argument triggers context extraction."""
    from fastforward._orchestration.graph_module import Const

    # GIVEN a graph with a module that takes both an input and a constant
    graph = GraphModule()
    inputs = graph.add_input("x")

    const_value = Const(10)
    node = graph.add_node("add_const", AddConstant(), [inputs, const_value])
    graph.add_output(node)

    # WHEN we execute the graph (which internally calls program.streams)
    # THEN it should not raise AttributeError and should execute correctly
    result = graph(torch.tensor([1.0, 2.0, 3.0]))

    # Verify the result is correct
    expected = torch.tensor([11.0, 12.0, 13.0])
    assert torch.allclose(result, expected)


def test_move_parameters_moves_module_and_has_no_register_refs() -> None:
    # GIVEN a linear module on CPU
    module = torch.nn.Linear(5, 3)
    instruction = MoveModule(location=DeviceLocation(torch.device("cpu")), module=module)

    # WHEN we execute and inspect uses/produces
    register = ActivationRegister()
    instruction.execute(register)

    # THEN the module stays on CPU and the instruction touches no register refs
    assert module.weight.device == torch.device("cpu")
    assert module.bias.device == torch.device("cpu")
    assert list(instruction.uses()) == []
    assert list(instruction.produces()) == []


def test_move_parameters_with_dict_moves_each_parameter_to_its_device() -> None:
    # GIVEN a linear module whose weight and bias are both on CPU
    module = torch.nn.Linear(4, 2)
    assert module.weight.device == torch.device("cpu")
    assert module.bias.device == torch.device("cpu")

    # WHEN we execute MoveParameters with a per-parameter dict
    cpu = DeviceLocation(torch.device("cpu"))
    instruction = MoveModule(location={"weight": cpu, "bias": cpu}, module=module)
    register = ActivationRegister()
    instruction.execute(register)

    # THEN each parameter is on its mapped device and the register is untouched
    assert module.weight.device == torch.device("cpu")
    assert module.bias.device == torch.device("cpu")


def test_move_parameters_with_dict_ignores_unmapped_parameters() -> None:
    # GIVEN a linear module with weight and bias
    module = torch.nn.Linear(4, 2)

    # WHEN we execute MoveParameters with a dict that only maps 'weight'
    instruction = MoveModule(
        location={"weight": DeviceLocation(torch.device("cpu"))}, module=module
    )
    register = ActivationRegister()
    instruction.execute(register)

    # THEN weight is moved but bias is untouched (still on CPU in this case)
    assert module.weight.device == torch.device("cpu")
    assert module.bias.device == torch.device("cpu")


@pytest.mark.parametrize("per_tensor", [False, True])
def test_move_module_to_cpu_releases_parameter_and_buffer_files(
    tmp_path: Path, per_tensor: bool
) -> None:
    # GIVEN a module with parameters and a buffer offloaded to disk
    module = torch.nn.Linear(4, 2)
    module.register_buffer("running", torch.randn(2))
    expected = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    register = ActivationRegister()
    MoveModule(location=DiskLocation(tmp_path), module=module).execute(register)
    assert len(list(tmp_path.iterdir())) == len(expected)

    # WHEN it is loaded for computation or restored using individual locations
    cpu = DeviceLocation(torch.device("cpu"))
    location = {name: cpu for name in expected} if per_tensor else cpu
    MoveModule(location=location, module=module).execute(register)

    # THEN parameters and buffers retain their values without keeping files alive
    assert list(tmp_path.iterdir()) == []
    for name, tensor in module.state_dict().items():
        assert torch.equal(tensor, expected[name])
        assert tensor.untyped_storage().filename is None


def test_move_module_moves_the_data_and_leaves_lazy_tensors_lazy(tmp_path: Path) -> None:
    # GIVEN a module with data and with lazy tensors, as a quantizer that is not calibrated yet has
    module = torch.nn.Linear(4, 2)
    module.register_parameter("scale", torch.nn.parameter.UninitializedParameter())  # type: ignore[arg-type]
    module.register_buffer("offset", torch.nn.parameter.UninitializedBuffer())
    register = ActivationRegister()

    # WHEN it moves to disk and back to the CPU
    MoveModule(location=DiskLocation(tmp_path), module=module).execute(register)
    MoveModule(location=DeviceLocation(torch.device("cpu")), module=module).execute(register)

    # THEN the data is in memory again, and the lazy tensors are still lazy
    assert list(tmp_path.iterdir()) == []
    assert module.weight.untyped_storage().filename is None
    assert isinstance(module.scale, torch.nn.parameter.UninitializedParameter)
    assert isinstance(module.offset, torch.nn.parameter.UninitializedBuffer)


def test_move_module_with_dict_reuses_ordinary_device_storage() -> None:
    # GIVEN parameters and a buffer already in ordinary CPU memory
    module = torch.nn.Linear(4, 2)
    module.register_buffer("running", torch.randn(2))
    original = module.state_dict()
    cpu = DeviceLocation(torch.device("cpu"))

    # WHEN their original device placement is restored
    MoveModule(location={name: cpu for name in original}, module=module).execute(
        ActivationRegister()
    )

    # THEN restoration does not allocate redundant copies of parameters or buffers
    for name, tensor in module.state_dict().items():
        assert tensor.data_ptr() == original[name].data_ptr()


def test_weight_offloading_pass_post_restore_uses_per_parameter_devices() -> None:
    # GIVEN a graph with a single linear module
    module = torch.nn.Linear(4, 2)
    graph = GraphModule()
    inp = graph.add_input("x")
    graph.add_node("linear", module, [inp])

    base_instructions = schedule(graph).instructions

    cpu = DeviceLocation(torch.device("cpu"))

    # WHEN we apply the weight offloading pass
    result = _weight_offloading_pass(base_instructions, cpu, cpu, graph)

    # THEN the last instruction(s) are MoveParameters with a per-parameter map (post_restore)
    post_restore = [i for i in result if isinstance(i, MoveModule) and isinstance(i.location, dict)]
    assert len(post_restore) == 1
    assert post_restore[0].module is module
    # AND the map contains entries for both weight and bias
    location_map = post_restore[0].location
    assert isinstance(location_map, dict)
    assert "weight" in location_map
    assert "bias" in location_map


def _two_linear_graph() -> tuple[GraphModule, torch.nn.Linear, torch.nn.Linear]:
    """A `l1 -> l2` graph plus its two Linear modules, for offloading-pass tests."""
    m1 = torch.nn.Linear(4, 4)
    m2 = torch.nn.Linear(4, 4)
    graph = GraphModule()
    inp = graph.add_input("x")
    l1 = graph.add_node("l1", m1, [inp])
    l2 = graph.add_node("l2", m2, [l1])
    graph.add_output(l2)
    return graph, m1, m2


def test_weight_offloading_pass_offloads_all_and_wraps_each_call() -> None:
    # GIVEN a two-linear graph and its base instruction stream
    graph, m1, m2 = _two_linear_graph()
    base = schedule(graph).instructions
    compute = DeviceLocation(torch.device("cuda:0"))
    storage = DeviceLocation(torch.device("cpu"))

    # WHEN we apply the weight offloading pass
    result = _weight_offloading_pass(base, compute, storage, graph)

    # THEN the stream starts by offloading every module to storage
    pre_offload = result[:2]
    assert all(isinstance(i, MoveModule) and i.location == storage for i in pre_offload)
    assert {i.module for i in pre_offload} == {m1, m2}  # type: ignore[attr-defined]

    # AND every module call is wrapped: load to compute before, offload to storage after
    for idx, instruction in enumerate(result):
        if isinstance(instruction, CallModule):
            before, after = result[idx - 1], result[idx + 1]
            assert isinstance(before, MoveModule)
            assert before.location == compute and before.module is instruction.caller
            assert isinstance(after, MoveModule)
            assert after.location == storage and after.module is instruction.caller

    # AND the stream ends by restoring every module to its per-parameter devices
    post_restore = [i for i in result if isinstance(i, MoveModule) and isinstance(i.location, dict)]
    assert {i.module for i in post_restore} == {m1, m2}


def test_activation_offloading_pass_leaves_delegate_bundles_alone() -> None:
    # GIVEN a stream that optimizes a module from two cached activations
    ref_a = NodeRef(id=uuid.uuid4(), name="a")
    ref_b = NodeRef(id=uuid.uuid4(), name="b")
    base = (
        RunDelegate(
            module=torch.nn.Linear(4, 4),
            fn=lambda *_a, **_k: None,
            bundles=(BundleSpec(context=_noop_context, args=[ref_a], kwargs={"b": ref_b}),),
        ),
    )

    # WHEN we apply the activation offloading pass
    result = _activation_offloading_pass(
        base,
        DeviceLocation(torch.device("cuda:0")),
        lambda _: DeviceLocation(torch.device("cpu")),
        DeviceLocation(torch.device("cpu")),
    )

    # THEN nothing is moved, because the algorithm chooses what it loads and when
    assert result == base


def test_activation_offloading_pass_places_data_of_delegates_with_targets() -> None:
    # GIVEN a delegate that stores a result
    ref_a = NodeRef(id=uuid.uuid4(), name="a")
    ref_out = NodeRef(id=uuid.uuid4(), name="out")
    base = (
        RunDelegate(
            fn=lambda _bundle: [ActivationDataset([0])],
            bundles=(BundleSpec(context=_noop_context, args=[ref_a]),),
            targets=((ref_out, _noop_context),),
        ),
    )
    compute = DeviceLocation(torch.device("cuda:0"))
    storage = DeviceLocation(torch.device("cpu"))

    # WHEN we apply the activation offloading pass
    (result,) = _activation_offloading_pass(base, compute, lambda _: storage, storage)

    # THEN the delegate reads its batches at compute and stores its result at storage
    assert isinstance(result, RunDelegate)
    assert result.input_location == compute
    assert result.output_location == storage


def test_activation_offloading_pass_stores_flow_op_results_at_the_derived_location() -> None:
    # GIVEN the delegate of a FlowOp, which keeps its result from one chunk to the next
    ref_a = NodeRef(id=uuid.uuid4(), name="a")
    op = FlowOp(lambda x: x, x=InputActivations("original"))
    base = (
        RunDelegate(
            fn=lambda _bundle: [ActivationDataset([0])],
            bundles=(BundleSpec(context=_noop_context, args=[ref_a]),),
            targets=((FlowOpRef(op, ()), _noop_context),),
            accumulate=True,
        ),
    )
    compute = DeviceLocation(torch.device("cuda:0"))
    derived = DeviceLocation(torch.device("meta"))

    # WHEN we apply the activation offloading pass
    (result,) = _activation_offloading_pass(
        base, compute, lambda _: DeviceLocation(torch.device("cpu")), derived
    )

    # THEN the op reads its batches and its earlier result at compute, and stores its result
    # at the derived location
    assert isinstance(result, RunDelegate)
    assert result.input_location == compute
    assert result.output_location == derived


def test_activation_offloading_pass_leaves_the_objective_of_a_gradient_flow_alone() -> None:
    # GIVEN the delegate that runs the objective of a gradient flow and stores its gradients
    ref_out = NodeRef(id=uuid.uuid4(), name="out")
    gradient = Gradient(lambda logits: iter(()), logits=ModelOutputs("original"))
    base = (
        RunDelegate(
            fn=lambda _bundle: [ActivationDataset([0])],
            bundles=(BundleSpec(context=_noop_context, args=[ref_out]),),
            targets=((LossGradRef(gradient, "logits", 0), _noop_context),),
        ),
    )

    # WHEN we apply the activation offloading pass
    result = _activation_offloading_pass(
        base,
        DeviceLocation(torch.device("cuda:0")),
        lambda _: DeviceLocation(torch.device("cpu")),
        DeviceLocation(torch.device("cpu")),
    )

    # THEN nothing is moved, because the objective places its data itself
    assert result == base


def test_activation_offloading_pass_moves_inputs_to_compute_and_output_to_storage() -> None:
    # GIVEN a two-linear graph and its base instruction stream
    graph, _, _ = _two_linear_graph()
    base = schedule(graph).instructions
    compute = DeviceLocation(torch.device("cuda:0"))
    storage = DeviceLocation(torch.device("cpu"))

    # WHEN we apply the activation offloading pass
    result = _activation_offloading_pass(base, compute, lambda _: storage, storage)

    # THEN calls place batches themselves
    assert len(result) == len(base)
    for instruction in result:
        if isinstance(instruction, CallModule):
            assert instruction.input_location == compute
            assert instruction.output_location == storage


def test_activation_offloading_pass_moves_activations_for_free_functions() -> None:
    # GIVEN a graph where a free function adds a module output to an attribute read
    module = torch.nn.Linear(4, 4)
    graph = GraphModule()
    inp = graph.add_input("x")
    linear = graph.add_node("linear", module, [inp])
    attr = graph.add_node("table", lambda: torch.zeros(4), [], op=Op.get_attr)
    add = graph.add_node("add", torch.add, [attr, linear], op=Op.call_function)
    graph.add_output(add)

    base = schedule(graph).instructions
    compute = DeviceLocation(torch.device("cuda:0"))
    storage = DeviceLocation(torch.device("cpu"))

    # WHEN we apply the activation offloading pass
    result = _activation_offloading_pass(base, compute, lambda _: storage, storage)

    # THEN every call, not only every module call, has inputs on compute and output on storage
    calls = [i for i in result if isinstance(i, (CallModule, CallFunction))]
    assert len(calls) == 3

    for instruction in calls:
        assert instruction.input_location == compute
        assert instruction.output_location == storage


def test_runtime_device_gives_the_first_non_cpu_device() -> None:
    # GIVEN values with a CPU tensor before a tensor on the meta device
    values = (3, {"positions": torch.empty(0)}, torch.empty(0, device="meta"))

    # WHEN we ask for the runtime device
    device = runtime_device(*values)

    # THEN the non-CPU device wins over the CPU
    assert device == torch.device("meta")


def test_runtime_device_with_only_cpu_tensors_gives_the_cpu() -> None:
    # GIVEN values with only CPU tensors, and the meta device as the default device
    with torch.device("meta"):
        # WHEN we ask for the runtime device
        device = runtime_device(3, torch.empty(0, device="cpu"))

    # THEN it is the CPU, not the default device
    assert device == torch.device("cpu")


def test_runtime_device_without_a_tensor_gives_the_default_device() -> None:
    # GIVEN values without a tensor, and the meta device as the default device
    with torch.device("meta"):
        # WHEN we ask for the runtime device
        device = runtime_device(3, None)

    # THEN it is the default device
    assert device == torch.device("meta")


def test_offloading_gives_the_compute_device_to_a_runtime_device_call() -> None:
    # GIVEN a graph where a free function reads the runtime device of a module output
    graph = GraphModule()
    inp = graph.add_input("x")
    linear = graph.add_node("linear", torch.nn.Linear(4, 4), [inp])
    device = graph.add_node("device", runtime_device, [linear], op=Op.call_function)
    graph.add_output(device)
    base = schedule(graph).instructions

    # WHEN we apply offloading with a compute device
    result = Offload(compute="cuda:0").create_instruction_pass(graph)(base)

    # THEN the call gives the compute device and reads no input
    (call,) = [i for i in result if isinstance(i, CallFunction)]
    assert not call.args
    assert not call.kwargs
    assert call.input_location is None
    assert call.output_location is None
    assert call.caller() == torch.device("cuda:0")


def test_activation_offloading_pass_rests_each_output_where_the_rule_names() -> None:
    # GIVEN a two-linear graph and a rule that names a different place for each output
    graph, _, _ = _two_linear_graph()
    instructions = schedule(graph).instructions
    compute_location = DeviceLocation(torch.device("cuda:0"))
    first_location = DeviceLocation(torch.device("cpu"))
    second_location = DeviceLocation(torch.device("meta"))

    def activation_location(name: str) -> DeviceLocation:
        return second_location if name == "l2" else first_location

    # WHEN we apply the activation offloading pass with that rule
    result = _activation_offloading_pass(
        instructions, compute_location, activation_location, first_location
    )

    # THEN the output of each call rests where the rule named it, not in one shared place
    for instruction in result:
        if isinstance(instruction, CallModule):
            target = instruction.target.unwrap_ref()
            assert isinstance(target, NamedRef)
            expected = second_location if target.name == "l2" else first_location
            assert instruction.output_location == expected


def test_offload_rests_weights_and_activations_on_the_cpu_by_default() -> None:
    # GIVEN a two-linear graph and a strategy that only names where computation happens
    graph, _, _ = _two_linear_graph()
    base_instructions = schedule(graph).instructions
    cpu_location = DeviceLocation(torch.device("cpu"))

    # WHEN the strategy builds its pass
    result = Offload(compute="cuda:0").create_instruction_pass(graph)(base_instructions)

    # THEN idle weights and activations both wait on the CPU
    assert any(isinstance(i, MoveModule) and i.location == cpu_location for i in result)
    assert any(isinstance(i, Call) and i.output_location == cpu_location for i in result)


def test_cancel_pass_eliminates_redundant_moves_after_nn_module() -> None:
    # GIVEN an instruction stream where an nn.Module produces output on the compute location,
    # followed by a MoveModule round-trip
    compute = DeviceLocation(torch.device("cuda:0"))
    storage = DeviceLocation(torch.device("cpu"))

    linear = torch.nn.Linear(4, 4)
    linear_out = NodeRef(uuid.uuid4(), "linear_out")
    context = _noop_context
    instructions = (
        CallModule(
            caller=linear,
            args=(),
            kwargs={},
            target=linear_out,
            context=context,
        ),
        MoveModule(location=storage, module=linear),
        MoveModule(location=compute, module=linear),
    )

    # WHEN the cancellation pass runs
    result = _cancel_module_round_trips(instructions, compute, storage)

    # THEN the adjacent MoveModule round-trip is eliminated
    module_moves = [i for i in result if isinstance(i, MoveModule)]
    assert module_moves == []


def test_activation_bundle_args_only_yields_args_tuple_and_empty_kwargs() -> None:
    # GIVEN a register populated with two positional refs under one context
    context = _noop_context
    ref_a = NodeRef(id=uuid.uuid4(), name="a")
    ref_b = NodeRef(id=uuid.uuid4(), name="b")
    register = ActivationRegister()
    register.store(ref_a, context, ActivationDataset([1, 2, 3]))
    register.store(ref_b, context, ActivationDataset([10, 20, 30]))

    # WHEN we gather a bundle with two positional refs and no kwargs
    bundle = ActivationBundle.gather(register, context, args=[ref_a, ref_b], kwargs={})

    # THEN iteration yields `((args...,), {})` per batch, aligned across refs
    assert list(bundle) == [((1, 10), {}), ((2, 20), {}), ((3, 30), {})]


def test_activation_bundle_kwargs_only_yields_empty_args_and_kwargs_dict() -> None:
    # GIVEN refs populated under one context, surfaced only as kwargs on the bundle
    context = _noop_context
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    ref_y = NodeRef(id=uuid.uuid4(), name="y")
    register = ActivationRegister()
    register.store(ref_x, context, ActivationDataset(["a", "b"]))
    register.store(ref_y, context, ActivationDataset([100, 200]))

    # WHEN we gather a bundle with no positional and two named kwargs
    bundle = ActivationBundle.gather(
        register, context, args=[], kwargs={"first": ref_x, "second": ref_y}
    )

    # THEN iteration yields `((), {name: value, ...})` per batch
    assert list(bundle) == [
        ((), {"first": "a", "second": 100}),
        ((), {"first": "b", "second": 200}),
    ]


def test_activation_bundle_mixed_args_and_kwargs_align_per_batch() -> None:
    # GIVEN a register with one positional ref and one kwarg ref
    context = _noop_context
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    ref_mask = NodeRef(id=uuid.uuid4(), name="mask")
    register = ActivationRegister()
    register.store(ref_x, context, ActivationDataset([1, 2]))
    register.store(ref_mask, context, ActivationDataset([True, False]))

    # WHEN we bundle with mixed positional and keyword
    bundle = ActivationBundle.gather(register, context, args=[ref_x], kwargs={"mask": ref_mask})

    # THEN each batch packages args and kwargs as a single call snapshot
    assert list(bundle) == [((1,), {"mask": True}), ((2,), {"mask": False})]


def test_activation_bundle_const_refs_are_wrapped_inline() -> None:
    # GIVEN one register-backed positional ref alongside a Const used as kwarg
    context = _noop_context
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    register = ActivationRegister()
    register.store(ref_x, context, ActivationDataset([1, 2]))

    # WHEN we gather with a Const ref (which is not a register entry)
    bundle = ActivationBundle.gather(
        register, context, args=[ref_x], kwargs={"k": Const("constant")}
    )

    # THEN the Const is broadcast to match the positional length
    assert list(bundle) == [((1,), {"k": "constant"}), ((2,), {"k": "constant"})]


def test_activation_bundle_broadcasts_singletons_against_n_length_streams() -> None:
    # GIVEN one stream of length 1 and one of length 3 in the register
    context = _noop_context
    ref_single = NodeRef(id=uuid.uuid4(), name="single")
    ref_multi = NodeRef(id=uuid.uuid4(), name="multi")
    register = ActivationRegister()
    register.store(ref_single, context, ActivationDataset(["S"]))
    register.store(ref_multi, context, ActivationDataset([1, 2, 3]))

    # WHEN we bundle them together
    bundle = ActivationBundle.gather(register, context, args=[ref_single, ref_multi], kwargs={})

    # THEN the singleton repeats across batches
    assert list(bundle) == [(("S", 1), {}), (("S", 2), {}), (("S", 3), {})]


def test_activation_bundle_length_mismatch_raises() -> None:
    # GIVEN two refs with incompatible lengths (no singleton to broadcast)
    context = _noop_context
    ref_a = NodeRef(id=uuid.uuid4(), name="a")
    ref_b = NodeRef(id=uuid.uuid4(), name="b")
    register = ActivationRegister()
    register.store(ref_a, context, ActivationDataset([1, 2]))
    register.store(ref_b, context, ActivationDataset([10, 20, 30]))

    # WHEN/THEN gathering raises because broadcast cannot reconcile 2 != 3
    with pytest.raises(ValueError):
        ActivationBundle.gather(register, context, args=[ref_a, ref_b], kwargs={})


def test_activation_bundle_empty_inputs_has_zero_length() -> None:
    # GIVEN an empty register and no refs
    bundle = ActivationBundle.gather(ActivationRegister(), _noop_context, args=[], kwargs={})

    # THEN the bundle is empty and iterates to nothing
    assert list(bundle) == []


def test_call_delegate_passes_kwargs_to_delegate() -> None:
    # GIVEN a register holding one positional and two keyword activations under one context
    context = _noop_context
    ref_hidden = NodeRef(id=uuid.uuid4(), name="hidden")
    ref_mask = NodeRef(id=uuid.uuid4(), name="mask")
    ref_pos = NodeRef(id=uuid.uuid4(), name="pos")
    register = ActivationRegister()
    register.store(
        ref_hidden, context, ActivationDataset([torch.tensor([1.0]), torch.tensor([2.0])])
    )
    register.store(
        ref_mask, context, ActivationDataset([torch.tensor([True]), torch.tensor([False])])
    )
    register.store(ref_pos, context, ActivationDataset([torch.tensor([0.1]), torch.tensor([0.2])]))

    seen: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def delegate(bundle: ActivationBundle) -> None:
        seen.extend(list(bundle))

    kwargs = {"attention_mask": ref_mask, "position_embeddings": ref_pos}
    instr = RunDelegate(
        fn=delegate,
        bundles=(BundleSpec(context=context, args=[ref_hidden], kwargs=kwargs),),
    )

    # WHEN the instruction executes
    instr.execute(register)

    # THEN the delegate sees both args and kwargs aligned per batch
    assert len(seen) == 2
    args0, kwargs0 = seen[0]
    args1, kwargs1 = seen[1]
    assert torch.equal(args0[0], torch.tensor([1.0]))
    assert torch.equal(args1[0], torch.tensor([2.0]))
    assert set(kwargs0.keys()) == {"attention_mask", "position_embeddings"}
    assert torch.equal(kwargs0["attention_mask"], torch.tensor([True]))
    assert torch.equal(kwargs1["position_embeddings"], torch.tensor([0.2]))


def test_call_delegate_uses_yields_kwarg_refs() -> None:
    # GIVEN a CallDelegate with both positional and keyword refs
    ref_a = NodeRef(id=uuid.uuid4(), name="a")
    ref_b = NodeRef(id=uuid.uuid4(), name="b")
    ref_c = NodeRef(id=uuid.uuid4(), name="c")
    context = _noop_context
    kwargs = {"b": ref_b, "c": ref_c}
    instr = RunDelegate(
        fn=lambda *_a, **_k: None,
        bundles=(BundleSpec(context=context, args=[ref_a], kwargs=kwargs),),
    )

    # WHEN we enumerate refs `uses()` reports
    used = list(instr.uses())

    # THEN every positional and keyword ref appears (offloading depends on this)
    assert ref_a in used
    assert ref_b in used
    assert ref_c in used


def test_call_delegate_receives_one_bundle_per_context() -> None:
    # GIVEN two contexts and one ref produced under each
    context_a = _noop_context
    context_b = _noop_context_alt
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    register = ActivationRegister()
    register.store(ref_x, context_a, ActivationDataset([1, 2]))
    register.store(ref_x, context_b, ActivationDataset([10, 20]))

    received: list[ActivationBundle] = []

    def delegate(bundle_a: ActivationBundle, bundle_b: ActivationBundle) -> None:
        received.extend([bundle_a, bundle_b])

    instr = RunDelegate(
        fn=delegate,
        bundles=(
            BundleSpec(context=context_a, args=[ref_x]),
            BundleSpec(context=context_b, args=[ref_x]),
        ),
    )

    # WHEN the instruction executes
    instr.execute(register)

    # THEN the delegate receives one bundle per context, in declared order
    assert len(received) == 2
    assert list(received[0]) == [((1,), {}), ((2,), {})]
    assert list(received[1]) == [((10,), {}), ((20,), {})]


def test_call_delegate_receives_the_finalized_value_of_a_spec() -> None:
    # GIVEN a register holding one value, and a register entry with two batches
    ref_value = NodeRef(id=uuid.uuid4(), name="value")
    ref_batches = NodeRef(id=uuid.uuid4(), name="batches")
    register = ActivationRegister()
    value = torch.tensor([1.0, 2.0])
    register.store(ref_value, _noop_context, ActivationDataset([value]))
    register.store(ref_batches, _noop_context, ActivationDataset([1, 2]))

    received: list[Any] = []

    def delegate(finalized: torch.Tensor, bundle: ActivationBundle) -> None:
        received.extend([finalized, bundle])

    # WHEN we schedule the first to be unwrapped and the second one as-is
    instr = RunDelegate(
        fn=delegate,
        bundles=(
            BundleSpec(context=_noop_context, args=[ref_value], finalize=torch.neg),
            BundleSpec(context=_noop_context, args=[ref_batches]),
        ),
    )

    # WHEN the instruction executes
    instr.execute(register)

    # THEN the first spec gives the finalized value, and the other gives a bundle
    torch.testing.assert_close(received[0], torch.tensor([-1.0, -2.0]))
    assert isinstance(received[1], ActivationBundle)
    assert list(received[1]) == [((1,), {}), ((2,), {})]

    # AND the stored value is as it was, so the next reader finalizes the same state
    assert register.load(ref_value, _noop_context).batches[0] is value
    torch.testing.assert_close(value, torch.tensor([1.0, 2.0]))


def test_call_flow_op_stores_the_result_as_one_batch() -> None:
    # GIVEN a function and two inputs, given by position in the order of the names
    def total(*, a: int, b: int) -> int:
        return a - b

    # WHEN the op is called
    (dataset,) = call_flow_op(total, ("a", "b"), 5, 2)

    # THEN each input reaches the function under its name, and the result is one batch
    assert dataset.batches == [3]


def test_call_combining_flow_op_combines_the_result_with_the_previous_result() -> None:
    # GIVEN a function of two inputs, and a combine that records what it joins
    joined: list[tuple[int, int]] = []

    def difference(*, a: int, b: int) -> int:
        return a - b

    def add(previous: int, new: int) -> int:
        joined.append((previous, new))
        return previous + new

    # WHEN the op is called for a first and a next time
    (first,) = call_combining_flow_op(difference, add, ("a", "b"), None, 5, 2)
    (second,) = call_combining_flow_op(difference, add, ("a", "b"), first.batches[0], 5, 2)

    # THEN the first call stores its result, and the second joins its result to the first
    assert first.batches == [3]
    assert second.batches == [6]
    assert joined == [(3, 3)]


def test_merge_empty_sequence_raises() -> None:
    # GIVEN no datasets to merge
    # WHEN merge is called with an empty sequence
    # THEN it raises rather than returning an empty/degenerate dataset
    with pytest.raises(ValueError, match="at least one dataset"):
        ActivationDataset.merge([])


def test_prepare_input_register_too_many_positionals_raises() -> None:
    # GIVEN a graph with a single input
    graph = GraphModule()
    graph.add_input("x")

    # WHEN we bind more positional args than there are inputs
    # THEN it raises on the positional-count mismatch
    with pytest.raises(TypeError, match="Expected 1 positional"):
        InstructionEngine.prepare_input_register(
            graph._inputs, args=(10, 20), kwargs={}, contexts=[_noop_context]
        )


def test_schedule_ref_id_unknown_reference_type_raises() -> None:
    # GIVEN a _BaseRef subclass that is none of NodeRef/InputRef/Const/AttributeRef
    class _UnknownRef(_BaseRef):
        pass

    # WHEN the scheduler tries to resolve it
    # THEN the exhaustiveness guard rejects the unsupported reference type
    with pytest.raises(TypeError, match="Unsupported reference type"):
        ref_load_instructions(_UnknownRef(), _noop_context)


def test_load_attribute_extracts_dict_key_item() -> None:
    # GIVEN a register whose dataset batches are dicts (item access via [key])
    context = _noop_context
    source = NodeRef(id=uuid.uuid4(), name="source")
    target = NodeRef(id=uuid.uuid4(), name="target")
    register = ActivationRegister()
    register.store(source, context, ActivationDataset([{"logits": 1}, {"logits": 2}]))

    # WHEN we LoadAttribute a string key
    LoadAttribute(source=source, target=target, attribute="logits", context=context).execute(
        register
    )

    # THEN each batch is reduced to that key's value via item access
    assert register.load(target, context).batches == [1, 2]


def test_load_attribute_falls_back_to_getattr_for_objects() -> None:
    # GIVEN batches that are objects without __getitem__ (so batch["x"] raises TypeError)

    @dataclasses.dataclass
    class Out:
        logits: int

    context = _noop_context
    source = NodeRef(id=uuid.uuid4(), name="source")
    target = NodeRef(id=uuid.uuid4(), name="target")
    register = ActivationRegister()
    register.store(source, context, ActivationDataset([Out(1), Out(2)]))

    # WHEN we LoadAttribute a string key (item access fails, getattr fallback succeeds)
    LoadAttribute(source=source, target=target, attribute="logits", context=context).execute(
        register
    )

    # THEN the attribute is read via getattr on each batch
    assert register.load(target, context).batches == [1, 2]


def test_activation_dataset_contains_checks_membership() -> None:
    # GIVEN a dataset of batches
    dataset = ActivationDataset([1, 2, 3])

    # WHEN/THEN membership is delegated to the underlying batches
    assert 2 in dataset
    assert 99 not in dataset


def test_activation_dataset_from_value_passthrough_when_already_dataset() -> None:
    # GIVEN an existing ActivationDataset
    existing = ActivationDataset([1, 2])

    # WHEN from_value is given a value that is already a dataset
    result = ActivationDataset.from_value(existing)

    # THEN it is returned unchanged (no re-wrapping)
    assert result is existing


def test_store_value_uses_reports_its_target() -> None:
    # GIVEN a StoreValue writing under a target ref
    target = NodeRef(id=uuid.uuid4(), name="t")
    instr = StoreValue(target=target, value=123, context=_noop_context)

    # WHEN we enumerate the refs it uses
    # THEN the target is reported (offloading liveness depends on this)
    assert list(instr.uses()) == [target]


def test_load_attribute_uses_and_produces_report_source_and_target() -> None:
    # GIVEN a LoadAttribute extracting from a source into a target
    source = NodeRef(id=uuid.uuid4(), name="src")
    target = NodeRef(id=uuid.uuid4(), name="dst")
    instr = LoadAttribute(source=source, target=target, attribute=0, context=_noop_context)

    # WHEN we enumerate its register interactions
    # THEN uses() reports the source and produces() reports the target
    assert list(instr.uses()) == [source]
    assert list(instr.produces()) == [target]


def test_call_places_each_batch_before_loading_the_next() -> None:
    # GIVEN two input batches and locations that record each load and store
    events: list[str] = []

    def square(x: torch.Tensor) -> torch.Tensor:
        events.append("call")
        return x.square()

    input_ref = InputRef(uuid.uuid4(), "x")
    output_ref = NodeRef(uuid.uuid4(), "square")
    inputs = ActivationDataset([torch.tensor(1.0), torch.tensor(2.0)])
    register = ActivationRegister()
    register.store(input_ref, _noop_context, inputs)
    call = CallFunction(
        caller=square,
        args=[input_ref],
        kwargs={},
        target=output_ref,
        context=_noop_context,
    )
    instructions = _activation_offloading_pass(
        [call],
        _RecordingLocation("load", events),
        lambda _name: _RecordingLocation("store", events),
        _RecordingLocation("store", events),
    )

    # WHEN executing the call
    InstructionEngine.run_instructions(instructions, register)

    # THEN each batch is loaded, computed, and stored before the next batch is loaded
    assert events == ["load", "call", "store", "load", "call", "store"]
    outputs = register.load(output_ref, _noop_context)
    torch.testing.assert_close(outputs.batches, [torch.tensor(1.0), torch.tensor(4.0)])
    assert register.load(input_ref, _noop_context) is inputs


def test_call_delegate_stores_one_returned_dataset_per_target() -> None:
    # GIVEN a delegate that returns one dataset for each of two targets
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    ref_y = NodeRef(id=uuid.uuid4(), name="y")
    ref_z = NodeRef(id=uuid.uuid4(), name="z")
    register = ActivationRegister()
    register.store(ref_x, _noop_context, ActivationDataset([1, 2]))

    def delegate(bundle: ActivationBundle) -> list[ActivationDataset]:
        values = [args[0] for args, _ in bundle]
        return [
            ActivationDataset([v * 10 for v in values]),
            ActivationDataset([v + 1 for v in values]),
        ]

    instr = RunDelegate(
        fn=delegate,
        bundles=(BundleSpec(context=_noop_context, args=[ref_x]),),
        targets=((ref_y, _noop_context), (ref_z, _noop_context_alt)),
    )

    # WHEN the instruction executes
    instr.execute(register)

    # THEN each dataset is stored under its own ref and context
    assert register.load(ref_y, _noop_context).batches == [10, 20]
    assert register.load(ref_z, _noop_context_alt).batches == [2, 3]
    assert list(instr.produces()) == [ref_y, ref_z]


def test_call_delegate_rejects_a_wrong_number_of_datasets() -> None:
    # GIVEN a delegate that returns nothing for one declared target
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    register = ActivationRegister()
    register.store(ref_x, _noop_context, ActivationDataset([1]))
    instr = RunDelegate(
        fn=lambda _bundle: None,
        bundles=(BundleSpec(context=_noop_context, args=[ref_x]),),
        targets=((NodeRef(id=uuid.uuid4(), name="y"), _noop_context),),
    )

    # WHEN / THEN the instruction executes and rejects the result
    with pytest.raises(ValueError, match="returned 0 datasets for 1 targets"):
        instr.execute(register)


def _stored(register: ActivationRegister, batches: list[Any]) -> NodeRef:
    ref = NodeRef(id=uuid.uuid4(), name="value")
    register.store(ref, _noop_context, ActivationDataset(batches))
    return ref


def _vjp(caller: Callable[..., Any], args: list[Any], grad_output: Any, **kwargs: Any) -> Any:
    """Run one `CallVJP` on one batch and return the gradient of each argument."""
    register = ActivationRegister()
    instr = CallVJP(
        caller=caller,
        args=[_stored(register, [arg]) for arg in [*args, grad_output]],
        kwargs={key: _stored(register, [value]) for key, value in kwargs.items()},
        target=NodeRef(id=uuid.uuid4(), name="grads"),
        context=_noop_context,
    )
    instr.execute(register)
    return register.load(instr.target, _noop_context).batches[0]


def test_call_vjp_matches_autograd_for_args_and_kwargs() -> None:
    # GIVEN a node with a positional and a keyword input, where `x` has a grad_fn
    def node(x: torch.Tensor, *, scale: torch.Tensor) -> torch.Tensor:
        return (x * scale).tanh()

    leaf = torch.randn(4, requires_grad=True)
    x, scale, grad_output = 2 * leaf, torch.randn(4), torch.randn(4)

    # WHEN we run its VJP
    grads = _vjp(node, [x], grad_output, scale=scale)

    # THEN the gradients match autograd and keep the structure of the inputs
    x_ref, scale_ref = x.detach().requires_grad_(), scale.clone().requires_grad_()
    expected = torch.autograd.grad(node(x_ref, scale=scale_ref), [x_ref, scale_ref], grad_output)
    torch.testing.assert_close(grads[0], expected[0])
    torch.testing.assert_close(grads["scale"], expected[1])

    # THEN they do not follow the autograd graph that `x` already has
    assert grads[0].grad_fn is None
    assert leaf.grad is None


def test_call_vjp_gives_none_for_non_float_and_unused_inputs() -> None:
    # GIVEN a node of a float tensor, an int index, a bool mask and an unused input
    def node(x: torch.Tensor, index: torch.Tensor, mask: torch.Tensor, _: torch.Tensor) -> Any:
        return x[index] * mask

    args = [torch.randn(4), torch.tensor([0, 2]), torch.tensor([True, False]), torch.randn(2)]

    # WHEN we run its VJP
    grads = _vjp(node, args, torch.ones(2))

    # THEN only the float input that the output reads has a gradient
    torch.testing.assert_close(grads[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert grads[1] is None and grads[2] is None and grads[3] is None


def test_call_vjp_ignores_missing_grad_outputs() -> None:
    # GIVEN a node with a tuple output
    def node(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x, 3 * x

    # WHEN we run its VJP without a gradient of its output
    grads = _vjp(node, [torch.randn(3)], None)

    # THEN the input gets no gradient
    assert grads[0] is None

    # AND with a gradient for only one part of the output, only that part contributes
    grads = _vjp(node, [torch.randn(3)], (torch.ones(3), None))
    torch.testing.assert_close(grads[0], torch.ones(3))


def test_call_vjp_matches_a_mapping_gradient_by_key() -> None:
    # GIVEN a node with a mapping output, such as a Hugging Face `ModelOutput` with a loss
    def node(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"loss": x.sum(), "logits": 3 * x}

    # WHEN we run its VJP with a gradient for the logits only, without the key of the loss,
    # as a `ModelOutput` drops each field that is None
    grads = _vjp(node, [torch.randn(3)], {"logits": torch.ones(3)})

    # THEN only the logits contribute
    torch.testing.assert_close(grads[0], torch.full((3,), 3.0))


def test_call_vjp_works_across_ambient_no_grad() -> None:
    # GIVEN a node, and a caller that disabled gradients (as `layerwise_optimize` callers do)
    def node(x: torch.Tensor, *, scale: torch.Tensor) -> torch.Tensor:
        return (x * scale).tanh()

    x, scale, grad_output = torch.randn(4), torch.randn(4), torch.randn(4)

    # WHEN we run its VJP under `torch.no_grad`
    with torch.no_grad():
        grads = _vjp(node, [x], grad_output, scale=scale)

    # THEN the gradients match autograd
    x_ref, scale_ref = x.clone().requires_grad_(), scale.clone().requires_grad_()
    expected = torch.autograd.grad(node(x_ref, scale=scale_ref), [x_ref, scale_ref], grad_output)
    torch.testing.assert_close(grads[0], expected[0])
    torch.testing.assert_close(grads["scale"], expected[1])


def test_call_vjp_supports_in_place_nodes() -> None:
    # GIVEN a node that changes its input in place
    relu = torch.nn.ReLU(inplace=True)
    x = torch.tensor([-1.0, 2.0])
    stored = x.clone()

    # WHEN we run its VJP
    grads = _vjp(relu, [x], torch.ones(2))

    # THEN the gradient matches autograd
    torch.testing.assert_close(grads[0], torch.tensor([0.0, 1.0]))

    # THEN the stored input does not change
    torch.testing.assert_close(x, stored)


class _Block(torch.nn.Module):
    """A module that calls two linears, the second with a keyword argument."""

    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Linear(4, 4)
        self.second = _Scaled()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.first(x)
        output: torch.Tensor = self.second(h.tanh(), scale=2.0 * x)
        return output


class _Scaled(torch.nn.Linear):
    def __init__(self) -> None:
        super().__init__(4, 4)

    def forward(self, x: torch.Tensor, *, scale: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return super().forward(x) * scale


def _vjp_with_captures(
    caller: torch.nn.Module,
    x: torch.Tensor,
    grad_output: torch.Tensor,
    captures: dict[_BaseRef, Capture],
) -> tuple[Any, list[Any]]:
    """Run one `CallVJP` with captures on one batch, and return the gradients and the captures."""
    register = ActivationRegister()
    instr = CallVJP(
        caller=caller,
        args=[_stored(register, [x]), _stored(register, [grad_output])],
        kwargs={},
        target=NodeRef(id=uuid.uuid4(), name="grads"),
        context=_noop_context,
        captures=captures,
    )
    assert list(instr.produces()) == [instr.target, *captures]
    instr.execute(register)
    captured = [register.load(ref, _noop_context).batches[0] for ref in captures]
    return register.load(instr.target, _noop_context).batches[0], captured


def _ref(name: str) -> NodeRef:
    return NodeRef(id=uuid.uuid4(), name=name)


def test_call_vjp_captures_values_and_gradients_inside_its_call() -> None:
    # GIVEN a module that calls two linears, and captures of the values and gradients inside
    torch.manual_seed(0)
    block = _Block()
    x, grad_output = torch.randn(3, 4), torch.randn(3, 4)
    captures: dict[_BaseRef, Capture] = {
        _ref("first output"): Capture(block.first),
        _ref("first gradient"): Capture(block.first, gradient=True),
        _ref("second input"): Capture(block.second, argument=0),
        _ref("second scale"): Capture(block.second, argument="scale"),
        _ref("second gradient"): Capture(block.second, gradient=True),
    }

    # WHEN we run its VJP
    grads, captured = _vjp_with_captures(block, x, grad_output, captures)

    # THEN the gradient of the input and the captured values match autograd
    x_ref = x.clone().requires_grad_()
    h = block.first(x_ref)
    h.retain_grad()
    y = block.second(h.tanh(), scale=2.0 * x_ref)
    y.retain_grad()
    y.backward(grad_output)
    torch.testing.assert_close(grads[0], x_ref.grad)
    first, first_grad, second_input, second_scale, second_grad = captured
    torch.testing.assert_close(first, h.detach())
    torch.testing.assert_close(first_grad, h.grad)
    torch.testing.assert_close(second_input, h.tanh().detach())
    torch.testing.assert_close(second_scale, 2.0 * x)
    torch.testing.assert_close(second_grad, grad_output)

    # AND the captured values are not in an autograd graph
    assert all(not value.requires_grad for value in captured)


def test_call_vjp_rejects_a_capture_of_a_module_that_runs_twice() -> None:
    # GIVEN a caller that calls the captured module two times
    linear = torch.nn.Linear(4, 4)
    caller = torch.nn.Sequential(linear, linear)

    # WHEN we run its VJP with a capture of that module
    # THEN the value to capture is ambiguous
    with pytest.raises(RuntimeError, match="runs more than once"):
        _vjp_with_captures(caller, torch.randn(4), torch.randn(4), {_ref("out"): Capture(linear)})

    # AND both capture hooks are removed after the failure
    assert not linear._forward_pre_hooks
    assert not linear._forward_hooks


def test_call_vjp_rejects_a_capture_of_a_module_that_does_not_run() -> None:
    # GIVEN a caller that does not call the captured module
    skipped = torch.nn.Linear(4, 4)
    caller = torch.nn.Linear(4, 4)

    # WHEN we run its VJP with a capture of that module
    # THEN there is no value to capture
    with pytest.raises(RuntimeError, match="did not run in Linear"):
        _vjp_with_captures(caller, torch.randn(4), torch.randn(4), {_ref("out"): Capture(skipped)})


def test_call_vjp_captures_before_inplace_mutation() -> None:
    # GIVEN a linear output mutated by ReLU, and captures on both sides of the call
    linear = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(2))
    relu = torch.nn.ReLU(inplace=True)
    block = torch.nn.Sequential(linear, relu)
    x = torch.tensor([-2.0, 3.0])
    captures: dict[_BaseRef, Capture] = {
        _ref("linear output"): Capture(linear),
        _ref("linear gradient"): Capture(linear, gradient=True),
        _ref("relu input"): Capture(relu, argument=0),
        _ref("relu output"): Capture(relu),
        _ref("relu gradient"): Capture(relu, gradient=True),
    }

    # WHEN the fold is recomputed with captures under ambient no_grad
    with torch.no_grad():
        grads, captured = _vjp_with_captures(block, x, torch.tensor([5.0, 7.0]), captures)

    # THEN values precede mutation and gradients include the ReLU mask
    before, before_grad, relu_input, after, after_grad = captured
    torch.testing.assert_close(before, x)
    torch.testing.assert_close(relu_input, x)
    torch.testing.assert_close(after, torch.tensor([0.0, 3.0]))
    torch.testing.assert_close(before_grad, torch.tensor([0.0, 7.0]))
    torch.testing.assert_close(after_grad, torch.tensor([5.0, 7.0]))
    torch.testing.assert_close(grads[0], before_grad)
    assert all(not value.requires_grad for value in captured)


@pytest.mark.parametrize("keyword_call", [False, True])
def test_call_vjp_normalizes_captured_arguments(keyword_call: bool) -> None:
    # GIVEN a functional intermediate passed to a linear by position or keyword
    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        @override
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x.sin()
            output: torch.Tensor = self.linear(input=h) if keyword_call else self.linear(h)
            return output

    block = Block()
    x = torch.tensor([-0.5, 1.0])

    # WHEN captures address the same input by its normalized position and name
    _, captured = _vjp_with_captures(
        block,
        x,
        torch.ones_like(x),
        {
            _ref("positional"): Capture(block.linear, argument=0),
            _ref("keyword"): Capture(block.linear, argument="input"),
        },
    )

    # THEN both recover the functional intermediate regardless of invocation syntax
    for value in captured:
        torch.testing.assert_close(value, x.sin())


def test_sum_grad_outputs_adds_present_leaves() -> None:
    # GIVEN contributions with missing leaves, and one that is None as a whole
    a = (torch.tensor(1.0), None, None)
    b = None
    c = (torch.tensor(2.0), torch.tensor(5.0), None)

    # WHEN we add them
    first, second, third = sum_grad_outputs(a, b, c)

    # THEN present leaves are added
    torch.testing.assert_close(first, torch.tensor(3.0))
    torch.testing.assert_close(second, torch.tensor(5.0))

    # THEN a leaf with no contribution stays None
    assert third is None
    assert sum_grad_outputs(None, None) is None


def test_assemble_grad_output_places_part_grad_outputs_in_the_output_structure() -> None:
    # GIVEN an output with two parts, and gradients for one part, the full output and
    # nothing
    output = (torch.zeros(2), {"y": torch.zeros(3)})
    part = torch.tensor([1.0, 2.0])
    full = (torch.ones(2), {"y": torch.ones(3)})

    # WHEN we assemble them
    first, second = assemble_grad_output([(0,), (), (1, "y")], output, part, full, None)

    # THEN each leaf adds the gradients of the parts that hold it
    torch.testing.assert_close(first, torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(second["y"], torch.ones(3))


def test_assemble_grad_output_counts_a_negative_index_from_the_end() -> None:
    # GIVEN a nested output, and gradients for parts named by negative indices, with two
    # names for the last leaf
    output = (torch.zeros(2), (torch.zeros(2), torch.zeros(2)))
    first = torch.tensor([1.0, 2.0])
    last = torch.tensor([3.0, 4.0])

    # WHEN we assemble them
    head, (middle, tail) = assemble_grad_output(
        [(-2,), (-1, -1), (1, 1)], output, first, last, last
    )

    # THEN each negative index names the same part as its positive index
    torch.testing.assert_close(head, first)
    assert middle is None
    torch.testing.assert_close(tail, 2 * last)


def _loss_grads(
    objective: Callable[..., Any],
    outputs: list[Any],
    *,
    select: Callable[..., Any] | None = None,
    **values: Any,
) -> list[Any]:
    """Run `loss_grad_outputs` on one output stream and return its gradients."""
    register = ActivationRegister()
    target = NodeRef(id=uuid.uuid4(), name="grad_output")
    RunDelegate(
        fn=functools.partial(loss_grad_outputs, objective, {"logits": select}, values),
        bundles=[BundleSpec(_noop_context, [_stored(register, outputs)])],
        targets=[(target, _noop_context)],
    ).execute(register)
    return register.load(target, _noop_context).batches


@pytest.mark.parametrize("grad_mode", [torch.enable_grad, torch.no_grad], ids=["grad", "no_grad"])
def test_select_gives_the_objective_a_value_computed_from_the_outputs(
    grad_mode: Callable[[], Any],
) -> None:
    # GIVEN outputs with two float tensors, and a select that reads one of them in float64
    outputs = [{"logits": torch.randn(3), "aux": torch.randn(3)} for _ in range(2)]

    def objective(logits: ActivationBundle) -> Iterator[torch.Tensor]:
        for (batch,), _ in logits:
            assert batch.dtype == torch.float64
            yield batch.square().sum()

    # WHEN we compute the gradients, in the grad mode of the caller: an algorithm runs
    # under `no_grad`
    with grad_mode():
        grad_outputs = _loss_grads(
            objective, outputs, select=lambda output: output["logits"].double()
        )

    # THEN the objective read the selected value, and its gradient reaches the output
    for output, grad_output in zip(outputs, grad_outputs):
        torch.testing.assert_close(grad_output["logits"], 2 * output["logits"])

    # THEN the tensor that was not selected gets None
    assert all(grad_output["aux"] is None for grad_output in grad_outputs)


def test_loss_is_called_once_and_int_outputs_get_no_gradient() -> None:
    # GIVEN an objective that reads model outputs with an int leaf, and a label value
    labels: list[object] = []
    outputs = [{"logits": torch.randn(3), "ids": torch.tensor([1, 2])} for _ in range(2)]

    def objective(logits: ActivationBundle, label: object) -> Iterator[torch.Tensor]:
        labels.append(label)
        for (output,), _ in logits:
            yield output["logits"].square().sum() + output["ids"].sum()

    label = object()

    # WHEN we compute the gradients
    grad_outputs = _loss_grads(objective, outputs, label=label)

    # THEN the objective is called once with the value unchanged
    assert labels == [label]

    # THEN each batch gets the gradient of its own loss
    for output, grad_output in zip(outputs, grad_outputs):
        torch.testing.assert_close(grad_output["logits"], 2 * output["logits"])

    # THEN the int leaf gets None
    assert all(grad_output["ids"] is None for grad_output in grad_outputs)


def _cross_batch(logits: ActivationBundle) -> Iterator[torch.Tensor]:
    batches = [output for (output,), _ in logits]
    yield batches[0].sum()
    yield batches[0].sum() + batches[1].sum()


@pytest.mark.parametrize(
    ("objective", "match"),
    [
        (lambda logits: iter([torch.tensor(0.0)]), "losses"),
        (lambda logits: iter([torch.tensor(0.0)] * 3), "losses"),
        (lambda logits: (torch.ones(2) for _ in logits), "real scalar"),
        (lambda logits: (1.0 for _ in logits), "real scalar"),
        (_cross_batch, "batch 1 .* depends on batch 0"),
    ],
    ids=["too-few", "too-many", "not-scalar", "not-tensor", "cross-batch"],
)
def test_loss_grad_outputs_rejects_invalid_losses(
    objective: Callable[..., Any], match: str
) -> None:
    # GIVEN an objective that does not yield one real scalar loss per batch of its own
    # WHEN we compute the gradients of two batches
    # THEN it fails
    with pytest.raises(ValueError, match=match):
        _loss_grads(objective, [torch.randn(3) for _ in range(2)])


def test_call_delegate_without_locations_moves_nothing() -> None:
    # GIVEN a delegate with targets and no locations, as without an offloading strategy
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    ref_y = NodeRef(id=uuid.uuid4(), name="y")
    stored = ActivationDataset([torch.tensor(1.0), torch.tensor(2.0)])
    register = ActivationRegister()
    register.store(ref_x, _noop_context, stored)
    instr = RunDelegate(
        fn=lambda bundle: [ActivationDataset([args[0] for args, _ in bundle])],
        bundles=(BundleSpec(context=_noop_context, args=[ref_x]),),
        targets=((ref_y, _noop_context),),
    )

    # WHEN the instruction executes
    instr.execute(register)

    # THEN the delegate read and stored the very same batch objects
    result = register.load(ref_y, _noop_context)
    assert all(a is b for a, b in zip(result.batches, stored.batches))


def test_call_delegate_places_each_input_batch_when_the_function_reads_it() -> None:
    # GIVEN a delegate with an input location, whose function reads the bundle batch by batch
    events: list[str] = []
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    register = ActivationRegister()
    stored = ActivationDataset([torch.tensor(1.0), torch.tensor(2.0)])
    register.store(ref_x, _noop_context, stored)

    def delegate(bundle: ActivationBundle) -> None:
        for _ in bundle:
            events.append("use")

    instr = RunDelegate(
        fn=delegate,
        bundles=(BundleSpec(context=_noop_context, args=[ref_x]),),
        input_location=_RecordingLocation("load", events),
    )

    # WHEN the instruction executes
    instr.execute(register)

    # THEN a batch moves only when the function reaches it, and the register keeps its batches
    assert events == ["load", "use", "load", "use"]
    assert register.load(ref_x, _noop_context) is stored


def test_call_delegate_places_each_returned_batch_at_the_output_location() -> None:
    # GIVEN a delegate that returns its input batches and has an output location
    events: list[str] = []
    ref_x = NodeRef(id=uuid.uuid4(), name="x")
    ref_y = NodeRef(id=uuid.uuid4(), name="y")
    stored = ActivationDataset([torch.tensor(1.0), torch.tensor(2.0)])
    register = ActivationRegister()
    register.store(ref_x, _noop_context, stored)
    instr = RunDelegate(
        fn=lambda bundle: [ActivationDataset([args[0] for args, _ in bundle])],
        bundles=(BundleSpec(context=_noop_context, args=[ref_x]),),
        targets=((ref_y, _noop_context),),
        output_location=_RecordingLocation("store", events),
    )

    # WHEN the instruction executes
    instr.execute(register)

    # THEN every returned batch is placed, and the register holds the placed copies
    assert events == ["store", "store"]
    result = register.load(ref_y, _noop_context)
    torch.testing.assert_close(result.batches, stored.batches)
    assert all(a is not b for a, b in zip(result.batches, stored.batches))


def _accumulating_sum(ref_x: InputRef, ref_total: NodeRef) -> RunDelegate:
    """A delegate that adds the batches of `ref_x` to the total of the earlier runs."""

    def add(accumulated: Any, x: ActivationBundle) -> list[ActivationDataset]:
        total = sum(args[0] for args, _ in x)
        return [ActivationDataset([total if accumulated is None else accumulated + total])]

    return RunDelegate(
        fn=add,
        bundles=(BundleSpec(context=_noop_context, args=[ref_x]),),
        targets=((ref_total, _noop_context),),
        accumulate=True,
    )


def test_run_incrementally_repeats_what_precedes_the_marker_and_runs_the_rest_once() -> None:
    # GIVEN a program that adds each chunk to a total, marks the end of the chunk, and then
    # hands the total to an algorithm
    ref_x = InputRef(uuid.uuid4(), "x")
    ref_total = NodeRef(uuid.uuid4(), "total")
    algorithm_reads: list[list[int]] = []

    def algorithm(bundle: ActivationBundle) -> None:
        algorithm_reads.append([args[0] for args, _ in bundle])

    program = InstructionProgram(
        instructions=(
            _accumulating_sum(ref_x, ref_total),
            DeleteRegisterEntries(targets=[(ref_x, _noop_context)]),
            EndOfChunk(),
            RunDelegate(
                fn=algorithm, bundles=(BundleSpec(context=_noop_context, args=[ref_total]),)
            ),
        ),
        input_refs={"x": ref_x},
    )

    # WHEN it runs on three chunks
    chunks = [[1, 2], [3], [4, 5, 6]]
    InstructionEngine().run_incrementally(
        program, [ProgramInputs(args=(chunk,)) for chunk in chunks]
    )

    # THEN the algorithm ran once, on the total of all the chunks
    assert algorithm_reads == [[21]]


@dataclasses.dataclass(frozen=True)
class _CopyingLocation(Location):
    """A location that copies each tensor it receives, as a move to another device does."""

    received: list[torch.Tensor] = dataclasses.field(default_factory=list)
    holding: bool = True

    @override
    def receive(self, tensor: torch.Tensor) -> torch.Tensor:
        self.received.append(tensor)
        return tensor.clone()

    @override
    def holds(self, tensor: torch.Tensor) -> bool:
        return self.holding


@pytest.mark.parametrize(
    ("caller", "kept"),
    [
        (lambda x: x, True),
        (lambda x: x[1:], False),
        (lambda x: x + 1.0, False),
        (lambda x: x.add_(1.0), False),
    ],
    ids=["identity", "view", "new", "in-place"],
)
@pytest.mark.parametrize("grad_enabled", [True, False], ids=["grad", "no_grad"])
def test_call_keeps_the_stored_input_only_for_an_unchanged_output_that_is_the_input(
    caller: Callable[[torch.Tensor], torch.Tensor], kept: bool, grad_enabled: bool
) -> None:
    # GIVEN a stored input, and a call that runs on a copy of it
    input_ref, target = InputRef(uuid.uuid4(), "x"), NodeRef(uuid.uuid4(), "y")
    stored = torch.arange(12.0).reshape(3, 4)
    expected = caller(stored.clone())
    register = ActivationRegister()
    register.store(input_ref, _noop_context, ActivationDataset([stored]))
    output_location = _CopyingLocation()
    instruction = CallFunction(
        caller=caller,
        args=[input_ref],
        kwargs={},
        target=target,
        context=_noop_context,
        input_location=_CopyingLocation(),
        output_location=output_location,
    )

    # WHEN the call runs
    with torch.set_grad_enabled(grad_enabled):
        instruction.execute(register)

    # THEN only an unchanged output that is the input keeps the stored input, and is not stored again
    (output,) = register.load(target, _noop_context)
    assert (output is stored) is kept
    assert len(output_location.received) == (0 if kept else 1)
    torch.testing.assert_close(output, expected)


def test_run_instructions_rejects_inference_mode() -> None:
    # GIVEN no instructions and an empty register
    register = ActivationRegister()

    # WHEN the instructions run under `torch.inference_mode`
    # THEN the engine raises an error
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        InstructionEngine.run_instructions([], register)


def test_call_stores_an_unchanged_output_again_if_its_stored_input_is_elsewhere() -> None:
    # GIVEN a call that returns its input, and an output location that does not hold the stored input
    input_ref, target = InputRef(uuid.uuid4(), "x"), NodeRef(uuid.uuid4(), "y")
    stored = torch.arange(12.0).reshape(3, 4)
    register = ActivationRegister()
    register.store(input_ref, _noop_context, ActivationDataset([stored]))
    output_location = _CopyingLocation(holding=False)
    instruction = CallFunction(
        caller=lambda x: x,
        args=[input_ref],
        kwargs={},
        target=target,
        context=_noop_context,
        input_location=_CopyingLocation(),
        output_location=output_location,
    )

    # WHEN the call runs
    instruction.execute(register)

    # THEN the output goes to the output location, from the placed input
    (output,) = register.load(target, _noop_context)
    assert output is not stored
    assert len(output_location.received) == 1
    assert output_location.received[0] is not stored
    torch.testing.assert_close(output, stored)
