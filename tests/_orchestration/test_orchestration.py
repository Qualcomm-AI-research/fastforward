# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

# pylint: disable=missing-function-docstring
import contextlib
import copy
import dataclasses
import functools
import operator

from collections.abc import Iterator
from pathlib import Path

import fastforward as ff
import pytest
import torch

from fastforward._orchestration import registry
from fastforward._orchestration.data_flow import (
    FlowOp,
    Gradient,
    InputActivations,
    ModelOutputs,
    OutputActivations,
)
from fastforward._orchestration.graph_module import Span
from fastforward._orchestration.instruction_engine import ActivationBundle
from fastforward._orchestration.location import BudgetLocation, DiskLocation, LocationLike
from fastforward._orchestration.registry import AlgorithmSpec
from fastforward._orchestration.trace import _MIN_TORCH_VERSION, trace
from fastforward.nn import QuantizerStub
from fastforward.orchestration import Offload, _batched
from fastforward.quantized_tensor import QuantizedTensor
from packaging.version import Version
from torch import nn
from typing_extensions import override

from ._models import (
    KwargForward,
    LogitsOutputModel,
    QuantizedResidualTwoLinear,
    ResidualStack,
    ResidualTwoLinear,
    TwoLinear,
)
from .conftest import make_flows, sgd_step

pytestmark = pytest.mark.skipif(
    Version(torch.__version__.split("+", 1)[0]) < _MIN_TORCH_VERSION,
    reason=f"requires PyTorch >= {_MIN_TORCH_VERSION}",
)


def test_batched_returns_complete_and_partial_chunks() -> None:
    # WHEN data is split into chunks
    batches = _batched(range(5), 2)

    # THEN the final partial chunk is retained
    assert list(batches) == [(0, 1), (2, 3), (4,)]


def test_batched_consumes_data_lazily() -> None:
    # GIVEN an iterator that records consumption
    consumed: list[int] = []

    def data() -> Iterator[int]:
        for item in range(3):
            consumed.append(item)
            yield item

    # WHEN only the first chunk is requested
    batches = _batched(data(), 2)
    assert next(batches) == (0, 1)

    # THEN the remaining data has not been consumed
    assert consumed == [0, 1]


@pytest.mark.slow
def test_layerwise_optimize_targets_only_selected_module(two_linear: TwoLinear) -> None:
    # GIVEN a traceable model and calibration data
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(4)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    # GIVEN a spec that targets only fc1
    spec = AlgorithmSpec(
        fn=functools.partial(sgd_step, lr=0.1),
        target=[model.fc1],
        flows=make_flows(),
    )

    # WHEN we run the public layerwise_optimize
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN fc1's weights changed and fc2's did not (target resolution + reduction)
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert torch.allclose(initial_w2, model.fc2.weight.data)


def test_layerwise_optimize_with_prebuilt_graph_skips_tracing(two_linear: TwoLinear) -> None:
    # GIVEN a model whose graph we trace ahead of time
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    graph = trace(model, calibration[0])
    initial_w1 = model.fc1.weight.data.clone()

    # GIVEN a spec targeting fc1
    spec = AlgorithmSpec(
        fn=functools.partial(sgd_step, lr=0.1),
        target=[model.fc1],
        flows=make_flows(),
    )

    # WHEN we pass the prebuilt graph (so layerwise_optimize does not trace again)
    ff.layerwise_optimize(model, calibration, spec, graph=graph)

    # THEN the targeted layer was still optimized through the supplied graph
    assert not torch.allclose(initial_w1, model.fc1.weight.data)


def test_layerwise_optimize_without_sample_or_graph_raises(two_linear: TwoLinear) -> None:
    # GIVEN a model and calibration data, but no example input and no graph
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    spec = AlgorithmSpec(fn=sgd_step, target=[model.fc1], flows=make_flows())

    # WHEN we omit both, there is nothing to trace with
    # THEN a TypeError is raised instead of a guess at the example input
    with pytest.raises(TypeError, match="needs an example input"):
        ff.layerwise_optimize(model, calibration, spec)


def test_layerwise_optimize_with_graph_and_sample_raises(two_linear: TwoLinear) -> None:
    # GIVEN a model with a pre-built graph
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    graph = trace(model, calibration[0])
    spec = AlgorithmSpec(fn=sgd_step, target=[model.fc1], flows=make_flows())

    # WHEN we also pass an example input, which the given graph would never use
    # THEN a TypeError is raised
    with pytest.raises(TypeError, match="Cannot combine graph="):
        ff.layerwise_optimize(model, calibration, spec, graph=graph, sample_args=(calibration[0],))


@pytest.mark.slow
def test_layerwise_optimize_traces_with_both_sample_args_and_kwargs() -> None:
    # GIVEN a model whose forward takes one positional and one keyword-only input
    model = KwargForward().eval()
    calibration = [{"x": torch.randn(2, 4), "scale": torch.randn(2, 4)} for _ in range(3)]
    initial_w = model.fc.weight.data.clone()

    spec = AlgorithmSpec(
        fn=functools.partial(sgd_step, lr=0.1),
        target=[model.fc],
        flows=make_flows(),
    )

    # WHEN the example input is split over sample_args and sample_kwargs
    ff.layerwise_optimize(
        model,
        calibration,
        spec,
        sample_args=(calibration[0]["x"],),
        sample_kwargs={"scale": calibration[0]["scale"]},
    )

    # THEN the model traced and the targeted layer was optimized
    assert not torch.allclose(initial_w, model.fc.weight.data)


def test_layerwise_optimize_with_offloading_runs_execution_context(two_linear: TwoLinear) -> None:
    # GIVEN a model, calibration data, and a CPU-to-CPU offloading strategy
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    cpu = torch.device("cpu")
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    # GIVEN a spec targeting fc1
    spec = AlgorithmSpec(
        fn=functools.partial(sgd_step, lr=0.1),
        target=[model.fc1],
        flows=make_flows(),
    )

    # WHEN we run with an offloading strategy (exercises _ExecutionContext's pass wiring)
    ff.layerwise_optimize(
        model,
        calibration,
        spec,
        sample_args=(calibration[0],),
        config=ff.OrchestrationConfig(offloading=Offload(compute=cpu, weights=cpu)),
    )

    # THEN only the targeted layer changed
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert torch.allclose(initial_w2, model.fc2.weight.data)


@dataclasses.dataclass(frozen=True, eq=False)
class _CountingDiskLocation(DiskLocation):
    """A disk location that counts the tensors it stores in files."""

    stored_shapes: list[torch.Size] = dataclasses.field(default_factory=list)

    @override
    def receive(self, tensor: torch.Tensor) -> torch.Tensor:
        self.stored_shapes.append(tensor.shape)
        return super().receive(tensor)


def test_file_backed_activations_match_memory_backed_results(
    two_linear: TwoLinear, tmp_path: Path
) -> None:
    # GIVEN one model that keeps activations in memory and a copy that stores them in files
    in_memory_model = two_linear.eval()
    on_disk_model = copy.deepcopy(in_memory_model)
    calibration_data = [torch.randn(2, 8) for _ in range(3)]
    cpu = torch.device("cpu")
    disk_location = _CountingDiskLocation(tmp_path)

    def run(model: TwoLinear, activation_location: LocationLike) -> None:
        spec = AlgorithmSpec(fn=sgd_step, target=[model.fc2], flows=make_flows())
        ff.layerwise_optimize(
            model,
            calibration_data,
            spec,
            sample_args=(calibration_data[0],),
            config=ff.OrchestrationConfig(
                offloading=Offload(compute=cpu, weights=cpu, activations=activation_location)
            ),
        )

    # WHEN we optimize both
    run(in_memory_model, cpu)
    run(on_disk_model, disk_location)

    # THEN both layer outputs from every calibration batch were stored on disk
    assert len(disk_location.stored_shapes) == 2 * len(calibration_data)

    # THEN temporary activation files are cleaned up after execution
    assert list(tmp_path.iterdir()) == []

    # THEN file-based activation storage produces the same updated weights
    assert torch.equal(on_disk_model.fc2.weight.data, in_memory_model.fc2.weight.data)


def test_budgeted_activations_match_memory_backed_results(
    two_linear: TwoLinear, tmp_path: Path
) -> None:
    # GIVEN one model that keeps activations in memory and a copy with a budget for two of them
    in_memory_model = two_linear.eval()
    budget_model = copy.deepcopy(in_memory_model)
    calibration_data = [torch.randn(2, 8) for _ in range(3)]
    cpu = torch.device("cpu")
    disk_location = _CountingDiskLocation(tmp_path)
    budget_location = BudgetLocation(cpu, budget=2 * 2 * 8 * 4, spill=disk_location)

    def run(model: TwoLinear, activation_location: LocationLike) -> None:
        spec = AlgorithmSpec(fn=sgd_step, target=[model.fc2], flows=make_flows())
        ff.layerwise_optimize(
            model,
            calibration_data,
            spec,
            sample_args=(calibration_data[0],),
            config=ff.OrchestrationConfig(
                offloading=Offload(compute=cpu, weights=cpu, activations=activation_location)
            ),
        )

    # WHEN we optimize both
    run(in_memory_model, cpu)
    run(budget_model, budget_location)

    # THEN some activations spilled, and some stayed in memory
    assert 0 < len(disk_location.stored_shapes) < 2 * len(calibration_data)

    # THEN all room and all files are given back after execution
    assert budget_location.held_bytes == 0
    assert list(tmp_path.iterdir()) == []

    # THEN a budget does not change the updated weights
    assert torch.equal(budget_model.fc2.weight.data, in_memory_model.fc2.weight.data)


def test_offloading_refuses_a_name_that_is_no_device() -> None:
    # GIVEN a compute field that names no device
    # WHEN we build the strategy
    # THEN it is refused at once, before any model runs
    with pytest.raises(ValueError, match="does not name a device"):
        Offload(compute="gpu0")


def test_offload_rejects_directory_as_compute_location(tmp_path: Path) -> None:
    # GIVEN a compute field that names a directory
    # WHEN we build the strategy
    # THEN it is refused, because computation happens on a device
    with pytest.raises(TypeError, match="'compute' must be"):
        Offload(compute=tmp_path)


def test_offloading_can_rest_weights_in_files(two_linear: TwoLinear, tmp_path: Path) -> None:
    # GIVEN one model that rests its weights in memory and a copy that rests them in files
    in_memory_model = two_linear.eval()
    on_disk_model = copy.deepcopy(in_memory_model)
    calibration_data = [torch.randn(2, 8) for _ in range(3)]
    cpu = torch.device("cpu")

    def run(model: TwoLinear, weight_location: LocationLike) -> None:
        spec = AlgorithmSpec(fn=sgd_step, target=[model.fc1], flows=make_flows())
        ff.layerwise_optimize(
            model,
            calibration_data,
            spec,
            sample_args=(calibration_data[0],),
            config=ff.OrchestrationConfig(offloading=Offload(compute=cpu, weights=weight_location)),
        )

    # WHEN we optimize both
    run(in_memory_model, cpu)
    run(on_disk_model, tmp_path)

    # THEN resting weights in files leaves the model weights unchanged
    assert torch.equal(on_disk_model.fc1.weight.data, in_memory_model.fc1.weight.data)

    # THEN the model is restored to ordinary device storage and temporary files are removed
    assert not on_disk_model.fc1.weight.is_shared()
    assert list(tmp_path.iterdir()) == []


def test_layerwise_optimize_calls_algorithm_once_per_target(two_linear: TwoLinear) -> None:
    # GIVEN a model and an algorithm that records the modules it is invoked on
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    seen: list[nn.Module] = []

    def spy(module: nn.Module, bundle: ActivationBundle) -> None:
        del bundle
        seen.append(module)

    # GIVEN a spec targeting both Linear layers
    spec = AlgorithmSpec(fn=spy, target=[model.fc1, model.fc2], flows=make_flows())

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN the algorithm ran exactly once per targeted module
    assert seen == [model.fc1, model.fc2]


def test_layerwise_optimize_override_restores_registry_state(two_linear: TwoLinear) -> None:
    # GIVEN an algorithm with a pre-existing registry entry (Conv2d)
    def algorithm(module: nn.Module, bundle: ActivationBundle) -> None:
        del module, bundle

    registry.register(algorithm, torch.nn.Conv2d, flows=make_flows())
    spec_before = registry._registry[algorithm]
    try:
        model = two_linear.eval()
        calibration = [torch.randn(2, 8) for _ in range(2)]

        # WHEN layerwise_optimize runs with a `targets` override
        ff.layerwise_optimize(
            model, calibration, algorithm, targets=[model.fc1], sample_args=(calibration[0],)
        )

        # THEN the original Conv2d registration is restored after the override exits
        assert registry._registry[algorithm] == spec_before
    finally:
        registry._registry._specs.pop(algorithm, None)


def test_layerwise_optimize_with_explicit_spec(two_linear: TwoLinear) -> None:
    # GIVEN a model and an explicit AlgorithmSpec targeting fc1
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    spec = AlgorithmSpec(
        fn=functools.partial(sgd_step, lr=0.1),
        target=[model.fc1],
        flows=make_flows(),
    )

    # WHEN we pass the spec directly (no register() needed)
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN fc1's weights changed and fc2's did not
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert torch.allclose(initial_w2, model.fc2.weight.data)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _ShiftedBlock(nn.Module):
    """A fold that makes a tensor on the device of its weight, as a rotary embedding does."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 8)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.add(self.fc(x), torch.arange(8, device=self.fc.weight.device))


class _ShiftedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1 = _ShiftedBlock()
        self.block2 = _ShiftedBlock()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.block2(self.block1(x))
        return output


@requires_cuda
@pytest.mark.parametrize("model_type", [TwoLinear, _ShiftedModel])
def test_layerwise_optimize_without_offloading_runs_cpu_data_on_the_device_of_the_weights(
    model_type: type[nn.Module],
) -> None:
    # GIVEN a model on CUDA and calibration data on the CPU, such as from a data loader
    model = model_type().cuda().eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    # The last layer, so that the run computes its input.
    target = [module for module in model.modules() if isinstance(module, nn.Linear)][-1]
    seen: list[nn.Module] = []

    def record(module: nn.Module, *bundles: ActivationBundle) -> None:
        del bundles
        seen.append(module)

    spec = AlgorithmSpec(fn=record, target=[target], flows=make_flows())

    # WHEN we optimize without offloading
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN the algorithm ran on the target, and the weights stay on CUDA
    assert seen == [target]
    assert target.weight.device.type == "cuda"


def test_layerwise_optimize_with_multiple_specs(two_linear: TwoLinear) -> None:
    # GIVEN two specs with different algorithms targeting different modules
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    spec_fc1 = AlgorithmSpec(
        fn=functools.partial(sgd_step, lr=0.1),
        target=[model.fc1],
        flows=make_flows(),
    )
    spec_fc2 = AlgorithmSpec(
        fn=functools.partial(sgd_step, lr=0.05),
        target=[model.fc2],
        flows=make_flows(),
    )

    # WHEN we pass both specs as a list
    ff.layerwise_optimize(model, calibration, [spec_fc1, spec_fc2], sample_args=(calibration[0],))

    # THEN both modules were optimized
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert not torch.allclose(initial_w2, model.fc2.weight.data)


def _double_weight(module: nn.Linear) -> None:
    """An algorithm that reads no data, and doubles the weight."""
    with torch.no_grad():
        module.weight.mul_(2.0)


@pytest.mark.parametrize("data_free_first", [True, False], ids=["data-free-first", "data-first"])
def test_layerwise_optimize_runs_the_specs_on_one_layer_in_list_order(
    two_linear: TwoLinear, data_free_first: bool
) -> None:
    # GIVEN a spec on fc1 that reads no data, and one that reads the original inputs of fc1.
    # The two steps give a different result in the other order.
    model = two_linear.eval()
    reference = copy.deepcopy(model)
    calibration = [torch.randn(2, 8) for _ in range(3)]
    double = AlgorithmSpec(fn=_double_weight, target=[model.fc1], flows=[])
    step = AlgorithmSpec(fn=sgd_step, target=[model.fc1], flows=[InputActivations("original")])
    specs = [double, step] if data_free_first else [step, double]

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, specs, sample_args=(calibration[0],))

    # THEN fc1 is the result of the two steps run eagerly, in list order, and fc2 is unchanged
    for spec in specs:
        if spec is double:
            _double_weight(reference.fc1)
        else:
            sgd_step(reference.fc1, [((batch,), {}) for batch in calibration])  # type: ignore[arg-type]
    torch.testing.assert_close(model.fc1.weight, reference.fc1.weight)
    torch.testing.assert_close(model.fc2.weight, reference.fc2.weight)


def test_layerwise_optimize_runs_specs_that_read_no_data_on_one_layer(
    two_linear: TwoLinear,
) -> None:
    # GIVEN two specs on fc1 that read no data
    model = two_linear.eval()
    initial = model.fc1.weight.detach().clone()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    spec = AlgorithmSpec(fn=_double_weight, target=[model.fc1], flows=[])

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, [spec, spec], sample_args=(calibration[0],))

    # THEN both ran
    torch.testing.assert_close(model.fc1.weight, 4 * initial)


@pytest.mark.parametrize("chunk_size", [None, 2], ids=["whole", "chunked"])
def test_layerwise_optimize_gives_each_spec_on_one_layer_the_result_of_its_flowop(
    two_linear: TwoLinear, chunk_size: int | None
) -> None:
    # GIVEN two specs on fc1 that read an op over the original outputs of fc1, and the first
    # spec changes the weight
    model = two_linear.eval()
    calibration = [torch.randn(2, 5, 8) for _ in range(3)]
    with torch.no_grad():
        expected = sum(model.fc1(batch).sum() for batch in calibration)
    received: list[torch.Tensor] = []

    def record_then_double(module: nn.Linear, total: torch.Tensor) -> None:
        received.append(total)
        _double_weight(module)

    def record(module: nn.Module, total: torch.Tensor) -> None:
        del module
        received.append(total)

    op = FlowOp(_total, combine=operator.add, activations=OutputActivations("original"))
    specs = [
        AlgorithmSpec(fn=fn, target=[model.fc1], flows=[op]) for fn in (record_then_double, record)
    ]

    # WHEN the model is optimized
    ff.layerwise_optimize(
        model,
        calibration,
        specs,
        sample_args=(calibration[0],),
        config=ff.OrchestrationConfig(chunk_size=chunk_size),
    )

    # THEN both specs received the result of the op on the weights from before the change
    assert len(received) == 2
    for total in received:
        torch.testing.assert_close(total, expected)


def _squared_outputs(outputs: ActivationBundle) -> Iterator[torch.Tensor]:
    """Yield the sum of the squared model outputs for every batch."""
    for (output,), _ in outputs:
        yield output.pow(2).sum()


def test_layerwise_optimize_gives_each_spec_on_one_layer_the_original_gradient(
    two_linear: TwoLinear,
) -> None:
    # GIVEN two specs on fc1 that read the gradient of the original outputs of fc1, and change
    # the weight
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    expected = []
    for batch in calibration:
        hidden = model.fc1(batch).detach().requires_grad_()
        model.fc2(model.act(hidden)).pow(2).sum().backward()
        assert hidden.grad is not None
        expected.append(hidden.grad)
    model.zero_grad()
    received: list[list[torch.Tensor]] = []

    def record_then_double(module: nn.Linear, gradient: ActivationBundle) -> None:
        received.append([g for (g,), _ in gradient])
        _double_weight(module)

    gradient = Gradient(_squared_outputs, outputs=ModelOutputs("original"))
    spec = AlgorithmSpec(fn=record_then_double, target=[model.fc1], flows=[gradient])

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, [spec, spec], sample_args=(calibration[0],))

    # THEN both specs received the gradient on the original weights
    assert len(received) == 2
    for gradients in received:
        torch.testing.assert_close(gradients, expected)


def test_layerwise_optimize_runs_specs_on_an_equal_span_on_one_subgraph(
    two_linear: TwoLinear,
) -> None:
    # GIVEN two specs on the same Span
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    seen: list[tuple[str, nn.Module]] = []

    span = Span(start=model.fc1, end=model.act)

    def record(name: str, module: nn.Module, bundle: ActivationBundle) -> None:
        del bundle
        seen.append((name, module))

    specs = [
        AlgorithmSpec(fn=functools.partial(record, name), target=span, flows=make_flows())
        for name in ("first", "second")
    ]

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, specs, sample_args=(calibration[0],))

    # THEN both specs ran in list order, on one subgraph
    assert [name for name, _ in seen] == ["first", "second"]
    assert seen[0][1] is seen[1][1]


def test_layerwise_optimize_rejects_specs_that_share_part_of_a_region(
    two_linear: TwoLinear,
) -> None:
    # GIVEN a spec on a Span over fc1 and act, and a spec on fc1 only
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]

    region = Span(start=model.fc1, end=model.act)
    span = AlgorithmSpec(fn=sgd_step, target=region, flows=make_flows())
    fc1 = AlgorithmSpec(fn=sgd_step, target=[model.fc1], flows=make_flows())

    # WHEN we optimize
    # THEN it is refused, because the order of the two specs on fc1 is not clear
    with pytest.raises(ValueError, match="equal or disjoint regions"):
        ff.layerwise_optimize(model, calibration, [span, fc1], sample_args=(calibration[0],))


def test_layerwise_optimize_with_span_region(two_linear: TwoLinear) -> None:
    # GIVEN a model and a Span covering fc1 through act
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(4)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    span = Span(start=model.fc1, end=model.act)

    spec = AlgorithmSpec(fn=functools.partial(sgd_step, lr=0.1), target=span, flows=make_flows())

    # WHEN we optimize with a Span region
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN fc1 is optimized (it's inside the span) and fc2 is not
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert torch.allclose(initial_w2, model.fc2.weight.data)


def test_layerwise_optimize_entire_graph_span(two_linear: TwoLinear) -> None:
    # GIVEN a model and a Span covering the entire graph (fc1 through fc2)
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(4)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    span = Span(start=model.fc1, end=model.fc2)

    spec = AlgorithmSpec(fn=functools.partial(sgd_step, lr=0.1), target=span, flows=make_flows())

    # WHEN we optimize spanning the whole graph
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN all weights changed
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert not torch.allclose(initial_w2, model.fc2.weight.data)


def test_layerwise_optimize_fn_receives_correct_params_and_batches(two_linear: TwoLinear) -> None:
    # GIVEN a model and a spy algorithm that records what it receives
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(5)]
    received: dict[str, object] = {}

    def spy(module: nn.Module, bundle: ActivationBundle) -> None:
        received["param_ids"] = {id(p) for p in module.parameters()}
        received["batches"] = list(bundle)

    spec = AlgorithmSpec(fn=spy, target=[model.fc1], flows=make_flows())

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN the fn received fc1's parameters by identity and the correct batch count
    assert id(model.fc1.weight) in received["param_ids"]  # type: ignore[operator]
    assert id(model.fc1.bias) in received["param_ids"]  # type: ignore[operator]
    assert id(model.fc2.weight) not in received["param_ids"]  # type: ignore[operator]
    assert len(received["batches"]) == len(calibration)  # type: ignore[arg-type]


def _total(activations: ActivationBundle) -> torch.Tensor:
    """The sum of all values: one tensor for the whole calibration set."""
    return torch.stack([args[0].sum() for args, _ in activations]).sum()


@pytest.mark.parametrize("chunk_size", [None, 2], ids=["whole", "chunked"])
@pytest.mark.parametrize("offload", [False, True], ids=["in-place", "offloaded"])
def test_layerwise_optimize_gives_the_algorithm_the_result_of_a_flowop(
    two_linear: TwoLinear, offload: bool, chunk_size: int | None
) -> None:
    # GIVEN an algorithm that records what it receives, and a FlowOp over the original inputs
    model = two_linear.eval()
    calibration = [torch.randn(2, 5, 8) for _ in range(3)]
    received: dict[nn.Module, torch.Tensor] = {}

    def record(module: nn.Module, total: torch.Tensor) -> None:
        received[module] = total

    spec = AlgorithmSpec(
        fn=record,
        target=[model.fc1, model.fc2],
        flows=[FlowOp(_total, combine=operator.add, activations=InputActivations("original"))],
    )
    cpu = torch.device("cpu")
    offloading = Offload(compute=cpu, weights=cpu, activations=cpu) if offload else None

    # WHEN the model is optimized
    ff.layerwise_optimize(
        model,
        calibration,
        spec,
        sample_args=(calibration[0],),
        config=ff.OrchestrationConfig(offloading=offloading, chunk_size=chunk_size),
    )

    # THEN each layer received the result of the op over all calibration batches, as a tensor
    hidden = [model.act(model.fc1(batch)) for batch in calibration]
    assert received.keys() == {model.fc1, model.fc2}
    for module, batches in ((model.fc1, calibration), (model.fc2, hidden)):
        torch.testing.assert_close(received[module], sum(batch.sum() for batch in batches))


@pytest.mark.parametrize("chunk_size", [None, 2], ids=["whole", "chunked"])
def test_layerwise_optimize_binds_dict_items_to_the_inputs(chunk_size: int | None) -> None:
    # GIVEN a model with two inputs, and calibration items that are dicts of those inputs
    model = KwargForward().eval()
    calibration = [{"x": torch.randn(2, 4), "scale": torch.randn(2, 4)} for _ in range(3)]
    received: dict[nn.Module, torch.Tensor] = {}

    def record(module: nn.Module, total: torch.Tensor) -> None:
        received[module] = total

    spec = AlgorithmSpec(
        fn=record,
        target=[model.fc],
        flows=[FlowOp(_total, combine=operator.add, activations=InputActivations("original"))],
    )

    # WHEN the model is optimized
    ff.layerwise_optimize(
        model,
        calibration,
        spec,
        sample_args=(calibration[0]["x"],),
        sample_kwargs={"scale": calibration[0]["scale"]},
        config=ff.OrchestrationConfig(chunk_size=chunk_size),
    )

    # THEN the layer read the `x` of every item
    torch.testing.assert_close(received[model.fc], sum(item["x"].sum() for item in calibration))


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_orchestration_config_rejects_a_chunk_size_below_one(chunk_size: int) -> None:
    # WHEN a config is made with a chunk size below one
    # THEN it raises a ValueError
    with pytest.raises(ValueError, match="chunk_size must be at least one"):
        ff.OrchestrationConfig(chunk_size=chunk_size)


def test_layerwise_optimize_rejects_chunking_one_tensor(two_linear: TwoLinear) -> None:
    # GIVEN one tensor as calibration data
    model = two_linear.eval()
    data = torch.randn(4, 8)
    spec = AlgorithmSpec(
        fn=lambda module, total: None,
        target=[model.fc1],
        flows=[FlowOp(_total, combine=operator.add, activations=InputActivations("original"))],
    )

    # WHEN it is optimized in chunks
    # THEN it raises a TypeError
    with pytest.raises(TypeError, match="Cannot chunk one tensor"):
        ff.layerwise_optimize(
            model,
            data,
            spec,
            sample_args=(data,),
            config=ff.OrchestrationConfig(chunk_size=2),
        )


def test_layerwise_optimize_with_checkpointed_layers_reads_the_same_gradients() -> None:
    # GIVEN a residual stack with a region in every layer that records its gradient
    model = ResidualStack(depth=3).eval()
    calibration = [torch.randn(2, 3, 8) for _ in range(2)]
    regions = [model.get_submodule(f"layers.{index}.mlp.up") for index in range(3)]

    def run(config: ff.OrchestrationConfig) -> dict[nn.Module, list[torch.Tensor]]:
        reads: dict[nn.Module, list[torch.Tensor]] = {}

        def record(module: nn.Module, gradients: ActivationBundle) -> None:
            reads[module] = [args[0] for args, _ in gradients]

        objective = Gradient(_sum_of_squares, outputs=ModelOutputs("original"))
        spec = AlgorithmSpec(fn=record, target=regions, flows=[objective])
        ff.layerwise_optimize(
            model, calibration, spec, sample_args=(calibration[0],), config=config
        )
        return reads

    # WHEN we run without a checkpoint and with a checkpoint on every layer
    kept = run(ff.OrchestrationConfig())
    checkpointed = run(ff.OrchestrationConfig(grad_checkpoint=ff.mpath.query("layers/*")))

    # THEN every region reads the same gradients
    assert kept.keys() == checkpointed.keys() == set(regions)
    for region in regions:
        for one, two in zip(kept[region], checkpointed[region], strict=True):
            torch.testing.assert_close(one, two)


def test_layerwise_optimize_ignores_checkpointed_layers_that_enclose_no_target() -> None:
    # GIVEN a residual stack with a target in the first layer only
    model = ResidualStack(depth=3).eval()
    calibration = [torch.randn(2, 3, 8)]
    reads: list[torch.Tensor] = []

    def record(_module: nn.Module, gradients: ActivationBundle) -> None:
        reads.extend(args[0] for args, _ in gradients)

    objective = Gradient(_sum_of_squares, outputs=ModelOutputs("original"))
    target = model.get_submodule("layers.0.mlp.up")
    spec = AlgorithmSpec(fn=record, target=[target], flows=[objective])

    # WHEN we checkpoint every layer
    ff.layerwise_optimize(
        model,
        calibration,
        spec,
        sample_args=(calibration[0],),
        config=ff.OrchestrationConfig(grad_checkpoint=ff.mpath.query("layers/*")),
    )

    # THEN the layers without a target are ignored and the target reads its gradient
    assert len(reads) == 1


def _sum_of_squares(outputs: ActivationBundle) -> Iterator[torch.Tensor]:
    for (output,), _ in outputs:
        yield output.square().sum()


def _calibrated_residual_model(residual_quantizer: ff.nn.Quantizer) -> ResidualTwoLinear:
    """A `ResidualTwoLinear` whose residual add is quantized by `residual_quantizer`."""
    model = ResidualTwoLinear().eval()
    ff.quantize_model(model, extra_conversion={ResidualTwoLinear: QuantizedResidualTwoLinear})
    ff.find_quantizers(model, "**/[quantizer:activation/output]").initialize(
        ff.nn.LinearQuantizer, num_bits=3
    )
    model.residual_quantizer = residual_quantizer
    with torch.no_grad(), ff.strict_quantization(False):
        with ff.estimate_ranges(model, ff.range_setting.smoothed_minmax):
            model(torch.randn(4, 8))
    return model


def _fc2_inputs(
    model: ResidualTwoLinear, calibration: list[torch.Tensor], flow: str
) -> list[torch.Tensor]:
    """The inputs that `layerwise_optimize` gives an algorithm on `model.fc2`."""
    seen: list[torch.Tensor] = []

    def record(_module: nn.Module, bundle: ActivationBundle) -> None:
        seen.extend(args[0] for args, _ in bundle)

    spec = AlgorithmSpec(record, [model.fc2], [InputActivations(flow)])
    ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))
    return seen


def _real_fc2_inputs(
    model: ResidualTwoLinear, calibration: list[torch.Tensor]
) -> list[torch.Tensor]:
    """The inputs that `model.fc2` receives when `model` itself runs."""
    seen: list[torch.Tensor] = []
    handle = model.fc2.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    with torch.no_grad(), ff.strict_quantization(False):
        for batch in calibration:
            model(batch)
    handle.remove()
    return seen


@pytest.mark.parametrize("flow", ["quantized", "original"])
def test_layerwise_optimize_flows_apply_quantizers_of_a_container(flow: str) -> None:
    # GIVEN a model that quantizes a residual add in its own forward, outside the linear layers
    torch.manual_seed(0)
    model = _calibrated_residual_model(ff.nn.LinearQuantizer(num_bits=3))
    calibration = [torch.randn(4, 8) for _ in range(2)]
    context = ff.disable_quantization(model) if flow == "original" else contextlib.nullcontext()
    with context:
        expected = _real_fc2_inputs(model, calibration)

    # WHEN an algorithm on fc2 reads its input activations
    got = _fc2_inputs(model, calibration, flow)

    # THEN it gets the inputs of fc2 in the model, bit for bit
    assert len(got) == len(expected)
    for actual, reference in zip(got, expected):
        assert type(actual) is type(reference)
        assert torch.equal(_dequantize(actual), _dequantize(reference))


def test_layerwise_optimize_traces_again_after_a_quantizer_is_replaced() -> None:
    # GIVEN a model that was optimized while its residual quantizer was a stub
    torch.manual_seed(0)
    model = _calibrated_residual_model(QuantizerStub(output_quantizer=True))
    calibration = [torch.randn(4, 8) for _ in range(2)]
    _fc2_inputs(model, calibration, "quantized")

    # WHEN the stub is replaced by a quantizer and the model is optimized again
    model.residual_quantizer = ff.nn.LinearQuantizer(num_bits=3)
    with torch.no_grad(), ff.strict_quantization(False):
        with ff.estimate_ranges(model, ff.range_setting.smoothed_minmax):
            model(torch.randn(4, 8))
    got = _fc2_inputs(model, calibration, "quantized")

    # THEN the algorithm gets the input quantized by the new quantizer
    expected = _real_fc2_inputs(model, calibration)
    for actual, reference in zip(got, expected, strict=True):
        assert isinstance(actual, QuantizedTensor)
        assert torch.equal(actual.dequantize(), reference.dequantize())


def test_trace_keeps_quantizers_of_leaves_inside_the_leaves() -> None:
    # GIVEN a model with quantizers in its linear layers and in its own forward
    model = _calibrated_residual_model(ff.nn.LinearQuantizer(num_bits=3))

    # WHEN the model is traced
    graph = trace(model, torch.randn(4, 8))

    # THEN the linear layers are leaves and the container's quantizer is a node of its own
    modules = {name: module for name, module in graph.named_children()}
    assert modules == {
        "fc1": model.fc1,
        "residual_quantizer": model.residual_quantizer,
        "fc2": model.fc2,
    }


def _dequantize(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.dequantize() if isinstance(tensor, QuantizedTensor) else tensor


def test_layerwise_optimize_runs_yaqa_on_a_model_that_returns_its_logits_in_an_object() -> None:
    # GIVEN a model with quantized linear layers that returns its logits in an object, like a
    # Hugging Face causal language model
    torch.manual_seed(0)
    model = LogitsOutputModel()
    for name in ("fc1", "fc2"):
        setattr(model, name, ff.quantize_model(getattr(model, name)))
    ff.find_quantizers(model, ff.mpath.query("**/[quantizer:parameter/weight]")).initialize(
        ff.nn.LinearQuantizer, num_bits=3
    )
    model.eval()
    calibration = [torch.randn(2, 3, 4) for _ in range(2)]
    before = [model.fc1.weight.detach().clone(), model.fc2.weight.detach().clone()]

    # WHEN we optimize with the default flow of YAQA
    ff.layerwise_optimize(model, calibration, ff.algorithms.yaqa, sample_args=(calibration[0],))

    # THEN YAQA read the logits from the object and rounded the weight of each layer
    after = [model.fc1.weight, model.fc2.weight]
    assert all(not torch.equal(new, old) for new, old in zip(after, before))


def test_layerwise_optimize_gives_the_algorithm_inputs_without_autograd_history(
    two_linear: TwoLinear,
) -> None:
    # GIVEN a spec on fc2 that records the grad mode and the inputs it gets
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    grad_modes: list[bool] = []
    inputs: list[torch.Tensor] = []

    def record(_module: nn.Module, bundle: ActivationBundle) -> None:
        grad_modes.append(torch.is_grad_enabled())
        inputs.extend(args[0] for args, _ in bundle)

    spec = AlgorithmSpec(record, [model.fc2], make_flows())

    # WHEN layerwise_optimize runs while the caller enables gradients
    with torch.enable_grad():
        ff.layerwise_optimize(model, calibration, spec, sample_args=(calibration[0],))

    # THEN the algorithm runs without gradients, on inputs that fc1 did not link to autograd
    assert grad_modes == [False]
    assert len(inputs) == len(calibration)
    assert all(tensor.grad_fn is None for tensor in inputs)


@pytest.mark.slow
@pytest.mark.parametrize(
    "algorithm",
    [ff.algorithms.gptq, functools.partial(ff.algorithms.adaround, num_iterations=2)],
    ids=["gptq", "adaround"],
)
def test_layerwise_optimize_runs_an_algorithm_when_the_caller_enables_gradients(
    algorithm: registry.Algorithm,
) -> None:
    # GIVEN a model with a weight quantizer on each linear layer
    model = ResidualTwoLinear().eval()
    ff.quantize_model(model, extra_conversion={ResidualTwoLinear: QuantizedResidualTwoLinear})
    ff.find_quantizers(model, "**/[quantizer:parameter/weight]").initialize(
        ff.nn.LinearQuantizer, num_bits=3
    )
    calibration = [torch.randn(4, 8) for _ in range(2)]
    initial_weight = model.fc1.weight.detach().clone()

    # WHEN the algorithm runs while the caller enables gradients
    with torch.enable_grad():
        ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN it changes the weights
    assert not torch.equal(model.fc1.weight, initial_weight)
