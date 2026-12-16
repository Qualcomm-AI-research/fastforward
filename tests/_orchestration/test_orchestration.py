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
from typing import Any, override
from unittest.mock import patch

import fastforward as ff
import pytest
import torch

from fastforward._orchestration.data_flow import (
    FlowOp,
    Gradient,
    InputActivations,
    ModelOutputs,
    OutputActivations,
)
from fastforward._orchestration.execution import _batched
from fastforward._orchestration.graph_module import Span
from fastforward._orchestration.instruction_engine import ActivationBundle
from fastforward._orchestration.location import BudgetLocation, DiskLocation, LocationLike
from fastforward._orchestration.targets import TargetType
from fastforward._orchestration.trace import _MIN_TORCH_VERSION, trace
from fastforward.nn import QuantizerStub
from fastforward.orchestration import Offload
from fastforward.quantized_tensor import QuantizedTensor
from packaging.version import Version
from torch import nn

from ._models import (
    CausalLMLike,
    DecoderLayer,
    KwargForward,
    LogitsOutputModel,
    QuantizedResidualTwoLinear,
    ResidualStack,
    ResidualTwoLinear,
    TwoLayerModel,
    TwoLinear,
)
from .conftest import make_algorithm, make_flows, sgd_step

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

    # GIVEN an algorithm that targets only fc1
    algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.1),
        module=[model.fc1],
        flows=make_flows(),
    )

    # WHEN we run the public layerwise_optimize
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN fc1's weights changed and fc2's did not (target resolution + reduction)
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert torch.allclose(initial_w2, model.fc2.weight.data)


@ff.orchestration.algorithm(
    module=ff.orchestration.target(nn.Linear),
    bundle=ff.orchestration.data(InputActivations("original")),
)
def _sgd(module: nn.Module, bundle: ActivationBundle, *, lr: float = 0.1) -> None:
    sgd_step(module, bundle, lr=lr)


def test_layerwise_optimize_with_an_algorithm_uses_its_default_target(
    two_linear: TwoLinear,
) -> None:
    # GIVEN a model and an algorithm whose default target is every Linear
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(4)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    # WHEN we optimize with the algorithm
    ff.layerwise_optimize(model, calibration, _sgd(), sample_args=(calibration[0],))

    # THEN both layers were optimized
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert not torch.allclose(initial_w2, model.fc2.weight.data)


def test_layerwise_optimize_with_an_orchestrated_algorithm(two_linear: TwoLinear) -> None:
    # GIVEN a model and an algorithm that targets only fc1
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(4)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()
    algorithm = _sgd(lr=0.1).orchestrate(module=model.fc1)

    # WHEN we optimize with the algorithm
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN fc1's weights changed and fc2's did not
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert torch.allclose(initial_w2, model.fc2.weight.data)


def _conv_modules(model: nn.Module) -> Iterator[nn.Module]:
    yield from (module for module in model.modules() if isinstance(module, nn.Conv2d))


@pytest.mark.parametrize("conv_target", [nn.Conv2d, _conv_modules], ids=["type", "generator"])
def test_layerwise_optimize_with_an_algorithm_without_targets_raises(
    two_linear: TwoLinear, conv_target: TargetType
) -> None:
    # GIVEN a model without Conv2d modules, and a group in which one algorithm targets Conv2d
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    algorithms = _sgd() | _sgd().orchestrate(module=conv_target)

    # WHEN we optimize with the group
    # THEN it raises NoTargetsFound for the algorithm without targets, before the trace
    with (
        patch("fastforward.orchestration.trace") as traced,
        pytest.raises(ff.orchestration.NoTargetsFound, match="matched no regions on TwoLinear"),
    ):
        ff.layerwise_optimize(model, calibration, algorithms, sample_args=(calibration[0],))
    traced.assert_not_called()


def test_layerwise_optimize_with_prebuilt_graph_skips_tracing(two_linear: TwoLinear) -> None:
    # GIVEN a model whose graph we trace ahead of time
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    graph = trace(model, calibration[0])
    initial_w1 = model.fc1.weight.data.clone()

    # GIVEN an algorithm targeting fc1
    algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.1),
        module=[model.fc1],
        flows=make_flows(),
    )

    # WHEN we pass the prebuilt graph (so layerwise_optimize does not trace again)
    ff.layerwise_optimize(model, calibration, algorithm, graph=graph)

    # THEN the targeted layer was still optimized through the supplied graph
    assert not torch.allclose(initial_w1, model.fc1.weight.data)


def test_layerwise_optimize_without_sample_or_graph_raises(two_linear: TwoLinear) -> None:
    # GIVEN a model and calibration data, but no example input and no graph
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    algorithm = make_algorithm(fn=sgd_step, module=[model.fc1], flows=make_flows())

    # WHEN we omit both, there is nothing to trace with
    # THEN a TypeError is raised instead of a guess at the example input
    with pytest.raises(TypeError, match="needs an example input"):
        ff.layerwise_optimize(model, calibration, algorithm)


def test_layerwise_optimize_with_graph_and_sample_raises(two_linear: TwoLinear) -> None:
    # GIVEN a model with a pre-built graph
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    graph = trace(model, calibration[0])
    algorithm = make_algorithm(fn=sgd_step, module=[model.fc1], flows=make_flows())

    # WHEN we also pass an example input, which the given graph would never use
    # THEN a TypeError is raised
    with pytest.raises(TypeError, match="Cannot combine graph="):
        ff.layerwise_optimize(
            model, calibration, algorithm, graph=graph, sample_args=(calibration[0],)
        )


@pytest.mark.parametrize(
    ("algorithm", "match"),
    [
        (_sgd, r"got the class _sgd\. Make an instance: _sgd\(\)\."),
        (sgd_step, "got function"),
        ([_sgd()], "got list"),
    ],
)
def test_layerwise_optimize_with_wrong_algorithm_type_raises(
    two_linear: TwoLinear, algorithm: Any, match: str
) -> None:
    # GIVEN a model, calibration data and an object that is not an algorithm instance or group
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]

    # WHEN we pass it as the algorithm
    # THEN a TypeError names the wrong type before the model is traced
    with pytest.raises(TypeError, match=match):
        ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))


@pytest.mark.slow
def test_layerwise_optimize_traces_with_both_sample_args_and_kwargs() -> None:
    # GIVEN a model whose forward takes one positional and one keyword-only input
    model = KwargForward().eval()
    calibration = [{"x": torch.randn(2, 4), "scale": torch.randn(2, 4)} for _ in range(3)]
    initial_w = model.fc.weight.data.clone()

    algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.1),
        module=[model.fc],
        flows=make_flows(),
    )

    # WHEN the example input is split over sample_args and sample_kwargs
    ff.layerwise_optimize(
        model,
        calibration,
        algorithm,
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

    # GIVEN an algorithm targeting fc1
    algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.1),
        module=[model.fc1],
        flows=make_flows(),
    )

    # WHEN we run with an offloading strategy (exercises _ExecutionContext's pass wiring)
    ff.layerwise_optimize(
        model,
        calibration,
        algorithm,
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
        algorithm = make_algorithm(fn=sgd_step, module=[model.fc2], flows=make_flows())
        ff.layerwise_optimize(
            model,
            calibration_data,
            algorithm,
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
        algorithm = make_algorithm(fn=sgd_step, module=[model.fc2], flows=make_flows())
        ff.layerwise_optimize(
            model,
            calibration_data,
            algorithm,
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
        algorithm = make_algorithm(fn=sgd_step, module=[model.fc1], flows=make_flows())
        ff.layerwise_optimize(
            model,
            calibration_data,
            algorithm,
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

    # GIVEN an algorithm targeting both Linear layers
    algorithm = make_algorithm(fn=spy, module=[model.fc1, model.fc2], flows=make_flows())

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN the algorithm ran exactly once per targeted module
    assert seen == [model.fc1, model.fc2]


def test_layerwise_optimize_with_a_group_of_algorithms(two_linear: TwoLinear) -> None:
    # GIVEN two algorithms with other hyperparameters on other modules
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    fc1_algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.1),
        module=[model.fc1],
        flows=make_flows(),
    )
    fc2_algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.05),
        module=[model.fc2],
        flows=make_flows(),
    )

    # WHEN we pass both algorithms as a group
    ff.layerwise_optimize(
        model, calibration, fc1_algorithm | fc2_algorithm, sample_args=(calibration[0],)
    )

    # THEN both modules were optimized
    assert not torch.allclose(initial_w1, model.fc1.weight.data)
    assert not torch.allclose(initial_w2, model.fc2.weight.data)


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

    algorithm = make_algorithm(fn=record, module=[target], flows=make_flows())

    # WHEN we optimize without offloading
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN the algorithm ran on the target, and the weights stay on CUDA
    assert seen == [target]
    assert target.weight.device.type == "cuda"


def _double_weight(module: nn.Linear) -> None:
    """An algorithm that reads no data, and doubles the weight."""
    with torch.no_grad():
        module.weight.mul_(2.0)


@pytest.mark.parametrize("data_free_first", [True, False], ids=["data-free-first", "data-first"])
def test_layerwise_optimize_runs_the_specs_on_one_layer_in_list_order(
    two_linear: TwoLinear, data_free_first: bool
) -> None:
    # GIVEN an algorithm on fc1 that reads no data, and one that reads the original inputs of fc1.
    # The two steps give a different result in the other order.
    model = two_linear.eval()
    reference = copy.deepcopy(model)
    calibration = [torch.randn(2, 8) for _ in range(3)]
    double = make_algorithm(fn=_double_weight, module=[model.fc1], flows=[])
    step = make_algorithm(fn=sgd_step, module=[model.fc1], flows=[InputActivations("original")])
    first, second = (double, step) if data_free_first else (step, double)

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, first | second, sample_args=(calibration[0],))

    # THEN fc1 is the result of the two steps run eagerly, in group order, and fc2 is unchanged
    for algorithm in (first, second):
        if algorithm is double:
            _double_weight(reference.fc1)
        else:
            # pyrefly: ignore[bad-argument-type]
            sgd_step(reference.fc1, [((batch,), {}) for batch in calibration])
    torch.testing.assert_close(model.fc1.weight, reference.fc1.weight)
    torch.testing.assert_close(model.fc2.weight, reference.fc2.weight)


def test_layerwise_optimize_runs_specs_that_read_no_data_on_one_layer(
    two_linear: TwoLinear,
) -> None:
    # GIVEN two algorithms on fc1 that read no data
    model = two_linear.eval()
    initial = model.fc1.weight.detach().clone()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    algorithm = make_algorithm(fn=_double_weight, module=[model.fc1], flows=[])

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, algorithm | algorithm, sample_args=(calibration[0],))

    # THEN both ran
    torch.testing.assert_close(model.fc1.weight, 4 * initial)


@pytest.mark.parametrize("chunk_size", [None, 2], ids=["whole", "chunked"])
def test_layerwise_optimize_gives_each_spec_on_one_layer_the_result_of_its_flowop(
    two_linear: TwoLinear, chunk_size: int | None
) -> None:
    # GIVEN two algorithms on fc1 that read an op over the original outputs of fc1, and the first
    # algorithm changes the weight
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
    first, second = (
        make_algorithm(fn=fn, module=[model.fc1], flows=[op]) for fn in (record_then_double, record)
    )

    # WHEN the model is optimized
    ff.layerwise_optimize(
        model,
        calibration,
        first | second,
        sample_args=(calibration[0],),
        config=ff.OrchestrationConfig(chunk_size=chunk_size),
    )

    # THEN both algorithms received the result of the op on the weights from before the change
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
    # GIVEN two algorithms on fc1 that read the gradient of the original outputs of fc1, and change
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
    algorithm = make_algorithm(fn=record_then_double, module=[model.fc1], flows=[gradient])

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, algorithm | algorithm, sample_args=(calibration[0],))

    # THEN both algorithms received the gradient on the original weights
    assert len(received) == 2
    for gradients in received:
        torch.testing.assert_close(gradients, expected)


def test_layerwise_optimize_runs_specs_on_an_equal_span_on_one_subgraph(
    two_linear: TwoLinear,
) -> None:
    # GIVEN two algorithms on the same Span
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    seen: list[tuple[str, nn.Module]] = []

    span = Span(start=model.fc1, end=model.act)

    def record(name: str, module: nn.Module, bundle: ActivationBundle) -> None:
        del bundle
        seen.append((name, module))

    first, second = (
        make_algorithm(fn=functools.partial(record, name), module=span, flows=make_flows())
        for name in ("first", "second")
    )

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, first | second, sample_args=(calibration[0],))

    # THEN both algorithms ran in group order, on one subgraph
    assert [name for name, _ in seen] == ["first", "second"]
    assert seen[0][1] is seen[1][1]


def test_layerwise_optimize_rejects_specs_that_share_part_of_a_region(
    two_linear: TwoLinear,
) -> None:
    # GIVEN an algorithm on a Span over fc1 and act, and an algorithm on fc1 only
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]

    region = Span(start=model.fc1, end=model.act)
    span = make_algorithm(fn=sgd_step, module=region, flows=make_flows())
    fc1 = make_algorithm(fn=sgd_step, module=[model.fc1], flows=make_flows())

    # WHEN we optimize
    # THEN it is refused, because the order of the two algorithms on fc1 is not clear
    with pytest.raises(ValueError, match="equal, disjoint or nested regions"):
        ff.layerwise_optimize(model, calibration, span | fc1, sample_args=(calibration[0],))


def _linears(module: nn.Module) -> list[nn.Linear]:
    """Return the linears in `module`. In the models of these tests, this is the graph order."""
    return [child for child in module.modules() if isinstance(child, nn.Linear)]


def _targets_in(layer: nn.Module, target: str) -> list[nn.Module]:
    return [layer] if target == "layer" else list(_linears(layer))


_GROUP_ORDERS = [("linears", "layer"), ("layer", "linears"), ("linears", "layer", "linears")]


@pytest.mark.parametrize("order", _GROUP_ORDERS, ids=["-".join(order) for order in _GROUP_ORDERS])
def test_layerwise_optimize_runs_a_layer_and_its_linears_in_group_order(
    two_layer_model: TwoLayerModel, order: tuple[str, ...]
) -> None:
    # GIVEN algorithms on every linear and on every decoder layer, in a group order
    model = two_layer_model.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    seen: list[nn.Module] = []

    def record(module: nn.Module) -> None:
        seen.append(module)

    modules = {"linears": nn.Linear, "layer": DecoderLayer}
    algorithms = [make_algorithm(fn=record, module=modules[target], flows=[]) for target in order]
    group = functools.reduce(operator.or_, algorithms)

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, group, sample_args=(calibration[0],))

    # THEN in each layer, the algorithms run in group order. The layers run one after the
    # other. Each algorithm runs on the linears in graph order.
    assert seen == [
        module
        for layer in (model.layer_0, model.layer_1)
        for target in order
        for module in _targets_in(layer, target)
    ]


@pytest.mark.parametrize("wrappers_first", [True, False], ids=["wrappers-first", "linears-first"])
def test_layerwise_optimize_runs_a_module_and_its_only_linear_in_group_order(
    wrappers_first: bool,
) -> None:
    # GIVEN an algorithm on a module whose only leaf is a linear, and one on that linear.
    # Both regions have the same leaves.
    model = nn.Sequential(nn.Sequential(nn.Linear(8, 8)), nn.Sequential(nn.Linear(8, 8))).eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    seen: list[nn.Module] = []

    def record(module: nn.Module) -> None:
        seen.append(module)

    wrappers = make_algorithm(fn=record, module=list(model), flows=[])
    linears = make_algorithm(fn=record, module=nn.Linear, flows=[])
    group = wrappers | linears if wrappers_first else linears | wrappers

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, group, sample_args=(calibration[0],))

    # THEN each linear gets its own module, in group order with its wrapper
    pairs = [(wrapper, next(wrapper.children())) for wrapper in model]
    assert seen == [module for pair in pairs for module in (pair if wrappers_first else pair[::-1])]


def _shift_weight(module: nn.Linear) -> None:
    with torch.no_grad():
        module.weight.add_(0.1)


def _inputs_of(model: nn.Module, name: str, calibration: list[torch.Tensor]) -> ActivationBundle:
    """Return the inputs of the module `name` when `model` runs on `calibration`."""
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    handle = model.get_submodule(name).register_forward_pre_hook(
        lambda _, args: inputs.append((args, {}))
    )
    with torch.no_grad():
        for batch in calibration:
            model(batch)
    handle.remove()
    return inputs  # pyrefly: ignore[bad-return]


@pytest.mark.parametrize("order", _GROUP_ORDERS, ids=["-".join(order) for order in _GROUP_ORDERS])
@pytest.mark.parametrize("generator", ["original", "quantized"])
def test_layerwise_optimize_gives_a_layer_and_its_linears_their_inputs_in_group_order(
    two_layer_model: TwoLayerModel, generator: str, order: tuple[str, ...]
) -> None:
    # GIVEN an SGD step on each linear and on each decoder layer, in a group order
    model = two_layer_model.eval()
    original = copy.deepcopy(model)
    reference = copy.deepcopy(model)
    calibration = [torch.randn(2, 8) for _ in range(3)]
    modules = {"linears": nn.Linear, "layer": DecoderLayer}
    flows = [InputActivations(generator)]
    algorithms = [
        make_algorithm(fn=sgd_step, module=modules[target], flows=flows) for target in order
    ]

    # WHEN we optimize
    ff.layerwise_optimize(
        model,
        calibration,
        functools.reduce(operator.or_, algorithms),
        sample_args=(calibration[0],),
    )

    # THEN each weight is the same as when we run the steps one by one. The original inputs
    # show no change. The quantized inputs show all earlier changes.
    names = {module: name for name, module in reference.named_modules()}
    source = original if generator == "original" else reference
    for layer in (reference.layer_0, reference.layer_1):
        for target in order:
            for module in _targets_in(layer, target):
                sgd_step(module, _inputs_of(source, names[module], calibration))
    for parameter, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter, expected)


@pytest.mark.parametrize("shift_first", [True, False], ids=["linears-first", "layer-first"])
def test_layerwise_optimize_gives_a_layer_its_original_gradient_when_its_linears_change(
    two_layer_model: TwoLayerModel, shift_first: bool
) -> None:
    # GIVEN an algorithm that changes each linear, and an algorithm on the first decoder layer
    # that reads the gradient of its original output
    model = two_layer_model.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    expected = []
    for batch in calibration:
        hidden = model.layer_0(batch).detach().requires_grad_()
        model.layer_1(hidden).pow(2).sum().backward()
        assert hidden.grad is not None
        expected.append(hidden.grad)
    model.zero_grad()
    received: list[torch.Tensor] = []

    def record(module: nn.Module, gradient: ActivationBundle) -> None:
        del module
        received.extend(g for (g,), _ in gradient)

    shift = make_algorithm(fn=_shift_weight, module=nn.Linear, flows=[])
    gradient = Gradient(_squared_outputs, outputs=ModelOutputs("original"))
    read = make_algorithm(fn=record, module=[model.layer_0], flows=[gradient])
    group = shift | read if shift_first else read | shift

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, group, sample_args=(calibration[0],))

    # THEN the layer gets the gradient for the weights from before all changes
    torch.testing.assert_close(received, expected)


@pytest.mark.parametrize("shift_first", [True, False], ids=["linears-first", "layer-first"])
@pytest.mark.parametrize("chunk_size", [None, 1])
def test_layerwise_optimize_gives_a_layer_its_original_flowop_when_its_linears_change(
    two_layer_model: TwoLayerModel, chunk_size: int | None, shift_first: bool
) -> None:
    # GIVEN an algorithm that changes each linear, and an algorithm on the first decoder layer
    # that reads an op on its original output
    model = two_layer_model.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    with torch.no_grad():
        expected = sum(model.layer_0(batch).sum() for batch in calibration)
    received: list[torch.Tensor] = []

    def record(module: nn.Module, total: torch.Tensor) -> None:
        del module
        received.append(total)

    shift = make_algorithm(fn=_shift_weight, module=nn.Linear, flows=[])
    op = FlowOp(_total, combine=operator.add, activations=OutputActivations("original"))
    read = make_algorithm(fn=record, module=[model.layer_0], flows=[op])
    group = shift | read if shift_first else read | shift

    # WHEN we optimize
    ff.layerwise_optimize(
        model,
        calibration,
        group,
        sample_args=(calibration[0],),
        config=ff.OrchestrationConfig(chunk_size=chunk_size),
    )

    # THEN the layer gets the op result for the weights from before all changes
    (total,) = received
    torch.testing.assert_close(total, expected)


@pytest.mark.parametrize("shift_first", [True, False], ids=["linears-first", "layer-first"])
def test_layerwise_optimize_gives_a_layer_its_output_after_the_earlier_changes_to_its_linears(
    two_layer_model: TwoLayerModel, shift_first: bool
) -> None:
    # GIVEN an algorithm that shifts every linear, and an algorithm that reads the quantized
    # output of the first decoder layer
    model = two_layer_model.eval()
    reference = copy.deepcopy(model)
    calibration = [torch.randn(2, 8) for _ in range(3)]
    outputs: list[torch.Tensor] = []

    def record(module: nn.Module, bundle: ActivationBundle) -> None:
        del module
        outputs.extend(output for (output,), _ in bundle)

    shift = make_algorithm(fn=_shift_weight, module=nn.Linear, flows=[])
    read = make_algorithm(fn=record, module=[model.layer_0], flows=[OutputActivations("quantized")])
    group = shift | read if shift_first else read | shift

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, group, sample_args=(calibration[0],))

    # THEN the output includes the change to the linears only if that change runs first
    if shift_first:
        for linear in _linears(reference.layer_0):
            _shift_weight(linear)
    with torch.no_grad():
        expected = [reference.layer_0(batch) for batch in calibration]
    torch.testing.assert_close(outputs, expected)


def test_layerwise_optimize_with_span_region(two_linear: TwoLinear) -> None:
    # GIVEN a model and a Span covering fc1 through act
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(4)]
    initial_w1 = model.fc1.weight.data.clone()
    initial_w2 = model.fc2.weight.data.clone()

    span = Span(start=model.fc1, end=model.act)

    algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.1), module=span, flows=make_flows()
    )

    # WHEN we optimize with a Span region
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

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

    algorithm = make_algorithm(
        fn=functools.partial(sgd_step, lr=0.1), module=span, flows=make_flows()
    )

    # WHEN we optimize spanning the whole graph
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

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

    algorithm = make_algorithm(fn=spy, module=[model.fc1], flows=make_flows())

    # WHEN we optimize
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN the fn received fc1's parameters by identity and the correct batch count
    assert id(model.fc1.weight) in received["param_ids"]  # pyrefly: ignore[not-iterable]
    assert id(model.fc1.bias) in received["param_ids"]  # pyrefly: ignore[not-iterable]
    assert id(model.fc2.weight) not in received["param_ids"]  # pyrefly: ignore[not-iterable]
    assert len(received["batches"]) == len(calibration)  # pyrefly: ignore[bad-argument-type]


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

    algorithm = make_algorithm(
        fn=record,
        module=[model.fc1, model.fc2],
        flows=[FlowOp(_total, combine=operator.add, activations=InputActivations("original"))],
    )
    cpu = torch.device("cpu")
    offloading = Offload(compute=cpu, weights=cpu, activations=cpu) if offload else None

    # WHEN the model is optimized
    ff.layerwise_optimize(
        model,
        calibration,
        algorithm,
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

    algorithm = make_algorithm(
        fn=record,
        module=[model.fc],
        flows=[FlowOp(_total, combine=operator.add, activations=InputActivations("original"))],
    )

    # WHEN the model is optimized
    ff.layerwise_optimize(
        model,
        calibration,
        algorithm,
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
    algorithm = make_algorithm(
        fn=lambda module, total: None,
        module=[model.fc1],
        flows=[FlowOp(_total, combine=operator.add, activations=InputActivations("original"))],
    )

    # WHEN it is optimized in chunks
    # THEN it raises a TypeError
    with pytest.raises(TypeError, match="Cannot chunk one tensor"):
        ff.layerwise_optimize(
            model,
            data,
            algorithm,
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
        algorithm = make_algorithm(fn=record, module=regions, flows=[objective])
        ff.layerwise_optimize(
            model, calibration, algorithm, sample_args=(calibration[0],), config=config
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
    algorithm = make_algorithm(fn=record, module=[target], flows=[objective])

    # WHEN we checkpoint every layer
    ff.layerwise_optimize(
        model,
        calibration,
        algorithm,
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

    algorithm = make_algorithm(record, [model.fc2], [InputActivations(flow)])
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))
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
    ff.layerwise_optimize(model, calibration, ff.algorithms.yaqa(), sample_args=(calibration[0],))

    # THEN YAQA read the logits from the object and rounded the weight of each layer
    after = [model.fc1.weight, model.fc2.weight]
    assert all(not torch.equal(new, old) for new, old in zip(after, before))


def test_layerwise_optimize_gives_the_algorithm_inputs_without_autograd_history(
    two_linear: TwoLinear,
) -> None:
    # GIVEN an algorithm on fc2 that records the grad mode and the inputs it gets
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    grad_modes: list[bool] = []
    inputs: list[torch.Tensor] = []

    def record(_module: nn.Module, bundle: ActivationBundle) -> None:
        grad_modes.append(torch.is_grad_enabled())
        inputs.extend(args[0] for args, _ in bundle)

    algorithm = make_algorithm(record, [model.fc2], make_flows())

    # WHEN layerwise_optimize runs while the caller enables gradients
    with torch.enable_grad():
        ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN the algorithm runs without gradients, on inputs that fc1 did not link to autograd
    assert grad_modes == [False]
    assert len(inputs) == len(calibration)
    assert all(tensor.grad_fn is None for tensor in inputs)


_TOTALS: dict[nn.Module, tuple[torch.Tensor, torch.Tensor]] = {}  # `_record_totals` records here.


@ff.orchestration.algorithm(
    where=ff.orchestration.target(nn.Linear),
    inputs=ff.orchestration.data(
        FlowOp(_total, combine=operator.add, activations=InputActivations("original"))
    ),
    outputs=ff.orchestration.data(
        FlowOp(_total, combine=operator.add, activations=OutputActivations("original"))
    ),
)
def _record_totals(outputs: torch.Tensor, where: nn.Module, inputs: torch.Tensor) -> None:
    _TOTALS[where] = (inputs, outputs)


def test_layerwise_optimize_gives_each_data_parameter_its_flow_by_name(
    two_linear: TwoLinear,
) -> None:
    # GIVEN an algorithm with the data before the target, a target that is not `module`, and
    # two data flows in another order than the parameters
    model = two_linear.eval()
    calibration = [torch.randn(2, 8) for _ in range(3)]
    _TOTALS.clear()

    # WHEN we optimize with the algorithm
    ff.layerwise_optimize(model, calibration, _record_totals(), sample_args=(calibration[0],))

    # THEN each layer got its module, the total of its inputs, and the total of its outputs
    hidden = [model.act(model.fc1(batch)) for batch in calibration]
    outputs = [model.fc2(batch) for batch in hidden]
    expected = {
        model.fc1: (calibration, [model.fc1(batch) for batch in calibration]),
        model.fc2: (hidden, outputs),
    }
    assert _TOTALS.keys() == expected.keys()
    for module, (inputs, layer_outputs) in expected.items():
        torch.testing.assert_close(_TOTALS[module][0], sum(batch.sum() for batch in inputs))
        torch.testing.assert_close(_TOTALS[module][1], sum(batch.sum() for batch in layer_outputs))


def _quantized_causal_lm_like() -> CausalLMLike:
    """A `CausalLMLike` with quantized linear layers and calibrated 3-bit weight quantizers."""
    torch.manual_seed(0)
    model = CausalLMLike().eval()
    for index in range(len(model.model.layers)):
        layer = model.get_submodule(f"model.layers.{index}")
        layer.fc = ff.quantize_model(layer.get_submodule("fc"))
    ff.find_quantizers(model, "**/[quantizer:parameter/weight]").initialize(
        ff.nn.LinearQuantizer, num_bits=3
    )
    with torch.no_grad(), ff.strict_quantization(False):
        with ff.estimate_ranges(model, ff.range_setting.smoothed_minmax):
            model(torch.randn(4, 8))
    return model


@pytest.mark.slow
@pytest.mark.parametrize(
    "algorithm",
    [ff.algorithms.gptq(), ff.algorithms.adaround(num_iterations=2)],
    ids=["gptq", "adaround"],
)
def test_layerwise_optimize_runs_an_algorithm_when_the_caller_enables_gradients(
    algorithm: ff.Algorithm,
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


@pytest.mark.slow
@pytest.mark.parametrize(
    "algorithm",
    [
        ff.algorithms.gptq(),
        ff.algorithms.adaround(num_iterations=2),
        ff.algorithms.adascale(num_iterations=2),
        ff.algorithms.adascale_hessian(num_iterations=2),
    ],
    ids=["gptq", "adaround", "adascale", "adascale_hessian"],
)
def test_layerwise_optimize_runs_a_library_algorithm_with_its_default_orchestration(
    algorithm: ff.Algorithm,
) -> None:
    # GIVEN a quantized model with the structure of a Hugging Face causal language model
    model = _quantized_causal_lm_like()
    calibration = [torch.randn(2, 8) for _ in range(2)]
    names = [f"model.layers.{index}.fc.weight" for index in range(len(model.model.layers))]
    before = [model.get_parameter(name).detach().clone() for name in names]

    # WHEN we optimize with the default target and flows of the algorithm
    ff.layerwise_optimize(model, calibration, algorithm, sample_args=(calibration[0],))

    # THEN the algorithm found and changed the weight of each layer
    after = [model.get_parameter(name) for name in names]
    assert all(not torch.equal(new, old) for new, old in zip(after, before, strict=True))
