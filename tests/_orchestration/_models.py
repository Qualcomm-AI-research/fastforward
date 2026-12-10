# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Shared model definitions for the orchestration test suite.

Every `torch.nn.Module` used by the orchestration tests lives here rather than in
the individual test files, so that models can be reused and fused. Fixtures that
wrap these models live in `conftest.py`.

Groups below:
  * Graph-module / instruction-engine models (built via `to_graph_module()`).
  * Small helper modules (constants, tuple outputs, no-input generators, probes).
  * Tracer-shape probes (exercise specific `torch.export` / FX behaviours).
  * Llama-shaped "toy" family (mirrors HuggingFace naming so mpath patterns match).
  * Quantized models with quantizers that a container module calls.
"""

import dataclasses

from typing import Any, NamedTuple, override

import torch

from fastforward._orchestration.graph_module import GraphModule
from fastforward.nn import QuantizedModule, QuantizerStub
from fastforward.nn import functional as FF


class Add(torch.nn.Module):
    """Placeholder due to lack of torch.nn.Add()."""

    @override
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Add two tensors together and return the result."""
        return x + y

    def to_graph_module(self) -> GraphModule:
        """Transform 'Add' to a GraphModule."""
        graph = GraphModule()
        x = graph.add_input("x")
        y = graph.add_input("y")
        output = graph.add_node("add", self, [x, y])
        graph.add_output(output)
        return graph


class Residual(torch.nn.Module):
    """Simple residual forward pass."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(5, 5)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass of Residual."""
        h = self.linear(x)
        h = torch.nn.ReLU()(h)
        return x + h

    def to_graph_module(self) -> GraphModule:
        """Transform 'Residual' to a GraphModule."""
        graph = GraphModule()
        input = graph.add_input("input")
        linear = graph.add_node("linear", self.linear, [input])
        relu = graph.add_node("relu", torch.nn.ReLU(), [linear])
        (add,) = graph.add_subgraph("add", Add().to_graph_module(), [input, relu])
        graph.add_output(add)
        return graph


class Model(torch.nn.Module):
    """Simple Module class with two residual blocks for demonstrative purposes."""

    def __init__(self) -> None:
        super().__init__()
        self.residual_1 = Residual()
        self.residual_2 = Residual()

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass of Model."""
        h = self.residual_1(x)
        h = self.residual_2(h)
        return torch.nn.Sigmoid()(h)

    def to_graph_module(self) -> GraphModule:
        """Transform 'Model' to a GraphModule."""
        graph = GraphModule()
        input = graph.add_input("input")
        (residual_1,) = graph.add_subgraph("residual_1", self.residual_1.to_graph_module(), [input])
        (residual_2,) = graph.add_subgraph(
            "residual_2", self.residual_2.to_graph_module(), [residual_1]
        )
        sigmoid = graph.add_node("sigmoid", torch.nn.Sigmoid(), [residual_2])
        graph.add_output(sigmoid)
        return graph


class MultiOutputModel(torch.nn.Module):
    """Model with multiple outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = torch.nn.Linear(5, 3)
        self.linear2 = torch.nn.Linear(5, 2)

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning two outputs."""
        out1 = torch.nn.ReLU()(self.linear1(x))
        out2 = torch.nn.Sigmoid()(self.linear2(x))
        return out1, out2

    def to_graph_module(self) -> GraphModule:
        """Convert to GraphModule with multiple outputs."""
        graph = GraphModule()
        input = graph.add_input("input")
        linear1_out = graph.add_node("linear1", self.linear1, args=[input])
        relu_out = graph.add_node("relu", torch.nn.ReLU(), args=[linear1_out])
        linear2_out = graph.add_node("linear2", self.linear2, args=[input])
        sigmoid_out = graph.add_node("sigmoid", torch.nn.Sigmoid(), args=[linear2_out])
        graph.add_output(relu_out, sigmoid_out)
        return graph


class CatModel(torch.nn.Module):
    """Passes a list of tensors to torch.cat, forcing a synthesized container node."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the projected input with the raw input along the last dim."""
        return torch.cat([self.fc(x), x], dim=-1)


class TwoLinear(torch.nn.Module):
    """Minimal traceable model with two independently-targetable Linear leaves."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(8, 8)
        self.act = torch.nn.SiLU()
        self.fc2 = torch.nn.Linear(8, 4)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc2(act(fc1(x)))."""
        return self.fc2(self.act(self.fc1(x)))  # type: ignore[no-any-return]


class TinyModel(torch.nn.Module):
    """Two Linear leaves plus a Conv2d; used for target resolution."""

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = torch.nn.Linear(4, 4)
        self.linear2 = torch.nn.Linear(4, 4)
        self.conv = torch.nn.Conv2d(3, 3, 1)


class ConstReturn(torch.nn.Module):
    """A model that returns only a constant value."""

    @override
    def forward(self, _: Any, c: Any) -> Any:
        """Return the constant `c`, ignoring the first argument."""
        return c


class ConstReturnKwargs(torch.nn.Module):
    """A model that returns only a keyword argument."""

    @override
    def forward(self, _: Any, const_kwarg: Any = None) -> Any:
        """Return the `const_kwarg` keyword argument, ignoring the first argument."""
        return const_kwarg


class AddConstant(torch.nn.Module):
    """Adds a (constant) second argument to its input."""

    @override
    def forward(self, x: torch.Tensor, const: int) -> torch.Tensor:
        """Return x + const."""
        return x + const


class ReturnTuple(torch.nn.Module):
    """Returns a 2-tuple `(x, x * 2)` to exercise tuple outputs / AttributeRef."""

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x, x * 2)."""
        return x, x * 2


class RNGTensor(torch.nn.Module):
    """Generate a tensor from no inputs (exercises zero-input nodes)."""

    @override
    def forward(self) -> torch.Tensor:
        """Return a fresh random tensor."""
        return torch.randn(5)


class SmallAttn(torch.nn.Module):
    """Tiny self-attention block (q/k/v/out projections + SDPA)."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(dim, dim, bias=False)
        self.k_proj = torch.nn.Linear(dim, dim, bias=False)
        self.v_proj = torch.nn.Linear(dim, dim, bias=False)
        self.out_proj = torch.nn.Linear(dim, dim, bias=False)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Compute scaled dot-product attention over q/k/v projections."""
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out_proj(attn)

    def to_graph_module(self) -> GraphModule:
        """Transform 'SmallAttn' to a GraphModule."""
        graph = GraphModule()
        inp = graph.add_input("x")
        q = graph.add_node("q_proj", self.q_proj, [inp])
        k = graph.add_node("k_proj", self.k_proj, [inp])
        v = graph.add_node("v_proj", self.v_proj, [inp])
        attn = graph.add_node("sdpa", torch.nn.functional.scaled_dot_product_attention, [q, k, v])
        out = graph.add_node("out_proj", self.out_proj, [attn])
        graph.add_output(out)
        return graph


class SmallMLP(torch.nn.Module):
    """Tiny two-layer MLP with a ReLU activation."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.up = torch.nn.Linear(dim, dim, bias=False)
        self.down = torch.nn.Linear(dim, dim, bias=False)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass: down(relu(up(x)))."""
        return self.down(torch.nn.functional.relu(self.up(x)))

    def to_graph_module(self) -> GraphModule:
        """Transform 'SmallMLP' to a GraphModule."""
        graph = GraphModule()
        inp = graph.add_input("x")
        up = graph.add_node("up", self.up, [inp])
        act = graph.add_node("act", torch.nn.functional.relu, [up])
        down = graph.add_node("down", self.down, [act])
        graph.add_output(down)
        return graph


class DecoderLayer(torch.nn.Module):
    """Transformer-shaped decoder layer wrapping an attention and an MLP fold."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.attn = SmallAttn(dim)
        self.mlp = SmallMLP(dim)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass: mlp(attn(x))."""
        return self.mlp(self.attn(x))

    def to_graph_module(self) -> GraphModule:
        """Transform 'DecoderLayer' to a GraphModule."""
        graph = GraphModule()
        inp = graph.add_input("x")
        (attn_out,) = graph.add_subgraph(
            "attn", self.attn.to_graph_module(), [inp], original_module=self.attn
        )
        (mlp_out,) = graph.add_subgraph(
            "mlp", self.mlp.to_graph_module(), [attn_out], original_module=self.mlp
        )
        graph.add_output(mlp_out)
        return graph


class TwoLayerModel(torch.nn.Module):
    """Two stacked decoder layers; exercises nested-fold resolution reduction."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.layer_0 = DecoderLayer(dim)
        self.layer_1 = DecoderLayer(dim)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass: layer_1(layer_0(x))."""
        return self.layer_1(self.layer_0(x))

    def to_graph_module(self) -> GraphModule:
        """Transform 'TwoLayerModel' to a GraphModule."""
        graph = GraphModule()
        inp = graph.add_input("x")
        (layer_0_out,) = graph.add_subgraph(
            "layer_0", self.layer_0.to_graph_module(), [inp], original_module=self.layer_0
        )
        (layer_1_out,) = graph.add_subgraph(
            "layer_1",
            self.layer_1.to_graph_module(),
            [layer_0_out],
            original_module=self.layer_1,
        )
        graph.add_output(layer_1_out)
        return graph


class ResidualDecoderLayer(torch.nn.Module):
    """Decoder layer with a residual around the attention and around the MLP.

    A residual makes a node read both its predecessor and the value before it, so
    the number of paths from the input to the output doubles per block. A scheduler
    that reasons over paths instead of over nodes therefore becomes exponential on
    this shape, while `DecoderLayer` keeps one path and hides the difference.
    """

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.attn = SmallAttn(dim)
        self.mlp = SmallMLP(dim)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass: h = x + attn(x); h + mlp(h)."""
        hidden = x + self.attn(x)
        return hidden + self.mlp(hidden)

    def to_graph_module(self) -> GraphModule:
        """Transform 'ResidualDecoderLayer' to a GraphModule."""
        graph = GraphModule()
        inp = graph.add_input("x")
        (attn_out,) = graph.add_subgraph(
            "attn", self.attn.to_graph_module(), [inp], original_module=self.attn
        )
        hidden = graph.add_node("attn_add", Add(), [inp, attn_out])
        (mlp_out,) = graph.add_subgraph(
            "mlp", self.mlp.to_graph_module(), [hidden], original_module=self.mlp
        )
        out = graph.add_node("mlp_add", Add(), [hidden, mlp_out])
        graph.add_output(out)
        return graph


class ResidualStack(torch.nn.Module):
    """A stack of `depth` residual decoder layers, named `layer_0`, `layer_1`, ...."""

    def __init__(self, depth: int = 4, dim: int = 8) -> None:
        super().__init__()
        # `blocks` keeps the concrete type that `to_graph_module` needs; `ModuleList`
        # registers the same objects so that `named_modules` finds them.
        self.blocks: list[ResidualDecoderLayer] = [ResidualDecoderLayer(dim) for _ in range(depth)]
        self.layers = torch.nn.ModuleList(self.blocks)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass through every layer in turn."""
        out: Any = x
        for block in self.blocks:
            out = block(out)
        return out

    def to_graph_module(self) -> GraphModule:
        """Transform 'ResidualStack' to a GraphModule."""
        graph = GraphModule()
        first, *rest = self.blocks
        (ref,) = graph.add_subgraph(
            "layer_0", first.to_graph_module(), [graph.add_input("x")], original_module=first
        )
        for index, block in enumerate(rest, start=1):
            (ref,) = graph.add_subgraph(
                f"layer_{index}", block.to_graph_module(), [ref], original_module=block
            )
        graph.add_output(ref)
        return graph


class DualOutLayer(torch.nn.Module):
    """Layer with two output leaves consumed independently downstream."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.left = torch.nn.Linear(dim, dim, bias=False)
        self.right = torch.nn.Linear(dim, dim, bias=False)

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (left(x), right(x))."""
        return self.left(x), self.right(x)

    def to_graph_module(self) -> GraphModule:
        """Transform 'DualOutLayer' to a GraphModule."""
        graph = GraphModule()
        inp = graph.add_input("x")
        left = graph.add_node("left", self.left, [inp])
        right = graph.add_node("right", self.right, [inp])
        graph.add_output(left, right)
        return graph


class DualOutModel(torch.nn.Module):
    """Wraps a multi-output fold so we can test coarse rewiring of tuple outputs."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.layer = DualOutLayer(dim)
        self.combine = torch.nn.Linear(dim, dim, bias=False)

    @override
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass: combine(a + b) where (a, b) = layer(x)."""
        a, b = self.layer(x)
        return self.combine(a + b)

    def to_graph_module(self) -> GraphModule:
        """Transform 'DualOutModel' to a GraphModule."""
        graph = GraphModule()
        inp = graph.add_input("x")
        a, b = graph.add_subgraph(
            "layer", self.layer.to_graph_module(), [inp], original_module=self.layer
        )
        merged = graph.add_node("merge", torch.add, [a, b])
        out = graph.add_node("combine", self.combine, [merged])
        graph.add_output(out)
        return graph


class TinyMLP(torch.nn.Module):
    """Three-leaf MLP (fc1 / act / fc2); the canonical tracer happy-path model."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(8, 16)
        self.act = torch.nn.SiLU()
        self.fc2 = torch.nn.Linear(16, 4)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc2(act(fc1(x)))."""
        y: torch.Tensor = self.fc2(self.act(self.fc1(x)))
        return y


class TupleOut(torch.nn.Module):
    """Returns a tuple to exercise output_unflatten."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        """Return a 1-tuple wrapping fc(x)."""
        return (self.fc(x),)


class MultiAxisIndex(torch.nn.Module):
    """Exercises unflatten-arg for tuple/None/slice indexing."""

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Index with a multi-axis None/slice key."""
        return x[None, :, None]


class WithBuffer(torch.nn.Module):
    """Module with a registered buffer accessed during forward."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scale", torch.tensor([2.0]))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply the input by the registered buffer."""
        assert isinstance(self.scale, torch.Tensor)
        return x * self.scale


class KwargForward(torch.nn.Module):
    """Exercises l_kw_*_ unmangling."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, *, scale: torch.Tensor) -> torch.Tensor:
        """Forward pass with a keyword-only `scale`: fc(x) * scale."""
        y: torch.Tensor = self.fc(x) * scale
        return y


class DictLayer(torch.nn.Module):
    """Layer with a keyword mask that returns a dict, so its output has an unknown structure."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, *, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass: {"hidden": fc(x) * mask, "skip": x}."""
        return {"hidden": self.fc(x) * mask, "skip": x}


class DictLayerStack(torch.nn.Module):
    """Two `DictLayer`s where the second reads one item of the dict of the first."""

    def __init__(self) -> None:
        super().__init__()
        self.first = DictLayer()
        self.second = DictLayer()

    @override
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward pass: second(first(x)["hidden"]) + first(x)["skip"]."""
        out = self.first(x, mask=mask)
        y: torch.Tensor = self.second(out["hidden"], mask=mask)["hidden"] + out["skip"]
        return y


class TensorPair(NamedTuple):
    """Typed input whose fields must survive the arguments of a module call."""

    x: torch.Tensor
    y: torch.Tensor


class PairLayer(torch.nn.Module):
    """Wrapper that reads namedtuple fields."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, pair: TensorPair) -> torch.Tensor:
        """Forward pass: fc(pair.x) + pair.y."""
        result: torch.Tensor = self.fc(pair.x) + pair.y
        return result


class PairLayerModel(torch.nn.Module):
    """Pass a typed container to a wrapper."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = PairLayer()

    @override
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Forward pass: pack the tensors into a `TensorPair` for the wrapper."""
        result: torch.Tensor = self.layer(TensorPair(x, y))
        return result


@dataclasses.dataclass
class HiddenState:
    """Typed output registered as a `pytree` dataclass, with key paths."""

    hidden: torch.Tensor


torch.export.register_dataclass(HiddenState, serialized_type_name="tests.HiddenState")


class HiddenStateLayer(torch.nn.Module):
    """Preserved wrapper that returns a `HiddenState`."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> HiddenState:
        """Forward pass: HiddenState(fc(x) * mask)."""
        return HiddenState(self.fc(x) * mask)


class HiddenStateModel(torch.nn.Module):
    """Read the field of a typed output, like `LlamaForCausalLM` reads `LlamaModel`."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = HiddenStateLayer()
        self.head = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward pass: head(layer(x, mask).hidden)."""
        result: torch.Tensor = self.head(self.layer(x, mask).hidden)
        return result


@dataclasses.dataclass
class LogitsOutput:
    """Typed output that holds the logits, like the output of `LlamaForCausalLM`."""

    logits: torch.Tensor


torch.export.register_dataclass(LogitsOutput, serialized_type_name="tests.LogitsOutput")


class LogitsOutputModel(torch.nn.Module):
    """Return the logits of two linear layers in a `LogitsOutput`."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.fc2 = torch.nn.Linear(8, 4)

    @override
    def forward(self, x: torch.Tensor) -> LogitsOutput:
        """Forward pass: LogitsOutput(fc2(relu(fc1(x))))."""
        return LogitsOutput(self.fc2(torch.relu(self.fc1(x))))


class LinearLayer(torch.nn.Module):
    """One linear layer and a ReLU."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(8, 8)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: relu(fc(x))."""
        return torch.relu(self.fc(x))


class LayerStack(torch.nn.Module):
    """Two `LinearLayer`s, one after the other."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([LinearLayer(), LinearLayer()])

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: each layer in order."""
        for layer in self.layers:
            x = layer(x)
        return x


class CausalLMLike(torch.nn.Module):
    """Layers at `model/layers/*`, like a Hugging Face causal language model."""

    def __init__(self) -> None:
        super().__init__()
        self.model = LayerStack()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: model(x)."""
        result: torch.Tensor = self.model(x)
        return result


class KeylessState:
    """Typed output registered with `pytree` but without key paths, like `ModelOutput`."""

    def __init__(self, hidden: torch.Tensor, residual: torch.Tensor) -> None:
        self.hidden = hidden
        self.residual = residual


torch.utils._pytree.register_pytree_node(
    KeylessState,
    lambda state: ([state.hidden, state.residual], None),
    lambda leaves, _: KeylessState(*leaves),
    serialized_type_name="tests.KeylessState",
)


class KeylessStateLayer(torch.nn.Module):
    """Wrapper that returns a `KeylessState`."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> KeylessState:
        """Forward pass: KeylessState(fc(x) * mask, fc(x))."""
        hidden = self.fc(x)
        return KeylessState(hidden * mask, hidden)


class KeylessStateModel(torch.nn.Module):
    """Read the field of a typed output without key paths, like `LlamaForCausalLM` does."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = KeylessStateLayer()
        self.head = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward pass: head(state.hidden + state.residual), with state = layer(x, mask)."""
        state = self.layer(x, mask)
        result: torch.Tensor = self.head(state.hidden + state.residual)
        return result


class IndexedLayer(torch.nn.Module):
    """Preserved wrapper that reads a dict with integer keys."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, inputs: dict[int, torch.Tensor]) -> torch.Tensor:
        """Forward pass: fc(inputs[0]) * inputs[1]."""
        result: torch.Tensor = self.fc(inputs[0]) * inputs[1]
        return result


class IndexedLayerModel(torch.nn.Module):
    """Pass a dict with integer keys, which cannot be keyword arguments, to a wrapper."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = IndexedLayer()

    @override
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Forward pass: layer({0: x, 1: y})."""
        result: torch.Tensor = self.layer({0: x, 1: y})
        return result


class NestedMLP(torch.nn.Module):
    """Two-level nesting to exercise add_subgraph scoping."""

    def __init__(self) -> None:
        super().__init__()
        self.block = TinyMLP()
        self.head = torch.nn.Linear(4, 2)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: head(block(x))."""
        return self.head(self.block(x))  # type: ignore[no-any-return]


class MixedOps(torch.nn.Module):
    """Mix of nn.Module calls, tensor ops (transpose, mul), and a buffer access.

    Used to verify that the tracer assigns the correct Op kind per node:
    nn.Module calls become Op.torch_module (callable is the Module), tensor
    ops become Op.call_function (callable is an aten op, not a Module), buffer
    reads become Op.get_attr (callable is a closure).
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(8, 8)
        self.act = torch.nn.SiLU()
        self.register_buffer("scale", torch.tensor(2.0))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass mixing module calls, transposes, and a buffer read."""
        z = self.fc(x)
        z = self.act(z)
        # transpose twice keeps shapes valid while emitting two call_function nodes
        y = torch.transpose(z, -1, -2)
        out = torch.transpose(y, -1, -2)
        assert isinstance(self.scale, torch.Tensor)
        return out * self.scale


class NestedWithTensorOps(torch.nn.Module):
    """Nests `MixedOps` so tensor ops live inside an inlined subgraph.

    `add_subgraph` used to drop the `op` field of inlined nodes, so an aten op
    nested inside `block` would surface in the parent graph as Op.torch_module
    with an OpOverload as its target. This model pins that contract.
    """

    def __init__(self) -> None:
        super().__init__()
        self.block = MixedOps()  # contains fc + act + transpose + mul + buffer

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass delegating entirely to the nested block."""
        return self.block(x)  # type: ignore[no-any-return]


class DeviceCastModel(torch.nn.Module):
    """Follows the input's runtime device via `.float().to(x.device)`.

    torch.export bakes `x.device` as a cpu literal; ff.trace strips it. Used to
    verify the device-agnostic cast handling.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply by a buffer cast to the input's runtime device."""
        assert isinstance(self.inv_freq, torch.Tensor)
        return x * self.inv_freq.float().to(x.device)


class DeviceDtypeCastModel(torch.nn.Module):
    """Follows the input's runtime device via `.to(x.device, x.dtype)`.

    torch.export bakes the device of `x` as a positional arg of `aten.to.device`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float16))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply by a buffer cast to the dtype and device of the input."""
        assert isinstance(self.inv_freq, torch.Tensor)
        return x * self.inv_freq.to(x.device, x.dtype)


class OffloadedFactoryModel(torch.nn.Module):
    """Makes a tensor with `torch.full` on the device of `x`, after it reads CPU tensors.

    The second input and the buffer can stay on CPU, as with offloading, while `x` is on cuda.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float16))

    @override
    def forward(
        self, x: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `x` plus ones, and the positions times the frequencies on their own device."""
        assert isinstance(self.inv_freq, torch.Tensor)
        freqs = positions.float() * self.inv_freq.float()
        ones = torch.full(x.shape, 1.0, dtype=x.dtype, device=x.device)
        return x + ones, freqs


class IntInputRotary(torch.nn.Module):
    """Rotary-like fold that takes only a length and makes its tensor on the buffer device."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4))
        self.proj = torch.nn.Linear(4, 4)

    @override
    def forward(self, length: int) -> torch.Tensor:
        """Project a tensor of ones times the frequencies, with `length` rows."""
        assert isinstance(self.inv_freq, torch.Tensor)
        ones = torch.full((length, 4), 1.0, dtype=torch.float32, device=self.inv_freq.device)
        return self.proj(ones * self.inv_freq)  # type: ignore[no-any-return]


class IntInputRotaryModel(torch.nn.Module):
    """Adds an `IntInputRotary` of the length of the input to a linear layer."""

    def __init__(self) -> None:
        super().__init__()
        self.rotary = IntInputRotary()
        self.linear = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the rotary output for the rows of `x` to the linear output."""
        return self.linear(x) + self.rotary(x.shape[0])  # type: ignore[no-any-return]


class ExplicitDeviceModel(torch.nn.Module):
    """Makes a tensor on the CPU by name, so its device does not follow the input."""

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the positions of the last dimension, made on the CPU, to `x`."""
        return x + torch.arange(x.shape[-1], device="cpu")


class SecondInputCastModel(torch.nn.Module):
    """Casts its second input to its own device, which can differ from the first input."""

    @override
    def forward(self, x: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `x` doubled, and `p` cast to float64 on the device of `p`."""
        return x * 2, p.to(dtype=torch.float64, device=p.device)


class CpuFirstInputFactoryModel(torch.nn.Module):
    """Makes a tensor on the device of its second input, after a CPU first input."""

    @override
    def forward(
        self, positions: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `x` plus ones on the device of `x`, and `positions` doubled."""
        ones = torch.full(x.shape, 1.0, dtype=x.dtype, device=x.device)
        return x + ones, positions * 2


class DeviceSpecOnes(torch.nn.Module):
    """Makes a tensor of ones from a `(shape, device)` pair."""

    @override
    def forward(self, spec: tuple[tuple[int, ...], torch.device]) -> torch.Tensor:
        """Return ones of the shape and on the device of `spec`."""
        shape, device = spec
        return torch.ones(shape, device=device)


class DeviceSpecModel(torch.nn.Module):
    """Gives the device of its input, inside a tuple, to a child module."""

    def __init__(self) -> None:
        super().__init__()
        self.ones = DeviceSpecOnes()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply `x` by ones that the child makes on the device of `x`."""
        return x * self.ones(((2, 4), x.device))  # type: ignore[no-any-return]


class NoTensorInputModel(torch.nn.Module):
    """Takes only an int, so no input names the device of the run."""

    @override
    def forward(self, n: int) -> torch.Tensor:
        """Return the first `n` even numbers."""
        return torch.arange(n) * 2


class MetadataArgRotary(torch.nn.Module):
    """Rotary embedding that reads its first input for the dtype only.

    The exported graph only reads the dtype of the input. Used to verify that `trace` still
    calls this module with all its inputs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4))

    @override
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """Return the cosine of the positions times the frequencies, in the dtype of `x`."""
        assert isinstance(self.inv_freq, torch.Tensor)
        return (position_ids.float()[..., None] * self.inv_freq).cos().to(x.dtype)


class RotaryScaled(torch.nn.Module):
    """Linear layer on the input scaled by a `MetadataArgRotary`."""

    def __init__(self) -> None:
        super().__init__()
        self.rotary = MetadataArgRotary()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """Scale `x` by the rotary embedding and apply the linear layer."""
        return self.fc(x * self.rotary(x, position_ids))  # type: ignore[no-any-return]


class ToyAttention(torch.nn.Module):
    """Llama-named attention block (q/k/v/o_proj) with a stand-in forward."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(dim, dim)
        self.k_proj = torch.nn.Linear(dim, dim)
        self.v_proj = torch.nn.Linear(dim, dim)
        self.o_proj = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: o_proj(q_proj(x) + k_proj(x) + v_proj(x))."""
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))  # type: ignore[no-any-return]


class ToyMLP(torch.nn.Module):
    """Llama-named MLP block (gate/up/down_proj) with a stand-in forward."""

    def __init__(self, dim: int, ff_mult: int = 2) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(dim, dim * ff_mult)
        self.up_proj = torch.nn.Linear(dim, dim * ff_mult)
        self.down_proj = torch.nn.Linear(dim * ff_mult, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: down_proj(gate_proj(x) * up_proj(x))."""
        return self.down_proj(self.gate_proj(x) * self.up_proj(x))  # type: ignore[no-any-return]


class ToyDecoderLayer(torch.nn.Module):
    """Llama-named decoder layer (self_attn + mlp) with residual adds."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = ToyAttention(dim)
        self.mlp = ToyMLP(dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections around attn and mlp."""
        x = x + self.self_attn(x)
        x = x + self.mlp(x)
        return x


class ToyLlama(torch.nn.Module):
    """Llama-shaped stack of decoder layers behind an nn.ModuleList."""

    def __init__(self, dim: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([ToyDecoderLayer(dim) for _ in range(n_layers)])

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: run the input through each decoder layer in order."""
        for layer in self.layers:
            x = layer(x)
        return x


class CastingBlock(torch.nn.Module):
    """Block that casts a parameter mid-forward, between two child module calls.

    `torch.export` emits a side-effect-only guard next to the cast. The guard carries no
    `nn_module_stack`, so it lands in root scope and cuts this block's node range in two.
    Used to verify that `trace` removes the guard before `unflatten`, so the block stays
    one non-leaf call site.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, dim)
        self.fc2 = torch.nn.Linear(dim, dim)
        self.scale = torch.nn.Parameter(torch.ones(dim))

    @override
    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """Forward pass with a dtype cast between the two linear layers."""
        h = self.fc1(x)
        h = h + (self.scale + temb.float())
        return self.fc2(h)  # type: ignore[no-any-return]


class CastingBlockStack(torch.nn.Module):
    """Wan-shaped stack: an `nn.ModuleList` of blocks that each cast mid-forward."""

    def __init__(self, dim: int = 8, n_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([CastingBlock(dim) for _ in range(n_blocks)])

    @override
    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """Forward pass: run the input through each block in order."""
        for block in self.blocks:
            x = block(x, temb)
        return x


class InPlaceRotary(torch.nn.Module):
    """Writes the even and odd lanes of a fresh buffer in place, as a rotary embedding does.

    `torch.export` keeps `torch.empty_like` and the in-place writes. No data edge links the
    writes to the later read of the buffer, so a dataflow schedule can read it too early.
    """

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc_in = torch.nn.Linear(dim, dim)
        self.fc_out = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate the pairs of the projected input and project the result."""
        h = self.fc_in(x)
        x1, x2 = h.unflatten(-1, (-1, 2)).unbind(-1)
        out = torch.empty_like(h)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return self.fc_out(out.type_as(h))  # type: ignore[no-any-return]


class InPlaceReadBetweenWrites(torch.nn.Module):
    """Reads a half-written buffer with a tensor op, then writes the other half."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc_in = torch.nn.Linear(dim, dim)
        self.fc_out = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Write the first half, sum it into the second half, and project the buffer."""
        h = self.fc_in(x)
        half = h.shape[-1] // 2
        buffer = torch.zeros_like(h)
        buffer[..., :half] = h[..., :half]
        buffer[..., half:] = h[..., half:] * buffer.sum()
        return self.fc_out(buffer)  # type: ignore[no-any-return]


class ModuleReadsBetweenWrites(torch.nn.Module):
    """Passes a half-written buffer to a child module, then writes the other half."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc_in = torch.nn.Linear(dim, dim)
        self.fc_mid = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Write the first half, project the buffer, then write the second half."""
        h = self.fc_in(x)
        half = h.shape[-1] // 2
        buffer = torch.zeros_like(h)
        buffer[..., :half] = h[..., :half]
        mid = self.fc_mid(buffer)
        buffer[..., half:] = h[..., half:]
        return mid + buffer  # type: ignore[no-any-return]


class ModuleReadsSnapshot(torch.nn.Module):
    """Passes an independent clone of a buffer to a child module, then writes the buffer."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Snapshot the buffer, project the snapshot, then write the buffer in place."""
        buffer = x.clone()
        snapshot = buffer.clone()
        y = self.fc(snapshot)
        buffer.add_(1)
        return y + buffer  # type: ignore[no-any-return]


class BufferCounter(torch.nn.Module):
    """Updates a registered buffer in place during forward."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim)
        self.register_buffer("count", torch.zeros(1))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Increment the counter and scale the projection by it."""
        assert isinstance(self.count, torch.Tensor)
        self.count.add_(1)
        return self.fc(x) * self.count  # type: ignore[no-any-return]


class TiedHead(torch.nn.Module):
    """Embedding whose weight is tied to the output head, as in many language models."""

    def __init__(self, vocab: int = 10, dim: int = 4) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.fc = torch.nn.Linear(dim, dim)
        self.head = torch.nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.emb.weight

    @override
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Forward pass: head(fc(emb(ids))), with head and emb sharing one weight."""
        return self.head(self.fc(self.emb(ids)))  # type: ignore[no-any-return]


class TiedBranches(torch.nn.Module):
    """Two parallel layers that share one weight, so neither is downstream of the other."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.left = torch.nn.Linear(dim, dim)
        self.right = torch.nn.Linear(dim, dim)
        self.right.weight = self.left.weight
        self.out = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: out(left(x) + right(x)), with left and right sharing one weight."""
        return self.out(self.left(x) + self.right(x))  # type: ignore[no-any-return]


class TiedMatmul(torch.nn.Module):
    """Embedding whose weight the forward pass reads again as a plain tensor."""

    def __init__(self, vocab: int = 10, dim: int = 4) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.fc = torch.nn.Linear(dim, dim)

    @override
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc(emb(ids)) @ emb.weight.T."""
        return self.fc(self.emb(ids)) @ self.emb.weight.T  # type: ignore[no-any-return]


class NoGradLeaf(torch.nn.Module):
    """Leaf that runs its op without autograd, like the rotary embedding of HuggingFace."""

    @override
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: sin(x), without autograd."""
        return x.sin()


class NoAutocastLeaf(torch.nn.Module):
    """Leaf that turns off autocast for its op."""

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: cos(x), without autocast."""
        with torch.autocast("cpu", enabled=False):
            return x.cos()


class NoGradInFold(torch.nn.Module):
    """Runs an op of its own forward without autograd, between two linear layers."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 4)
        self.fc2 = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc2(fc1(x) * 2), with the scale outside autograd."""
        h = self.fc1(x)
        with torch.no_grad():
            h = h * 2
        return self.fc2(h)  # type: ignore[no-any-return]


class AddsInPlace(torch.nn.Module):
    """Leaf that adds `x` to `buffer` in place."""

    @override
    def forward(self, x: torch.Tensor, buffer: torch.Tensor) -> torch.Tensor:
        """Forward pass: buffer += x, then 2 * x."""
        buffer.add_(x)
        return x * 2


class ReadsAfterInPlaceCall(torch.nn.Module):
    """Reads a tensor after its child writes the tensor in place."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)
        self.child = AddsInPlace()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: buffer = fc(x); child(x, buffer) + buffer."""
        buffer: torch.Tensor = self.fc(x).clone()
        out: torch.Tensor = self.child(x, buffer)
        return out + buffer


class ScalesChildWeightInPlace(torch.nn.Module):
    """Scales the weight of its linear layer in place, then calls the layer."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc.weight *= 0.5, then fc(x)."""
        self.fc.weight.mul_(0.5)
        return self.fc(x)  # type: ignore[no-any-return]


class ScalesByTensorAttribute(torch.nn.Module):
    """Scales the output of its linear layer by a plain tensor attribute."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)
        self.scale = torch.ones(4)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc(x) * scale."""
        out: torch.Tensor = self.fc(x) * self.scale
        return out


class CastsToFloat(torch.nn.Module):
    """Leaf that casts its input to float32, like the RMSNorm of a HuggingFace model.

    The cast of a float32 input returns the input itself.
    """

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: 2 * x as float32."""
        return x.to(torch.float32) * 2


class ReadsAfterCastingCall(torch.nn.Module):
    """Reads a tensor after its child casts the tensor to its own dtype."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)
        self.child = CastsToFloat()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: residual = fc(x); child(residual) + residual."""
        residual: torch.Tensor = self.fc(x)
        out: torch.Tensor = self.child(residual)
        return out + residual


class CastsWeightLinear(torch.nn.Linear):
    """Linear that casts its weight to the dtype of its input, like a mixed-precision layer.

    The cast of a float32 weight for a float32 input returns the weight itself.
    """

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Multiply input by the transposed weight cast to its dtype."""
        return input @ self.weight.to(input.dtype).T


class SumsWeightOfLinear(torch.nn.Module):
    """Fold that adds the weight sum of its linear child to the output of the child."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4, bias=False)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc(x) + sum(fc.weight)."""
        out: torch.Tensor = self.fc(x)
        return out + self.fc.weight.sum()


class ReadsWeightAfterCastingCall(torch.nn.Module):
    """Reads the weight of its child after the child casts the weight to its own dtype.

    The model reads the weight itself, and a later fold reads it through a tied linear.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lin = CastsWeightLinear(4, 4, bias=False)
        self.tied = SumsWeightOfLinear()
        self.tied.fc.weight = self.lin.weight

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: tied(lin(x)) + sum(lin.weight)."""
        out: torch.Tensor = self.tied(self.lin(x))
        return out + self.lin.weight.sum()


class SharedChildLayer(torch.nn.Module):
    """Layer that calls a module that it gets as an argument."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    @override
    def forward(self, x: torch.Tensor, shared: torch.nn.Module) -> torch.Tensor:
        """Forward pass: shared(fc(x))."""
        out: torch.Tensor = shared(self.fc(x))
        return out


class SharedChild(torch.nn.Module):
    """Passes one of its modules to each layer, like the rotary embedding of a HuggingFace model."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = ScaledLeaf()
        self.layers = torch.nn.ModuleList([SharedChildLayer(), SharedChildLayer()])

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x = layer(x, shared) for each layer."""
        for layer in self.layers:
            x = layer(x, self.shared)
        return x


class Calls(torch.nn.Module):
    """Calls `child` once per entry of `calls`, each time on the output of the call before.

    Each entry holds the keyword arguments of one call. A keyword argument that is callable is
    applied to the input of the call, so that a call can pass a tensor such as `y=torch.sin`.
    """

    def __init__(self, child: torch.nn.Module, *calls: dict[str, Any]) -> None:
        super().__init__()
        self.child = child
        self.calls = calls

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x = child(x, **call) for each call."""
        for call in self.calls:
            kwargs = {name: value(x) if callable(value) else value for name, value in call.items()}
            x = self.child(x, **kwargs)
        return x


class SumOfCalls(torch.nn.Module):
    """Calls `child` on two inputs, which can have different shapes."""

    def __init__(self, child: torch.nn.Module) -> None:
        super().__init__()
        self.child = child

    @override
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Forward pass: child(a).sum() + child(b).sum()."""
        return self.child(a).sum() + self.child(b).sum()  # type: ignore[no-any-return]


class ScaledLeaf(torch.nn.Module):
    """Leaf with a weight and non-tensor arguments that have defaults."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(dim))

    @override
    def forward(self, x: torch.Tensor, scale: float = 1.0, negate: bool = False) -> torch.Tensor:
        """Forward pass: x * weight * scale, negated if `negate`."""
        out = x * self.weight * scale
        return -out if negate else out


class PairBlock(torch.nn.Module):
    """Block with a child and two inputs."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim)

    @override
    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: float = 1.0,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: fc(x * scale + y), multiplied by `mask` if given."""
        out = self.fc(x * scale + y)
        return out if mask is None else out * mask  # type: ignore[no-any-return]


class InPlacePairBlock(torch.nn.Module):
    """Block with two inputs that writes the halves of a fresh buffer in place."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor, y: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """Forward pass: fc of a buffer with the first half of `x` and the scaled second half of `y`."""
        half = x.shape[-1] // 2
        buffer = torch.empty_like(x)
        buffer[..., :half] = x[..., :half]
        buffer[..., half:] = y[..., half:] * scale
        return self.fc(buffer)  # type: ignore[no-any-return]


class PairOuter(torch.nn.Module):
    """Wrapper with one input that calls its `PairBlock` `n_calls` times, each with a new scale.

    With `same_inputs`, the block gets `x` twice. Otherwise it gets `x` and `sin(x)`.
    """

    def __init__(self, n_calls: int, same_inputs: bool, dim: int = 4) -> None:
        super().__init__()
        self.block = PairBlock(dim)
        self.n_calls = n_calls
        self.same_inputs = same_inputs

    @override
    def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """Forward pass: x = block(x, x or sin(x), scale * (call + 1)) for each call."""
        for call in range(self.n_calls):
            y = x if self.same_inputs else x.sin()
            x = self.block(x, y, scale=scale * (call + 1))
        return x


class ResidualTwoLinear(torch.nn.Module):
    """Two linear layers with a residual add between them."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, dim)
        self.fc2 = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc2(fc1(x) + x)."""
        return self.fc2(self.fc1(x) + x)  # type: ignore[no-any-return]


class QuantizedResidualTwoLinear(QuantizedModule, ResidualTwoLinear):
    """`ResidualTwoLinear` that quantizes the residual add in its own forward pass.

    The residual quantizer is owned and called by the container, not by a linear layer.
    """

    @override
    def __init_quantization__(self) -> None:
        super().__init_quantization__()
        self.residual_quantizer = QuantizerStub(output_quantizer=True)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = FF.add(self.fc1(x), x, output_quantizer=self.residual_quantizer)
        return self.fc2(residual)  # type: ignore[no-any-return]


class ModeAndShapeBranches(torch.nn.Module):
    """Takes a different branch in train mode and for a batch of more than two rows."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: fc(x), doubled in train mode, negated for more than two rows."""
        y: torch.Tensor = self.fc(x)
        if self.training:
            y = y * 2
        if x.shape[0] > 2:
            y = -y
        return y
