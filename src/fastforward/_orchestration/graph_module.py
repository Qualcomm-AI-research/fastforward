# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import itertools
import uuid

from collections.abc import Collection, Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Hashable,
    Iterator,
    Sequence,
    TypeAlias,
    override,
)

import torch

if TYPE_CHECKING:
    from fastforward._orchestration.data_flow import FlowInput, FlowOp, Gradient
    from fastforward._orchestration.instruction_engine import InstructionEngine
    from fastforward._orchestration.scheduler import FlowPlan


# Attribute names and item keys that lead from a value to a part of it.
AttributePath: TypeAlias = tuple[str | int, ...]


@dataclasses.dataclass(frozen=True)
class _BaseRef:
    """Base class for all references - provides attribute access."""

    def __getattr__(self, key: str) -> AttributeRef:
        return AttributeRef(reference=self, attribute=key)

    def __getitem__(self, key: int | str) -> AttributeRef:
        return AttributeRef(reference=self, attribute=key)

    def unwrap_ref(self) -> _BaseRef:
        """Extract the base NodeRef or InputRef."""
        return self

    def unwrap_path(self) -> tuple[_BaseRef, AttributePath]:
        """Split the ref into its base ref and the path from the base to the part it names."""
        return self, ()


@dataclasses.dataclass(frozen=True)
class NamedRef(_BaseRef):
    """Reference with both an `id` and a `name` for identification."""

    id: uuid.UUID = dataclasses.field(repr=False)
    name: str = dataclasses.field(hash=False, compare=False)


@dataclasses.dataclass(frozen=True)
class NodeRef(NamedRef):
    """Reference to a node inside a GraphModule.

    Args:
        name: Fully-qualified name inside the GraphModule
    """

    def __repr__(self) -> str:
        return f"NodeRef({self.name})"


@dataclasses.dataclass(frozen=True)
class InputRef(NamedRef):
    """Reference to a GraphModule input.

    Args:
        name: Input name of the current GraphModule
    """

    def __repr__(self) -> str:
        return f"InputRef({self.name})"


@dataclasses.dataclass(frozen=True)
class Const(_BaseRef):
    """Literal argument for a node.

    Args:
        value: Any compile-time value we want to hold constant.
    """

    value: Any = dataclasses.field(compare=False, hash=False)
    id: uuid.UUID = dataclasses.field(default_factory=uuid.uuid4, repr=False)

    def __repr__(self) -> str:
        return f"Const({self.value})"


@dataclasses.dataclass(frozen=True)
class AttributeRef(_BaseRef):
    """Reference to an item / attribute of another `Node`.

    If an output of an nn.Module is a tuple, an `AttributeRef` can refer to these with indexing (e.g. output[0]).
    If an output is instead some structured (data)class, then an `AttributeRef` can refer to
    values inside of this class (e.g. output.attention_weights).

    Args:
        reference: The base reference this attribute is attached to
        attribute: The attribute or index being accessed.
    """

    reference: _BaseRef
    attribute: str | int

    @override
    def unwrap_ref(self) -> _BaseRef:
        """Recursively unwrap the base NodeRef, InputRef, or Const."""
        if isinstance(self.reference, AttributeRef):
            return self.reference.unwrap_ref()
        return self.reference

    @override
    def unwrap_path(self) -> tuple[_BaseRef, AttributePath]:
        """Split the ref into its base ref and the path from the base to the part it names."""
        base, path = self.reference.unwrap_path()
        return base, (*path, self.attribute)


@dataclasses.dataclass(frozen=True)
class GradientRef(_BaseRef):
    """Reference to the value of a gradient flow at a node output or graph input.

    Args:
        reference: The node or graph input whose value the gradient is taken at.
        gradient: The gradient flow, whose objective the gradient is taken of.
    """

    reference: NodeRef | InputRef
    gradient: Gradient

    def __repr__(self) -> str:
        return f"GradientRef({self.reference!r})"


@dataclasses.dataclass(frozen=True)
class LossGradRef(_BaseRef):
    """Reference to the gradient of the loss with respect to one graph output.

    Args:
        gradient: The gradient flow whose loss is differentiated.
        name: The name that the objective reads the model outputs under.
        position: The position of the graph output.
    """

    gradient: Gradient
    name: str
    position: int

    def __repr__(self) -> str:
        return f"LossGradRef({self.name}, {self.position})"


@dataclasses.dataclass(frozen=True)
class VJPRef(_BaseRef):
    """Reference to the gradients that one node sends to its arguments, keyed by argument.

    Args:
        reference: The node that the gradient runs back through.
        gradient: The gradient flow, whose objective the gradient is taken of.
    """

    reference: NodeRef
    gradient: Gradient

    def __repr__(self) -> str:
        return f"VJPRef({self.reference!r})"


@dataclasses.dataclass(frozen=True)
class FlowOpRef(_BaseRef):
    """Reference to the result of a `FlowOp`. Regions that read equal data share it.

    Args:
        op: The op that produces the result.
        inputs: The plan of each input of `op`, in the order of `op.inputs`.
        settings: The settings that `op.from_module` read from the module of the region, as
            `(name, value)` pairs sorted by name.
    """

    op: FlowOp
    inputs: tuple[FlowPlan, ...]
    settings: tuple[tuple[str, Hashable], ...] = ()

    def __repr__(self) -> str:
        name = getattr(self.op.fn, "__name__", type(self.op.fn).__name__)
        reads = [ref for plan in self.inputs for ref in plan.refs()]
        settings = f", {dict(self.settings)!r}" if self.settings else ""
        return f"FlowOpRef({name}, {reads!r}{settings})"


def remap_subgraph_reference(
    old_reference: _BaseRef,
    new_context: Mapping[str, _BaseRef],
    subgraph_nodes: dict[str, uuid.UUID],
    scope_name: str = "",
) -> _BaseRef:
    """Remap an old reference for the new context by scoping internal nodes and mapping external ones.

    When adding a GraphModule as subgraph or creating a new subgraph from nodes in an existing
    GraphModule, we need to distinguish between internal nodes (belonging to the subgraph, `subgraph_nodes`)
    and external nodes (existing outside of the subgraph). Internal nodes should be validated
    and prefixed with the new scope name (`name_prefix`). External nodes should be
    re-mapped to inputs via the `input_binding` dict.

    Args:
        old_reference: Reference to remap given the subgraph context.
        new_context: Mapping from external node/input names to new references.
        subgraph_nodes : Subgraph nodes with their IDs. Nodes in this dict stay
                         as NodeRefs; others become inputs.
        scope_name: Optional scope prefix to add to internal node names

    Returns:
        A new reference with updated names and IDs.
    """
    match old_reference:
        # NodeRef is an external input to the subgraph.
        case NodeRef(name=node_name) if node_name not in subgraph_nodes:
            return new_context[node_name]
        # NodeRef is an internal input in the subgraph.
        case NodeRef(id=ref_id, name=node_name):
            new_name = f"{scope_name}.{node_name}" if scope_name else node_name
            return NodeRef(ref_id, new_name)
        case AttributeRef(reference=ref, attribute=attr):
            if isinstance(base := ref.unwrap_ref(), (NodeRef, InputRef)):
                # Node/Input outside of subgraph that only requires attribute access
                # (e.g. we do not need to remap 'base' only 'base[attr]').
                # Here it is expected that 'base' is not present in context but 'base[attr]' is.
                lifted_key = f"{base.name}[{attr}]"
                is_external_node = isinstance(base, NodeRef) and base.name not in subgraph_nodes
                is_external_input = isinstance(base, InputRef)
                if (is_external_node or is_external_input) and lifted_key in new_context:
                    return new_context[lifted_key]

            # AttributeRef wraps another reference, so remap the wrapped reference.
            remapped_ref = remap_subgraph_reference(ref, new_context, subgraph_nodes, scope_name)
            return dataclasses.replace(old_reference, reference=remapped_ref)
        case InputRef(name=input_name):
            return new_context[input_name]
        case Const():
            return old_reference
        case _BaseRef:
            assert False, f"Unexpected reference type {type(old_reference)}"


class Op(enum.Enum):
    """Operation type for node dispatching.

    Each node has an optional module. this can be a function, a method, a torch module, or
    something that gets an attribute from another Node.
    """

    torch_module = enum.auto()
    call_function = enum.auto()
    call_method = enum.auto()
    get_attr = enum.auto()


@dataclasses.dataclass(frozen=True)
class Node:
    """Single operation in a static call graph.

    A Node declares its dependencies through symbolic references
    (`args`/`kwargs`) and its behavior through `op`:

    - `torch_module`: calls an nn.Module
    - `call_function`: calls a standalone function (e.g. F.scaled_dot_product_attention)
    - `call_method`: calls a method on a tensor
    - `get_attr`: retrieves a module attribute (e.g. a buffer)

    Nodes form a hierarchy via `parent`. A **leaf node** is an executable
    operation with no nested structure. A **fold** marks an enclosing region
    (e.g. an entire attention block) — its `target` is the original nn.Module,
    callable as a shortcut for the whole subtree. Leaves point to their
    enclosing fold via `parent`; folds themselves have no data-flow edges.
    A coarser resolution is obtained by leaving folds intact; a finer
    resolution is obtained by unfolding them into their children.

    A node may optionally carry a `delegate`: an optimization function with
    context managers that supply calibration data during quantization.

    Args:
        id: Unique identifier within the graph.
        name: Human-readable name within the graph (e.g. `"layer_0.attn.q_proj"`).
        target: The thing this node calls or accesses — an nn.Module, function,
            method, or attribute owner, depending on `op`.
        args: Positional dependencies as symbolic references (NodeRef, InputRef,
            or Const), resolved to actual values at execution time.
        op: Selects how `target` is invoked (see above).
        kwargs: Keyword dependencies, same reference types as `args`.
        parent: Enclosing fold, or None for top-level nodes.
    """

    id: uuid.UUID
    name: str
    target: torch.nn.Module | Callable[..., Any]
    args: Sequence[_BaseRef]
    op: Op = Op.torch_module
    kwargs: Mapping[str, _BaseRef] = dataclasses.field(default_factory=dict)
    parent: NodeRef | None = None


def _sanitize_inputs(
    input_names: Sequence[str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Project user-supplied inputs onto a graph's named-input contract.

    The engine binds values to inputs either positionally (in `input_names` order) or
    by keyword. Users often have data in a more natural shape — a single iterable
    yielding `dict`, `tuple`, or dataclass-like batches. This helper recognizes those
    shapes and rewrites them to per-input lists the engine already accepts. All other
    shapes (a tensor, parallel kwarg lists, declared-arity positional args) pass
    through unchanged.

    Recognized shape (single positional iterable, no kwargs):
      - element is a `Mapping` containing `input_names` as keys
      - element is a tuple/list of length `len(input_names)`
      - element exposes `input_names` as attributes (dataclass, namedtuple, ...)
    """
    if len(args) != 1 or kwargs:
        return args, kwargs

    (single,) = args
    if isinstance(single, torch.Tensor):
        return args, kwargs

    try:
        iterator = iter(single)
    except TypeError:
        return args, kwargs

    try:
        first = next(iterator)
    except StopIteration:
        return args, kwargs

    batches = [first, *iterator]
    names = tuple(input_names)

    if isinstance(first, Mapping) and all(name in first for name in names):
        return (), {name: [b[name] for b in batches] for name in names}

    if isinstance(first, (list, tuple)) and len(first) == len(names):
        return (), {name: [b[i] for b in batches] for i, name in enumerate(names)}

    if not isinstance(first, torch.Tensor) and all(hasattr(first, name) for name in names):
        return (), {name: [getattr(b, name) for b in batches] for name in names}

    # Iterable of values that don't match any known per-batch shape — leave as a
    # single positional arg so the engine treats it as N batches of one input.
    return (batches,), {}


class GraphModule(torch.nn.Module):
    """Multi-resolution static call graph over PyTorch modules.

    A GraphModule represents a model as an explicit DAG of Nodes at multiple
    resolutions. Folds represent coarser regions (e.g. a full transformer
    layer) that can be unfolded into their children (e.g. individual linear
    projections) for finer-grained execution.

    Take as an example a simplified transformer decoder layer with three
    resolutions::

        (1)  ┌──────────────── decoder_layer ────────────────┐
        (2)   ┌──── attn ──────────┐       ┌───── mlp ──────┐
        (3)    q → k → v → sdpa → o → norm → gate → up → down

    The first resolution is the coarsest: calling the decoder layer directly
    (`decoder_layer(x)`). The second traverses the direct children of
    decoder_layer: `mlp(norm(attn(x)))`. The third traverses every leaf node
    in the graph. These are all valid execution strategies for the same model.

    Resolutions can also be mixed — for instance, unfolding attn into its
    leaves while keeping mlp folded::

        (mix) q → k → v → sdpa → o → norm → mlp

    Runtime behavior (how a forward pass is actually executed) depends on how
    the user schedules instructions for the InstructionEngine. By default,
    no unfolding takes place, and the coarsest resolution is used (`decoder_layer(x)`).

    Example::

        graph = GraphModule()
        x = graph.add_input("x")

        # Leaf-level construction (resolution 3):
        q = graph.add_node("attn.q", nn.Linear(64, 64), [x])
        k = graph.add_node("attn.k", nn.Linear(64, 64), [x])
        v = graph.add_node("attn.v", nn.Linear(64, 64), [x])
        sdpa = graph.add_node("attn.sdpa", F.scaled_dot_product_attention, [q, k, v])
        graph.add_output(sdpa)

        # Or compose pre-built subgraphs (resolution 2):
        attn_out, = graph.add_subgraph("attn", attn_graph, [x], original_module=attn)

        # Executes like a normal nn.Module:
        assert torch.allclose(graph(input_tensor), attn(input_tensor))
    """

    def __init__(self) -> None:
        super().__init__()
        self._nodes: dict[uuid.UUID, Node] = {}
        self._node_refs: dict[uuid.UUID, NodeRef] = {}
        self._inputs: dict[str, InputRef] = dict()
        self._outputs: list[NodeRef | AttributeRef] = []
        self._fold_ids: set[uuid.UUID] = set()

        # Binding represents fold "args", in the order its forward() expects them.
        self._fold_bindings: dict[uuid.UUID, tuple[_BaseRef, ...]] = {}

        self._program: Any = None
        self._engine: InstructionEngine | None = None
        self._topo_order: list[NodeRef] | None = None
        self._readers: dict[uuid.UUID, list[tuple[NodeRef, int | str, _BaseRef]]] | None = None

    def _invalidate_caches(self) -> None:
        """Reset cached derived state after graph mutation."""
        self._engine = None
        self._topo_order = None
        self._readers = None

    @property
    def topo_order(self) -> list[NodeRef]:
        """Topologically sorted leaf nodes, cached until the graph is mutated."""
        if self._topo_order is None:
            self._topo_order = topological_sort(self)
        return self._topo_order

    @property
    def input_names(self) -> list[str]:
        """The list of graph input names in definition order."""
        return list(self._inputs.keys())

    def node_inputs(self, node_ref: NodeRef) -> Iterator[NodeRef]:
        """Return nodes that are inputs to `node_ref`.

        Args:
            node_ref: Node reference to get inputs for. This must be a valid node in the graph.

        Returns:
            Iterator yielding NodeRef objects for each input node.
        """
        node = self._nodes[node_ref.id]
        seen: set[uuid.UUID] = set()
        for arg in (*node.args, *node.kwargs.values()):
            if isinstance(arg_base := arg.unwrap_ref(), NodeRef):
                if arg_base.id not in seen:
                    seen.add(arg_base.id)
                    yield arg_base

    def readers(
        self, ref: NodeRef | InputRef, folds: Collection[NodeRef] = ()
    ) -> list[tuple[NodeRef, int | str, _BaseRef]]:
        """Return each argument of a node that reads `ref`, cached until the graph is mutated.

        An entry `(node, argument, read)` means that `node` receives `read` as its
        positional argument `argument: int`, or its keyword argument `argument: str`.
        `read` is `ref` itself or a part of it: for `y = layer(h[0], mask=m)`, `h` gets
        `(layer, 0, h[0])` and `m` gets `(layer, "mask", m)`.

        By default a fold is not a reader: the leaves inside it read the same values. Each
        fold in `folds` that does not enclose `ref` is a reader in place of its leaves,
        through the arguments of the call of its original module.

        Without the index, every `node_outputs` call scans the whole graph, so a
        forward closure over `n` nodes costs O(n^2). Building it once costs one scan.

        Args:
            ref: The value to return the readers of.
            folds: The folds to read at fold resolution. No two of them nest.

        Raises:
            ValueError: If a leaf inside one of `folds` reads `ref`, but no argument of the
                fold does.
        """
        if self._readers is None:
            readers: dict[uuid.UUID, list[tuple[NodeRef, int | str, _BaseRef]]] = {}
            for node_id, node in self._nodes.items():
                if node_id in self._fold_ids:
                    continue
                arguments: dict[int | str, _BaseRef] = dict(enumerate(node.args))
                arguments.update(node.kwargs)
                for argument, read in arguments.items():
                    if isinstance(base := read.unwrap_ref(), NodeRef | InputRef):
                        entry = (self._node_refs[node_id], argument, read)
                        readers.setdefault(base.id, []).append(entry)
            self._readers = readers
        leaf_readers = self._readers.get(ref.id, [])
        if not folds:
            return leaf_readers

        enclosing = set(self.node_parents(ref)) if isinstance(ref, NodeRef) else set()
        result: list[tuple[NodeRef, int | str, _BaseRef]] = []
        seen: set[NodeRef] = set()
        for reader, argument, read in leaf_readers:
            fold = next(
                (p for p in self.node_parents(reader) if p in folds and p not in enclosing), None
            )
            if fold is None:
                result.append((reader, argument, read))
                continue
            if fold in seen:
                continue
            seen.add(fold)
            node = self.node(fold)
            fold_arguments: dict[int | str, _BaseRef] = dict(enumerate(node.args))
            fold_arguments.update(node.kwargs)
            fold_reads = [
                (fold, fold_argument, fold_read)
                for fold_argument, fold_read in fold_arguments.items()
                if fold_read.unwrap_ref() == ref
            ]
            if not fold_reads:
                msg = f"{reader!r} inside fold {fold!r} reads {ref!r}, which is not an argument of the fold."
                raise ValueError(msg)
            result.extend(fold_reads)
        return result

    def node_outputs(self, node_ref: NodeRef) -> Iterator[NodeRef]:
        """Return nodes that use `node_ref` as input.

        Args:
            node_ref: Node reference to get outputs for. This must be a valid node in the graph.

        Returns:
            Iterator yielding NodeRef objects for each output node.
        """
        yield from dict.fromkeys(node for node, _, _ in self.readers(node_ref))

    def node_parents(self, node: NodeRef) -> list[NodeRef]:
        """Return all enclosing folds, immediate parent first."""
        parents: list[NodeRef] = []
        parent = self.node(node).parent
        while parent is not None:
            parents.append(parent)
            parent = self.node(parent).parent
        return parents

    def node_ref(self, module: torch.nn.Module) -> NodeRef:
        """Return the NodeRef for the given module instance.

        Args:
            module: The torch.nn.Module instance to find in the graph.

        Returns:
            NodeRef for the first node containing this module instance.

        Raises:
            ValueError: If the module is not found in the graph.

        Note:
            If the same module instance is added multiple times to the graph,
            this method will only return the first matching NodeRef.
        """
        for id, node in self._nodes.items():
            if node.target is module:
                return NodeRef(id=id, name=node.name)

        msg = f"Module {module} not found in Graphmodule."
        raise ValueError(msg)

    def leaf_nodes(self, node: NodeRef) -> set[NodeRef]:
        """Return the leaf (non-fold) nodes in `node`. For a leaf, this is `{node}`."""
        if node.id not in self._fold_ids:
            return {node}
        return {
            ref
            for nid, ref in self._node_refs.items()
            if nid not in self._fold_ids and node in self.node_parents(ref)
        }

    def fold_outputs(self, node: NodeRef) -> list[NodeRef]:
        """Return the leaf nodes in `node` whose output is read outside `node` or is a graph output.

        For a leaf, this is `[node]`.
        """
        if node.id not in self._fold_ids:
            return [node]
        fold_leaf_ids = {n.id for n in self.leaf_nodes(node)}
        internal = fold_leaf_ids | self._fold_ids
        output_ids = {
            r.unwrap_ref().id for r in self._outputs if isinstance(r.unwrap_ref(), NodeRef)
        }

        outputs: list[NodeRef] = []
        for nid in self._nodes:
            if nid not in fold_leaf_ids:
                continue
            leaf_ref = self._node_refs[nid]
            feeds_external = any(c.id not in internal for c in self.node_outputs(leaf_ref))
            is_graph_output = nid in output_ids
            if feeds_external or is_graph_output:
                outputs.append(leaf_ref)
        return outputs

    def node(self, node_ref: NodeRef) -> Node:
        """Return the Node for the given NodeRef.

        Args:
            node_ref: Reference to the node.

        Returns:
            The Node object.

        Raises:
            KeyError: If the node reference is not found in the graph.
        """
        return self._nodes[node_ref.id]

    def add_input(self, name: str) -> InputRef:
        """Add an input name to the graph."""
        if name in self._inputs:
            msg = f"Duplicate input name: {name}"
            raise ValueError(msg)
        ref = InputRef(uuid.uuid4(), name)
        self._inputs[name] = ref
        return ref

    def add_output(self, *nodes: NodeRef | AttributeRef) -> None:
        """Add a sequence of NodeRef / AttributeRef to the graph's output.

        A NodeRef is eligible if it is contained inside the GraphModule, an
        AttributeRef is eligible if it resolves to a NodeRef inside the GraphModule.

        Args:
            nodes: Sequence of NodeRef or AttributeRef to be added as outputs.
        """
        for node in nodes:
            match base_ref := node.unwrap_ref():
                case NodeRef(id=node_id, name=node_name):
                    if node_id not in self._nodes:
                        msg = f"Unknown node name: {node_name}"
                        raise ValueError(msg)

                    # Add the original node (not the resolved value) to the outputs.
                    self._outputs.append(node)

                case _:
                    msg = f"An AttributeRef has to resolve to a NodeRef for outputs, found {type(base_ref)}"
                    raise ValueError(msg)

    def add_node(
        self,
        name: str,
        target: torch.nn.Module | Callable[..., Any],
        args: Sequence[_BaseRef],
        kwargs: Mapping[str, _BaseRef] | None = None,
        *,
        op: Op = Op.torch_module,
        node_id: uuid.UUID | None = None,
        parent: NodeRef | None = None,
        held_modules: set[torch.nn.Module] | None = None,
    ) -> NodeRef:
        """Add a node to this 'GraphModule'.

        Creates a new Node wrapping the given target and adds it to the graph. The node
        can reference other nodes' outputs, external inputs, or constant values through
        its arguments.

        Args:
            name: Unique identifier of the node within its fold
            target: Callable to execute (nn.Module, function, method wrapper, etc.)
            args: Positional arguments (NodeRef/InputRef/Const)
            kwargs: Keyword arguments (NodeRef/InputRef/Const)
            op: Discriminator for the kind of callable. Defaults to Op.torch_module.
            node_id: Optional node ID. If not provided, a new one will be generated.
            parent: Optional fold that this node belongs to in the hierarchy.
            held_modules: The modules that this graph holds, so that a caller that adds many
                nodes collects them once. `add_node` adds each module that it registers. If not
                provided, `add_node` collects the modules of this graph.

        Returns:
            NodeRef: Reference to the created node

        Raises:
            ValueError: If node already exists in graph
        """
        node_id = node_id or uuid.uuid4()
        if node_id in self._nodes:
            msg = f"Duplicate node id: {node_id}"
            raise ValueError(msg)

        # Reset cached derived state since the graph will be altered.
        self._invalidate_caches()
        node = Node(node_id, name, target, args, op=op, kwargs=kwargs or {}, parent=parent)
        self._nodes[node_id] = node
        ref = NodeRef(node_id, name)
        self._node_refs[node_id] = ref

        # Each module has one name, so that each of its tensors has one `state_dict` key. A module
        # that several nodes run, e.g. one per call, keeps the name of its first node.
        held = held_modules
        if held is None:
            held = set(self.modules()) if isinstance(node.target, torch.nn.Module) else set()
        if isinstance(node.target, torch.nn.Module) and node.target not in held:
            *module_path, leaf_name = name.split(".")
            parent_module: torch.nn.Module = self
            for attr in module_path:
                if not hasattr(parent_module, attr):
                    parent_module.add_module(attr, torch.nn.Module())
                parent_module = getattr(parent_module, attr)
                held.add(parent_module)

            # Don't overwrite children of original modules registered as folds —
            # those belong to the user's model and must not be mutated.
            is_fold_original = any(
                parent_module is self._nodes[fid].target for fid in self._fold_ids
            )
            if not is_fold_original:
                # A module inside the new module keeps only its name in there. The search skips
                # the modules of the user, so that it does not change them.
                inside = set(node.target.modules())
                if not inside.isdisjoint(held):
                    for container in [self, *(m for m in held if type(m) is torch.nn.Module)]:
                        for child_name, child in list(container.named_children()):
                            if child in inside:
                                delattr(container, child_name)
                parent_module.add_module(leaf_name, node.target)
                held.update(inside)

        return ref

    def replace_all_uses_with(self, old: _BaseRef, new: _BaseRef) -> None:
        """Replace `old` with `new` in each argument of a node and in each fold binding.

        Args:
            old: The reference to replace. Only a direct argument is replaced, not a reference
                that wraps `old`.
            new: The reference that replaces `old`.
        """
        self._invalidate_caches()

        def replace(ref: _BaseRef) -> _BaseRef:
            return new if ref == old else ref

        for node_id, node in self._nodes.items():
            self._nodes[node_id] = dataclasses.replace(
                node,
                args=tuple(replace(arg) for arg in node.args),
                kwargs={key: replace(arg) for key, arg in node.kwargs.items()},
            )
        for fold_id, binding in self._fold_bindings.items():
            self._fold_bindings[fold_id] = tuple(replace(ref) for ref in binding)

    def add_subgraph(
        self,
        name: str,
        subgraph: GraphModule,
        args: Sequence[_BaseRef],
        kwargs: Mapping[str, _BaseRef] | None = None,
        *,
        original_module: torch.nn.Module | None = None,
    ) -> tuple[NodeRef | AttributeRef, ...]:
        """Inline a subgraph into this 'GraphModule' as a folded collection of nodes.

        When `original_module` is provided, a fold (parent) node is created that
        represents the original module in the hierarchy. Inlined leaves get their
        `parent` field set to this fold. The fold has no data-flow edges — it is
        a hierarchy marker only. Coarse execution of the fold is handled as a
        scheduler transform.

        Args:
            name: Fold name for the inlined subgraph
            subgraph: GraphModule to inline into this graph
            args: Positional arguments (NodeRef/InputRef/Const)
            kwargs: Keyword arguments (NodeRef/InputRef/Const). Kwargs are allowed but are
                    expected to be inputs to the subgraph.
            original_module: When provided, creates a fold holding the original
                nn.Module for coarse execution.

        Returns:
            A tuple of node references (NodeRef) to the output node(s) of the inlined sub-graph

        Raises:
            ValueError: If subgraph has no output nodes defined
            ValueError: If number of args and kwargs does not match subgraph's input count
            ValueError: If a keyword argument is not an input of the subgraph
            ValueError: If a keyword argument is already defined as an argument
        """
        if not subgraph._outputs:
            msg = "Subgraph has no output nodes defined"
            raise ValueError(msg)

        # Reset cached derived state since the graph will be altered.
        self._invalidate_caches()

        kwargs = kwargs or {}

        if len(args) + len(kwargs) != len(subgraph.input_names):
            msg = (
                f"Subgraph expects {len(subgraph.input_names)} inputs {subgraph.input_names}"
                f"got {len(args)} positional and {len(kwargs)} keyword args"
            )
            raise ValueError(msg)

        # Map old subgraph input names and kwargs -> new NodeRef
        input_binding = dict(zip(subgraph.input_names, args))

        for key, value in kwargs.items():
            if key not in subgraph.input_names:
                msg = f"Subgraph does not have input '{key}'"
                raise ValueError(msg)
            if key in input_binding:
                msg = f"Subgraph input has duplicate binding for '{key}'"
                raise ValueError(msg)
            input_binding[key] = value

        # Create the fold (parent) node — a hierarchy marker whose args/kwargs
        # mirror the original module's call convention for coarse execution.
        fold_ref: NodeRef | None = None
        if original_module is not None:
            fold_id = uuid.uuid4()
            fold_kwargs = {k: input_binding[k] for k in (kwargs or {})}
            fold_args = tuple(
                input_binding[n] for n in subgraph.input_names if n not in fold_kwargs
            )
            fold_node = Node(fold_id, name, original_module, args=fold_args, kwargs=fold_kwargs)
            self._nodes[fold_id] = fold_node
            fold_ref = NodeRef(fold_id, name)
            self._node_refs[fold_id] = fold_ref
            self._fold_ids.add(fold_id)
            self._fold_bindings[fold_id] = tuple(input_binding[n] for n in subgraph.input_names)

        remap_reference = functools.partial(
            remap_subgraph_reference,
            new_context=input_binding,
            subgraph_nodes={
                node_ref.name: node_ref.id for node_ref in subgraph._node_refs.values()
            },
            scope_name=name,
        )

        # Build a mapping from old subgraph fold refs to newly created (folded) refs.
        old_to_new_fold: dict[uuid.UUID, NodeRef] = {}

        # Process folds first so leaf nodes can reference them via parent.
        sorted_nodes = sorted(
            subgraph._nodes.values(),
            key=lambda n: 0 if n.id in subgraph._fold_ids else 1,
        )

        held = set(self.modules())
        for node in sorted_nodes:
            node_args = [remap_reference(old_reference=arg) for arg in node.args]
            node_kwargs = {
                key: remap_reference(old_reference=arg) for key, arg in node.kwargs.items()
            }
            node_name = f"{name}.{node.name}"

            node_parent = (
                old_to_new_fold.get(node.parent.id, node.parent) if node.parent else fold_ref
            )

            ref = self.add_node(
                node_name,
                node.target,
                node_args,
                node_kwargs,
                op=node.op,
                node_id=node.id,
                parent=node_parent,
                held_modules=held,
            )
            if node.id in subgraph._fold_ids:
                self._fold_ids.add(node.id)
                old_to_new_fold[node.id] = ref
                # The binding lives on the parent graph, so we have to copy it across manually.
                if (inner_binding := subgraph._fold_bindings.get(node.id)) is not None:
                    self._fold_bindings[node.id] = tuple(
                        remap_reference(old_reference=b) for b in inner_binding
                    )

        # Return the in-lined subgraph outputs in stored order to preserve positional semantics.
        new_output_refs = []
        for out_ref in subgraph._outputs:
            remapped = remap_reference(old_reference=out_ref)
            assert isinstance(remapped, (NodeRef, AttributeRef))
            new_output_refs.append(remapped)

        return tuple(new_output_refs)

    @override
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward inputs through the GraphModule.

        An internal execution engine is created on the first run, which executes nodes
        in a topologically sorted order.

        Args:
            *args: Positional inputs for the GraphModule, corresponding to the names defined with
                `add_input`.
            **kwargs: Key-word inputs for the GraphModule, corresponding to the names defined with
                `add_input`.

        Returns:
            Output tensor(s) from the graph's output nodes
        """
        args, kwargs = _sanitize_inputs(self.input_names, args, kwargs)

        if self._engine is None:
            from fastforward._orchestration.instruction_engine import InstructionEngine
            from fastforward._orchestration.scheduler import schedule

            self._program = schedule(self)
            self._engine = InstructionEngine()

        # The engine produces per-context results.  When the program has no
        # ReturnOutputs instruction (e.g. optimization-only schedules) the
        # engine returns None.
        outputs: dict[ContextManager[None], tuple[Any]] | None = self._engine.run(
            self._program, *args, **kwargs
        )

        if outputs is None:
            return None

        # If the output is a single value (non-batched) and produced by a single
        # context, we return directly that value, mimicing the torch module behavior.
        if len(outputs) == 1 and len(results := next(iter(outputs.values()))) == 1:
            return results[0]

        # Otherwise, return the dictionary itself.
        return outputs


def create_subgraph(graph: GraphModule, path_nodes: set[NodeRef]) -> GraphModule:
    """Build and return a standalone GraphModule that contains exactly `path_nodes`.

    Args:
        graph: GraphModule to extract subgraph from.
        path_nodes: Names of nodes that must appear in the subgraph.

    Returns:
        A new GraphModule representing the extracted sub-graph.

    Raises:
        ValueError: If proposed subgraph has no external inputs.
    """
    node_ids: set[uuid.UUID] = {ref.id for ref in path_nodes}

    def _external_dependencies(node: Node) -> list[str]:
        external_dependencies = []
        for arg in (*node.args, *node.kwargs.values()):
            base = arg.unwrap_ref()
            is_external = isinstance(base, InputRef) or (
                isinstance(base, NodeRef) and base.id not in node_ids
            )
            if not is_external:
                continue

            if isinstance(arg, AttributeRef):
                external_dependencies.append(f"{base.name}[{arg.attribute}]")
            else:
                external_dependencies.append(str(base.name))

        return external_dependencies

    external_inputs = []
    seen = set()
    for node in path_nodes:
        for external_dependency in _external_dependencies(graph._nodes[node.id]):
            if external_dependency not in seen:
                external_inputs.append(external_dependency)
                seen.add(external_dependency)

    # Determine which nodes must be exposed as subgraph outputs.
    # These are either (1) nodes that are outside of the original graph or
    # (2) nodes required by external nodes outside of the subgraph.
    external_outputs = []
    seen_outputs: set[NodeRef | AttributeRef] = set()

    # (1) Include original graph outputs that are produced within this subgraph.
    for ref in graph._outputs:
        if (base := ref.unwrap_ref()) in path_nodes:
            if ref not in seen_outputs:
                external_outputs.append(ref)
                seen_outputs.add(ref)

    # (2) Include internal nodes that are used by nodes outside the subgraph.
    for internal_ref in path_nodes:
        for dependent_ref in graph.node_outputs(internal_ref):
            if dependent_ref in path_nodes:
                continue

            # External nodes (outside the subgraph) that depend on internal nodes (inside the subgraph).
            external_node = graph._nodes[dependent_ref.id]
            for arg in itertools.chain(external_node.args, external_node.kwargs.values()):
                base = arg.unwrap_ref()
                if isinstance(base, NodeRef) and base.id == internal_ref.id:
                    if base not in seen_outputs:
                        external_outputs.append(base)
                        seen_outputs.add(base)

    # Connect the inputs, nodes, and outputs to a new subgraph.
    subgraph = GraphModule()

    remap_reference = functools.partial(
        remap_subgraph_reference,
        new_context={name: subgraph.add_input(name) for name in external_inputs},
        subgraph_nodes={ref.name: ref.id for ref in path_nodes},
    )

    held = set(subgraph.modules())
    for node_id in node_ids:
        source_node = graph._nodes[node_id]
        subgraph.add_node(
            name=source_node.name,
            target=source_node.target,
            args=[remap_reference(old_reference=arg) for arg in source_node.args],
            kwargs={
                key: remap_reference(old_reference=arg) for key, arg in source_node.kwargs.items()
            },
            op=source_node.op,
            node_id=source_node.id,
            held_modules=held,
        )

    remapped_outputs: list[NodeRef | AttributeRef] = []
    for ref in external_outputs:
        remapped = remap_reference(old_reference=ref)
        assert isinstance(remapped, (NodeRef, AttributeRef))
        remapped_outputs.append(remapped)
    subgraph.add_output(*remapped_outputs)

    return subgraph


def topological_sort(
    graph: GraphModule, closure: Collection[NodeRef] | None = None
) -> list[NodeRef]:
    """Topologically order leaf (non-fold) nodes: each node after its inputs.

    When `closure` is given, only those nodes are returned (in their relative
    topological position). The set must be closed under graph edges (e.g. an
    `ancestors` result). `None` sorts all leaf nodes.

    Raises:
        ValueError: If `closure` contains non-leaf nodes, or a cycle exists.
    """
    leaf_refs = {nid: ref for nid, ref in graph._node_refs.items() if nid not in graph._fold_ids}

    order = []
    in_degree = {
        node_ref: len(list(graph.node_inputs(node_ref))) for node_ref in leaf_refs.values()
    }

    queue = collections.deque([name for name, degree in in_degree.items() if degree == 0])

    while queue:
        current = queue.popleft()
        order.append(current)

        for dependent in graph.node_outputs(current):
            if dependent.id in leaf_refs:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    queue.append(dependent)

    if len(order) != len(leaf_refs):
        ordered = set(order)
        stuck = sorted(ref.name for ref in leaf_refs.values() if ref not in ordered)
        msg = f"Circular dependency detected among nodes: {stuck}"
        raise ValueError(msg)

    if closure is None:
        return order
    non_leaf = sorted(ref.name for ref in closure if ref.id not in leaf_refs)
    if non_leaf:
        msg = f"topological_sort received non-leaf nodes: {non_leaf}"
        raise ValueError(msg)
    wanted = {ref.id for ref in closure}
    return [ref for ref in order if ref.id in wanted]


def ancestors(
    graph: GraphModule, node: NodeRef, *, stop: NodeRef | None = None, strict: bool = False
) -> tuple[set[NodeRef], bool]:
    """Collect the transitive input-closure of `node`, optionally bounded at `stop`.

    Walks `node_inputs` backward from `node`. When `stop` is given the walk does
    not recurse past it. `strict=False` (default) returns the full closure needed
    to *run* `node` (including off-path branches). `strict=True` (requires `stop`)
    keeps only nodes on a directed `stop -> node` path.

    Returns `(nodes, reached)` where `reached` reports whether `stop` was actually
    encountered. When `stop is None`, `reached` is always True.
    """
    if strict and stop is None:
        msg = "ancestors(strict=True) requires a stop node to bound the path."
        raise ValueError(msg)

    collected: set[NodeRef] = set()
    reached = stop is None
    frontier = [node]
    while frontier:
        current = frontier.pop()
        if current in collected:
            continue
        collected.add(current)
        if current == stop:
            reached = True
            continue
        frontier.extend(graph.node_inputs(current))

    if not strict:
        return collected, reached
    if not reached:
        return set(), False

    on_path: set[NodeRef] = set()
    frontier = [stop] if stop is not None else []
    while frontier:
        current = frontier.pop()
        if current in on_path:
            continue
        on_path.add(current)
        frontier.extend(out for out in graph.node_outputs(current) if out in collected)
    return on_path, reached


def descendants(
    graph: GraphModule, node: NodeRef, *, stop: NodeRef | None = None, strict: bool = False
) -> tuple[set[NodeRef], bool]:
    """Collect the transitive output-closure of `node`, optionally bounded at `stop`.

    Walks `node_outputs` forward from `node`. When `stop` is given the walk does
    not recurse past it. `strict=False` (default) returns the full closure of
    everything reachable from `node` (including branches that then diverge).
    `strict=True` (requires `stop`) keeps only nodes on a directed `node -> stop`
    path.

    Returns `(nodes, reached)` where `reached` reports whether `stop` was actually
    encountered. When `stop is None`, `reached` is always True.
    """
    if strict and stop is None:
        msg = "descendants(strict=True) requires a stop node to bound the path."
        raise ValueError(msg)

    collected: set[NodeRef] = set()
    reached = stop is None
    frontier = [node]
    while frontier:
        current = frontier.pop()
        if current in collected:
            continue
        collected.add(current)
        if current == stop:
            reached = True
            continue
        frontier.extend(graph.node_outputs(current))

    if not strict:
        return collected, reached
    if not reached:
        return set(), False

    on_path: set[NodeRef] = set()
    frontier = [stop] if stop is not None else []
    while frontier:
        current = frontier.pop()
        if current in on_path:
            continue
        on_path.add(current)
        frontier.extend(inp for inp in graph.node_inputs(current) if inp in collected)
    return on_path, reached


def find_cycle(edges: dict[NodeRef, set[NodeRef]]) -> list[NodeRef] | None:
    """Return one cycle as a closed node path (`a -> ... -> a`), or None if acyclic.

    Operates on an explicit adjacency mapping rather than a GraphModule, so it
    serves any caller-built dependency graph. Every node must appear as a key.
    """
    UNVISITED, VISITING, VISITED = 0, 1, 2
    state: dict[NodeRef, int] = {node: UNVISITED for node in edges}

    for root in edges:
        if state[root] != UNVISITED:
            continue
        stack: list[tuple[NodeRef, list[NodeRef]]] = [(root, [root])]
        while stack:
            node, path = stack.pop()
            if state[node] == VISITING:
                state[node] = VISITED
                continue
            state[node] = VISITING
            stack.append((node, path))
            for successor in edges[node]:
                if state[successor] == VISITING:
                    start = path.index(successor)
                    return [*path[start:], successor]
                if state[successor] == UNVISITED:
                    stack.append((successor, [*path, successor]))
    return None


@dataclasses.dataclass(frozen=True)
class Span:
    """A contiguous path between two modules in the graph (inclusive)."""

    start: torch.nn.Module
    end: torch.nn.Module


@dataclasses.dataclass(frozen=True)
class Group:
    """A set of sibling modules that form a single logical unit.

    Members must be siblings in the graph: they must share the same
    predecessors and the same successors. The canonical example is the
    `{q_proj, k_proj, v_proj}` triplet in attention, all reading from the
    same layernorm and all feeding into sdpa.

    Non-sibling combinations (e.g. modules in different layers) are rejected
    at resolution time, since they have no well-defined position in topological
    order to act as a single unit.
    """

    modules: tuple[torch.nn.Module, ...]


"""Regions define what a spec can target.
- A single `torch.nn.Module` e.g. model.linear1.
- A `Span` e.g. every layer between model.linear1 and model.relu (inclusive).
- A `Group` e.g. {Q, K, V}_proj — sibling modules treated as one logical unit.
"""
Region: TypeAlias = torch.nn.Module | Span | Group


@dataclasses.dataclass(frozen=True)
class ResolvedRegion:
    """The resolved form of a Region against a concrete graph."""

    nodes: set[NodeRef]
    target: torch.nn.Module


def _validate_siblings(graph: GraphModule, refs: Sequence[NodeRef]) -> None:
    """Ensure all `refs` share the same predecessors and successors in `graph`."""
    if len(refs) < 2:
        return

    pred = set(graph.node_inputs(refs[0]))
    succ = set(graph.node_outputs(refs[0]))
    for ref in refs[1:]:
        if set(graph.node_inputs(ref)) != pred or set(graph.node_outputs(ref)) != succ:
            names = [r.name for r in refs]
            msg = f"Group members must be siblings (same predecessors and successors): {names}"
            raise ValueError(msg)


@dataclasses.dataclass
class SubgraphSpec:
    """A specification for targeting a subgraph with a function.

    Args:
        region: The region to turn into a subgraph.
        fn: Function to execute on the subgraph, as `fn(module, *data, layer_name=name)`, where
            `name` is the name of the region in the graph.
        flows: The region's data-flow requirements.
        group_index: The position of the algorithm of this spec in its group. If a spec targets
            a module, the specs on that module and on the regions in it run in this order.
    """

    region: Region

    fn: Callable[..., None]
    flows: Sequence[FlowInput]
    group_index: int = 0

    def resolve(self, graph: GraphModule) -> ResolvedRegion:
        """Resolve this spec's region into concrete graph nodes and an optional wrapper subgraph."""
        match self.region:
            case Span(start=start, end=end):
                in_ref, out_ref = graph.node_ref(start), graph.node_ref(end)
                path_nodes, reached = ancestors(graph, out_ref, stop=in_ref, strict=True)
                if not reached:
                    msg = f"Node {in_ref.name} is not reachable from {out_ref.name}"
                    raise ValueError(msg)
                return ResolvedRegion(path_nodes, create_subgraph(graph, path_nodes))
            case Group(modules=modules):
                group_refs = [graph.node_ref(m) for m in modules]
                _validate_siblings(graph, group_refs)
                return ResolvedRegion(set(group_refs), create_subgraph(graph, set(group_refs)))
            case torch.nn.Module() as module:
                return ResolvedRegion({graph.node_ref(module)}, module)


OutputNode = NodeRef | GraphModule


def node_order(graph: GraphModule, nodes: list[OutputNode]) -> list[OutputNode]:
    """Sort nodes into a topologically-valid sequence relative to `graph`."""
    topo = {ref: i for i, ref in enumerate(topological_sort(graph))}

    def _sort_key(node: OutputNode) -> int:
        match node:
            case NodeRef() if node.id in graph._fold_ids:
                leaves = graph.fold_outputs(node)
                return max(topo[leaf] for leaf in leaves) if leaves else 0
            case NodeRef():
                return topo[node]
            case GraphModule() as subgraph:
                bases = [ref.unwrap_ref() for ref in subgraph._outputs]
                return max(
                    topo[graph._node_refs[base.id]] for base in bases if isinstance(base, NodeRef)
                )

    return sorted(nodes, key=_sort_key)


def _coarse_complement(graph: GraphModule, targets: set[NodeRef]) -> list[NodeRef]:
    """Return the maximally-coarse set of nodes that fills in everything not in `targets`."""
    target_ids = {ref.id for ref in targets}

    complement: list[NodeRef] = []
    opened = {parent.id for target in targets for parent in graph.node_parents(target)}

    def collect(fold_id: uuid.UUID | None = None) -> None:
        children = [
            nid
            for nid, node in graph._nodes.items()
            if (node.parent.id if node.parent is not None else None) == fold_id
        ]
        for child_id in children:
            if child_id in target_ids:
                continue
            if child_id in opened:
                collect(child_id)
            else:
                complement.append(graph._node_refs[child_id])

    collect()
    return complement


def _common_parent(graph: GraphModule, refs: set[NodeRef]) -> NodeRef | None:
    """Return the innermost fold that encloses every node of `refs`, if any."""
    if not refs:
        return None

    chains = [graph.node_parents(ref) for ref in refs]
    shared = set.intersection(*(set(chain) for chain in chains))
    return next((fold for fold in chains[0] if fold in shared), None)


def _retain_parent(
    source: GraphModule,
    destination: GraphModule,
    parent: NodeRef | None,
) -> NodeRef | None:
    """Retain a parent chain as folds.

    The arguments of a retained fold are empty until `reduce_resolution` remaps them onto
    the reduced graph, when every value they read is in it.
    """
    if parent is None or parent.id in destination._nodes:
        return parent

    original = source.node(parent)
    retained_parent = _retain_parent(source, destination, original.parent)

    destination._nodes[parent.id] = dataclasses.replace(
        original,
        args=(),
        kwargs={},
        parent=retained_parent,
    )
    destination._node_refs[parent.id] = parent
    destination._fold_ids.add(parent.id)
    return parent


def _resolve_subgraph_input(name: str, context: dict[str, _BaseRef]) -> _BaseRef:
    """Look up a subgraph input name (possibly ``'name[attr]'``) in the context."""
    base, sep, rest = name.partition("[")
    if not sep or not rest.endswith("]"):
        return context[name]
    inner = rest[:-1]
    base_ref = context[base]
    try:
        return base_ref[int(inner)]
    except ValueError:
        attr_ref: _BaseRef = getattr(base_ref, inner)
        return attr_ref


def _region_names(nodes: Collection[NodeRef]) -> str:
    """Return the names of `nodes`, sorted, for an error message."""
    return "{" + ", ".join(sorted(ref.name for ref in nodes)) + "}"


def _encloses(
    graph: GraphModule,
    outer: frozenset[NodeRef],
    target: torch.nn.Module,
    inner: frozenset[NodeRef],
) -> bool:
    """Return whether `outer` is one fold that is targeted as a module and contains `inner`."""
    if isinstance(target, GraphModule) or len(outer) != 1:
        return False
    (fold,) = outer
    return all(fold in graph.node_parents(node) for node in inner)


def reduce_resolution(
    graph: GraphModule, specs: list[SubgraphSpec]
) -> tuple[GraphModule, list[SubgraphSpec]]:
    """Reduce the multi-resolution `graph` to the minimal resolution required by `specs`.

    Specs define functions to run on subgraphs. These subgraphs in turn define the most
    granular resolution we need to traverse through the multi-resolution graph. Here we
    extract this resolution, and return a new GraphModule specifically created to run the most
    efficient path through the graph given the subgraph specs.

    Hierarchy is preserved through parent-child relationships, while data-flow
    edges are retained only along the minimal-resolution execution path.

    Returns the reduced graph and remapped specs with regions anchored on concrete
    modules in the reduced graph (original modules for leaves, wrapping subgraphs
    for Span/Group). Specs on equal regions share one anchor. If a fold contains the region
    of another spec, the reduced graph opens the fold to the resolution of that region. The
    fold stays in the reduced graph as a retained fold, and the specs on the fold are
    anchored on it.

    Raises:
        ValueError: If two specs share a leaf and neither region is a fold that contains the
            other. Also if a spec on a module and a spec on a subgraph target the same nodes.
    """
    targets: set[NodeRef] = set()
    subgraphs: list[tuple[set[NodeRef], GraphModule]] = []
    spec_targets: list[torch.nn.Module] = []
    region_targets: dict[frozenset[NodeRef], torch.nn.Module] = {}
    # The leaves of each earlier region, keyed by the nodes of the region. The leaves of a
    # fold are the leaves in it.
    region_leaves: dict[frozenset[NodeRef], frozenset[NodeRef]] = {}

    # Create "targets": the most granular collection of nodes we need to have, given the specs.
    for spec in specs:
        resolved = spec.resolve(graph)
        nodes = frozenset(resolved.nodes)
        leaves = frozenset(leaf for ref in nodes for leaf in graph.leaf_nodes(ref))
        if (anchor := region_targets.get(nodes)) is not None:
            # A spec on a region that an earlier spec targets runs on the same anchor, which
            # must be the kind of module that this spec asks for.
            if isinstance(anchor, GraphModule) != isinstance(resolved.target, GraphModule):
                msg = (
                    "Specs on the same nodes must all target the module or all target a "
                    f"subgraph, but {_region_names(nodes)} is targeted as both."
                )
                raise ValueError(msg)
            spec_targets.append(anchor)
            continue

        for earlier, earlier_target in region_targets.items():
            # A region can be in a module that another spec targets. The scheduler then runs
            # the specs on the two regions in group order.
            shared = leaves & region_leaves[earlier]
            if (
                not shared
                or _encloses(graph, earlier, earlier_target, nodes)
                or _encloses(graph, nodes, resolved.target, earlier)
            ):
                continue
            msg = (
                "Specs must target equal, disjoint or nested regions, and the outer region of "
                f"a nested pair must be a module. The region {_region_names(nodes)} shares "
                f"{_region_names(shared)} with the region {_region_names(earlier)}."
            )
            raise ValueError(msg)

        region_targets[nodes] = resolved.target
        region_leaves[nodes] = leaves
        targets |= resolved.nodes
        spec_targets.append(resolved.target)
        if isinstance(resolved.target, GraphModule):
            subgraphs.append((resolved.nodes, resolved.target))

    # Remove each fold that contains another target from the targets. The reduced graph
    # opens the fold, and keeps it as a retained parent.
    targets -= {parent for target in targets for parent in graph.node_parents(target)}

    # Now create the coarse complement. whatever we dont see as targets, try and get the
    # coarsest level (try not to unfold into leaves if not needed).
    complement = _coarse_complement(graph, targets)

    for path_nodes, _ in subgraphs:
        targets -= path_nodes

    new_graph = GraphModule()
    held = set(new_graph.modules())
    context: dict[str, _BaseRef] = {name: new_graph.add_input(name) for name in graph.input_names}
    subgraph_idx = 0

    # Retained folds still call their original modules. Their inputs may be inside a
    # spanning subgraph even when no execution leaf outside that subgraph reads them.
    for retained_node in [*targets, *complement]:
        _retain_parent(graph, new_graph, graph.node(retained_node).parent)
    for path_nodes, _ in subgraphs:
        _retain_parent(graph, new_graph, _common_parent(graph, path_nodes))
    fold_inputs = {
        arg.unwrap_ref()
        for fold_id in new_graph._fold_ids
        for arg in (*graph._nodes[fold_id].args, *graph._nodes[fold_id].kwargs.values())
    }
    for path_nodes, subgraph in subgraphs:
        exported = {output.unwrap_ref() for output in subgraph._outputs}
        for fold_input in sorted(path_nodes & fold_inputs, key=lambda node: node.name):
            if fold_input not in exported:
                subgraph.add_output(subgraph._node_refs[fold_input.id])

    # Rewire the new graph's path in a dependency-based (topo) order.
    for node in node_order(graph, [*targets, *complement, *[gm for _, gm in subgraphs]]):
        match node:
            case GraphModule() as subgraph:
                args = [_resolve_subgraph_input(name, context) for name in subgraph.input_names]
                # Path-specific subgraphs have _no_ kwargs, that wiring is done by input name only.
                path_nodes = next(nodes for nodes, gm in subgraphs if gm is subgraph)
                ref = new_graph.add_node(
                    f"subgraph_{subgraph_idx}",
                    subgraph,
                    args,
                    kwargs={},
                    parent=_retain_parent(graph, new_graph, _common_parent(graph, path_nodes)),
                    held_modules=held,
                )
                subgraph_idx += 1

                for i, out in enumerate(subgraph._outputs):
                    if isinstance(base := out.unwrap_ref(), NodeRef):
                        context[base.name] = ref if len(subgraph._outputs) == 1 else ref[i]

            case NodeRef(id=node_id, name=node_name) if node_id in graph._fold_ids:
                original_node = graph._nodes[node_id]
                args = [remap_subgraph_reference(arg, context, {}) for arg in original_node.args]
                kwargs = {
                    key: remap_subgraph_reference(value, context, {})
                    for key, value in original_node.kwargs.items()
                }
                ref = new_graph.add_node(
                    node_name,
                    original_node.target,
                    args,
                    kwargs=kwargs,
                    op=original_node.op,
                    parent=_retain_parent(graph, new_graph, original_node.parent),
                    held_modules=held,
                )
                context[node_name] = ref

                fold_outputs = graph.fold_outputs(node)
                for i, leaf in enumerate(fold_outputs):
                    context[leaf.name] = ref if len(fold_outputs) == 1 else ref[i]

            case NodeRef(id=node_id, name=node_name):
                original_node = graph._nodes[node_id]
                args = [remap_subgraph_reference(arg, context, {}) for arg in original_node.args]
                kwargs = {
                    key: remap_subgraph_reference(value, context, {})
                    for key, value in original_node.kwargs.items()
                }
                node_ref = new_graph.add_node(
                    node_name,
                    original_node.target,
                    args,
                    kwargs,
                    op=original_node.op,
                    parent=_retain_parent(graph, new_graph, original_node.parent),
                    held_modules=held,
                )
                context[node_name] = node_ref

    # A retained fold keeps the call of its original module, on the values of the new graph.
    for fold_id in new_graph._fold_ids:
        original_node = graph._nodes[fold_id]
        new_graph._nodes[fold_id] = dataclasses.replace(
            new_graph._nodes[fold_id],
            args=tuple(remap_subgraph_reference(arg, context, {}) for arg in original_node.args),
            kwargs={
                key: remap_subgraph_reference(value, context, {})
                for key, value in original_node.kwargs.items()
            },
        )

    for graph_output in graph._outputs:
        rewritten = remap_subgraph_reference(graph_output, context, {})
        assert isinstance(rewritten, (NodeRef, AttributeRef))
        new_graph.add_output(rewritten)

    # Re-anchor specs: leaf regions stay unchanged, Span/Group regions become the wrapping subgraph.
    remapped_specs = [
        dataclasses.replace(spec, region=target) for target, spec in zip(spec_targets, specs)
    ]

    return new_graph, remapped_specs
