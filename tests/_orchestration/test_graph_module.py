# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear


import dataclasses
import uuid

import pytest
import torch

from fastforward._orchestration.graph_module import (
    Const,
    GraphModule,
    Group,
    InputRef,
    NodeRef,
    Op,
    Region,
    Span,
    SubgraphSpec,
    _BaseRef,
    ancestors,
    create_subgraph,
    descendants,
    find_cycle,
    reduce_resolution,
    remap_subgraph_reference,
    topological_sort,
)

from ._models import (
    Add,
    ConstReturn,
    ConstReturnKwargs,
    DecoderLayer,
    DualOutModel,
    Model,
    MultiOutputModel,
    Residual,
    RNGTensor,
    TwoLayerModel,
)
from .conftest import make_spec, noop


def test_graph_module_forward_pass(model: Model) -> None:
    # GIVEN a PyTorch model and its equivalent GraphModule representation
    graph = model.to_graph_module()
    x = torch.randn(1, 5)

    # WHEN we run both the original model and the graph module engine
    model_output = model(x)
    engine_output = graph(x)

    # THEN the outputs should be identical
    torch.testing.assert_close(model_output, engine_output)


def test_multi_output_graph_module(multi_output_model: MultiOutputModel) -> None:
    # GIVEN a model with multiple outputs and its corresponding GraphModule
    model = multi_output_model
    graph = model.to_graph_module()
    x = torch.randn(1, 5)

    # WHEN we run both the original model and the graph module
    model_out1, model_out2 = model(x)
    graph_out1, graph_out2 = graph(x)

    # THEN the outputs should be identical
    torch.testing.assert_close(model_out1, graph_out1)
    torch.testing.assert_close(model_out2, graph_out2)


def test_const_input_type() -> None:
    # GIVEN a GraphModule with a constant value node
    c = torch.randn(5)
    graph = GraphModule()
    input = graph.add_input("input")
    const_node = graph.add_node("const_node", ConstReturn(), args=[input, Const(c)])
    graph.add_output(const_node)

    # WHEN we execute the graph module
    graph_output = graph(None)

    # THEN the output should be the constant value
    assert graph_output is c


def test_const_type_kwargs() -> None:
    # GIVEN a GraphModule with a constant value passed as a keyword argument
    c = torch.randn(5)
    graph = GraphModule()
    input = graph.add_input("input")
    const_node = graph.add_node(
        "const_node",
        ConstReturnKwargs(),
        args=[input],
        kwargs={"const_kwarg": Const(c)},
    )
    graph.add_output(const_node)

    # WHEN we execute the graph module
    graph_output = graph(None)

    # THEN the output should be the constant value
    assert graph_output is c


def test_keyword_binding_for_subgraph() -> None:
    # GIVEN a GraphModule of Add() and sample inputs
    add_subgraph = Add().to_graph_module()
    input_x = torch.randn(5)
    input_y = torch.randn(5)

    # GIVEN a GraphModule with Add as a subgraph where we bind a keyword argument
    graph = GraphModule()
    input = graph.add_input("input")
    (add,) = graph.add_subgraph("add", add_subgraph, [input], {"y": Const(input_y)})
    graph.add_output(add)

    # WHEN we execute the graph module
    result = graph(input_x)

    # THEN the output should be the sum of input_x and input_y
    torch.testing.assert_close(result, input_x + input_y)


def test_create_subgraph_functional_equivalence(model: Model) -> None:
    # GIVEN a Model and GraphModule equivalent
    graph = model.to_graph_module()

    # GIVEN the minimal node set lying in the GraphModule
    sigmoid = graph.get_submodule("sigmoid")
    path_nodes, _ = ancestors(
        graph,
        graph.node_ref(sigmoid),
        stop=graph.node_ref(model.residual_1.linear),
        strict=True,
    )

    # WHEN we materialise that path as a standalone GraphModule
    subgraph = create_subgraph(graph, path_nodes)

    # THEN the subgraph must only contain the nodes on the path
    assert set(subgraph._nodes) == set(node.id for node in path_nodes)

    # THEN executing the subgraph produces the same result as the parent graph
    x = torch.randn(1, 5)
    torch.testing.assert_close(graph(x), subgraph(x))


def test_node_ref_identity_across_graphs() -> None:
    # GIVEN a small reusable sub-graph with a single Linear op
    linear_mod = torch.nn.Linear(3, 3)
    sub = GraphModule()
    x = sub.add_input("x")
    lin = sub.add_node("linear", linear_mod, [x])
    sub.add_output(lin)

    # WHEN we inline the same sub-graph into two different parent graphs
    g1 = GraphModule()
    (lin_g1,) = g1.add_subgraph("g1", sub, [g1.add_input("x")])
    g1.add_output(lin_g1)

    g2 = GraphModule()
    (lin_g2,) = g2.add_subgraph("g2", sub, [g2.add_input("x")])
    g2.add_output(lin_g2)

    # THEN the NodeRefs share UUID identity but carry different qualified names
    assert lin_g1 == lin_g2
    assert hash(lin_g1) == hash(lin_g2)
    assert lin_g1.name != lin_g2.name


def test_attribute_ref_indexing(multi_output_model: MultiOutputModel) -> None:
    # GIVEN a model that returns a tuple and a GraphModule that uses AttributeRef to access elements
    graph = GraphModule()
    model = multi_output_model
    input_ref = graph.add_input("input")

    # WHEN we add a node that returns a tuple and use indexing to access individual outputs
    tuple_output = graph.add_node("tuple_model", model.to_graph_module(), [input_ref])
    first_output = tuple_output[0]  # AttributeRef to first element
    second_output = tuple_output[1]  # AttributeRef to second element

    graph.add_output(first_output, second_output)

    # WHEN we execute the graph
    x = torch.randn(1, 5)
    graph_out1, graph_out2 = graph(x)

    # THEN the outputs should match the expected computation
    model_out1, model_out2 = model(x)

    torch.testing.assert_close(graph_out1, model_out1)
    torch.testing.assert_close(graph_out2, model_out2)


def test_remap_subgraph_reference_noderef() -> None:
    # GIVEN a Noderef that could be external or internal to the subgraph
    node_id = uuid.UUID(int=0)

    # WHEN the NodeRef is external to the subgraph (has input binding)
    external_ref = NodeRef(id=node_id, name="external_node")
    input_binding = {"external_node": NodeRef(id=node_id, name="other_name")}
    remapped_external = remap_subgraph_reference(external_ref, input_binding, {}, "")

    # THEN it should be remapped through the binding
    assert remapped_external == NodeRef(id=node_id, name="other_name")

    # WHEN the NodeRef is internal to the subgraph
    internal_ref = NodeRef(id=node_id, name="internal_node")
    subgraph_nodes = {"internal_node": node_id}
    remapped_no_scope = remap_subgraph_reference(internal_ref, {}, subgraph_nodes, "")

    # THEN it should keep its original name
    assert remapped_no_scope == NodeRef(id=node_id, name="internal_node")

    # WHEN the NodeRef is internal with a scope
    remapped_with_scope = remap_subgraph_reference(internal_ref, {}, subgraph_nodes, "scope")

    # THEN it should be prefixed with the scope
    assert remapped_with_scope == NodeRef(id=node_id, name="scope.internal_node")


def test_remap_subgraph_reference_input_ref() -> None:
    # GIVEN an InputRef
    input_id = uuid.UUID(int=0)
    input_ref = InputRef(id=input_id, name="input")

    # WHEN the InputRef has a binding
    input_binding = {"input": InputRef(id=input_id, name="other_input")}
    remapped = remap_subgraph_reference(input_ref, input_binding, {}, "")

    # THEN it should be remapped via the binding
    assert remapped == InputRef(id=input_id, name="other_input")


def test_remap_subgraph_reference_attribute_ref() -> None:
    # GIVEN an AttributeRef that referencs a specific transformer layers QKV weightd
    node_id = uuid.UUID(int=0)
    model_ref = NodeRef(id=node_id, name="transformer_layers")
    attribute_ref = model_ref[0].attention.qkv_proj

    # WHEN the underlying NodeRef is external (has input binding)
    input_binding = {"transformer_layers": NodeRef(id=node_id, name="bound_model")}
    remapped_external = remap_subgraph_reference(attribute_ref, input_binding, {}, "")

    # THEN the base reference should be remapped, but the attribute chain preserved
    expected_external = NodeRef(id=node_id, name="bound_model")[0].attention.qkv_proj
    assert remapped_external == expected_external

    # WHEN the underlying NodeRef is internal with a scope
    subgraph_nodes = {"transformer_layers": node_id}
    remapped_internal = remap_subgraph_reference(attribute_ref, {}, subgraph_nodes, "prefix")

    # THEN the base reference should be scoped, but the attribute chain preserved
    expected_internal = NodeRef(id=node_id, name="prefix.transformer_layers")[0].attention.qkv_proj
    assert remapped_internal == expected_internal

    # WHEN we have an AttributeRef that has a different underlying NodeRef but the same ref structure
    alternative_model_ref = NodeRef(id=uuid.UUID(int=2), name="transformer_layers")
    alternative_attribute_ref = alternative_model_ref[0].attention.qkv_proj

    # THEN the two AttributeRefs should be unequal
    assert attribute_ref != alternative_attribute_ref


def _spec_cases(model: TwoLayerModel) -> list[tuple[str, list[SubgraphSpec], int]]:
    return [
        ("no specs", [], 2),
        (
            "fold target (layer_0)",
            [make_spec(region=model.layer_0, fn=noop)],
            2,
        ),
        (
            "both top-level folds",
            [
                make_spec(region=model.layer_0, fn=noop),
                make_spec(region=model.layer_1, fn=noop),
            ],
            2,
        ),
        (
            "leaf target (q_proj_0)",
            [make_spec(region=model.layer_0.attn.q_proj, fn=noop)],
            7,
        ),
        (
            "two leaves same fold (q_proj_0 + k_proj_0)",
            [
                make_spec(region=model.layer_0.attn.q_proj, fn=noop),
                make_spec(region=model.layer_0.attn.k_proj, fn=noop),
            ],
            7,
        ),
        (
            "symmetric leaves across layers",
            [
                make_spec(region=model.layer_0.attn.q_proj, fn=noop),
                make_spec(region=model.layer_1.attn.q_proj, fn=noop),
            ],
            12,
        ),
        (
            "mixed fold + leaf (attn_0 fold, q_proj_1 leaf)",
            [
                make_spec(region=model.layer_0.attn, fn=noop),
                make_spec(region=model.layer_1.attn.q_proj, fn=noop),
            ],
            8,
        ),
        (
            "path within single fold (q_proj_0 -> out_proj_0)",
            [
                make_spec(
                    region=Span(start=model.layer_0.attn.q_proj, end=model.layer_0.attn.out_proj),
                    fn=noop,
                )
            ],
            5,
        ),
        (
            "path across layers (mlp_0.down -> q_proj_1)",
            [
                make_spec(
                    region=Span(start=model.layer_0.mlp.down, end=model.layer_1.attn.q_proj),
                    fn=noop,
                )
            ],
            9,
        ),
        (
            "group of Q/K/V siblings in layer_0.attn",
            [
                make_spec(
                    region=Group((
                        model.layer_0.attn.q_proj,
                        model.layer_0.attn.k_proj,
                        model.layer_0.attn.v_proj,
                    )),
                    fn=noop,
                ),
            ],
            5,
        ),
        (
            "group of Q/K/V + adjacent out_proj singleton",
            [
                make_spec(
                    region=Group((
                        model.layer_0.attn.q_proj,
                        model.layer_0.attn.k_proj,
                        model.layer_0.attn.v_proj,
                    )),
                    fn=noop,
                ),
                make_spec(region=model.layer_0.attn.out_proj, fn=noop),
            ],
            5,
        ),
        (
            "group of Q/K/V in each of layer_0 and layer_1",
            [
                make_spec(
                    region=Group((
                        model.layer_0.attn.q_proj,
                        model.layer_0.attn.k_proj,
                        model.layer_0.attn.v_proj,
                    )),
                    fn=noop,
                ),
                make_spec(
                    region=Group((
                        model.layer_1.attn.q_proj,
                        model.layer_1.attn.k_proj,
                        model.layer_1.attn.v_proj,
                    )),
                    fn=noop,
                ),
            ],
            8,
        ),
    ]


def test_reduce_resolution_forward_pass_correctness(two_layer_model: TwoLayerModel) -> None:
    # GIVEN a 2-layer transformer-shaped model with nested folds
    model = two_layer_model
    graph = model.to_graph_module()
    x = torch.randn(1, 8)
    expected = model(x)

    # WHEN each spec configuration is reduced and executed
    for desc, specs, expected_node_count in _spec_cases(model):
        reduced, _ = reduce_resolution(graph, specs)

        # THEN forward output matches the original model at every resolution
        torch.testing.assert_close(reduced(x), expected, msg=f"forward mismatch for case: {desc}")

        # THEN the reduced graph has the expected number of nodes
        assert len(reduced.topo_order) == expected_node_count, (
            f"[{desc}] expected {expected_node_count} nodes, got {len(reduced.topo_order)}"
        )


def test_reduce_resolution_no_specs_keeps_top_level_folds_coarse(
    two_layer_model: TwoLayerModel,
) -> None:
    # GIVEN a 2-layer model with no specs (fully coarse target)
    model = two_layer_model
    graph = model.to_graph_module()

    # WHEN we reduce with no specs
    reduced, _ = reduce_resolution(graph, [])
    modules = [n.target for n in reduced._nodes.values()]

    # THEN only the top-level folds appear, not their internals
    assert len(modules) == 2
    assert model.layer_0 in modules
    assert model.layer_1 in modules
    assert model.layer_0.attn not in modules
    assert model.layer_0.mlp not in modules


def test_reduce_resolution_path_spec_inserts_subgraph_node(two_layer_model: TwoLayerModel) -> None:
    # GIVEN a 2-layer model with a path spec spanning two layers
    model = two_layer_model
    graph = model.to_graph_module()
    specs = [
        make_spec(region=Span(start=model.layer_0.mlp.down, end=model.layer_1.attn.q_proj), fn=noop)
    ]

    # WHEN we reduce with that path spec
    reduced, _ = reduce_resolution(graph, specs)
    modules = [n.target for n in reduced._nodes.values()]

    # THEN a synthesized GraphModule replaces the path leaves
    assert any(isinstance(m, GraphModule) for m in modules)

    # THEN the path's individual leaves do not appear (they're inside the subgraph)
    assert model.layer_0.mlp.down not in modules
    assert model.layer_1.attn.q_proj not in modules

    # THEN untouched siblings stay at the coarsest possible level
    assert model.layer_0.attn in modules
    assert model.layer_1.mlp in modules


def test_group_non_siblings_raises(two_layer_model: TwoLayerModel) -> None:
    # GIVEN modules from different layers (not siblings)
    model = two_layer_model
    graph = model.to_graph_module()
    specs = [
        make_spec(
            region=Group((model.layer_0.attn.q_proj, model.layer_1.attn.q_proj)),
            fn=noop,
        )
    ]

    # WHEN we try to reduce with a non-sibling group
    # THEN it raises a ValueError
    with pytest.raises(ValueError, match="siblings"):
        reduce_resolution(graph, specs)


def test_group_single_module(two_layer_model: TwoLayerModel) -> None:
    # GIVEN a group with a single module
    model = two_layer_model
    graph = model.to_graph_module()
    x = torch.randn(1, 8)
    expected = model(x)
    specs = [
        make_spec(
            region=Group((model.layer_0.attn.q_proj,)),
            fn=noop,
        )
    ]

    # WHEN we reduce with a single-member group
    reduced, _ = reduce_resolution(graph, specs)

    # THEN forward output still matches
    torch.testing.assert_close(reduced(x), expected)


@pytest.mark.parametrize("reverse", [False, True], ids=["in-order", "reversed"])
@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("span-around-a-leaf", "equal, disjoint or nested regions"),
        ("span-around-a-module", "equal, disjoint or nested regions"),
        ("module-and-span-on-one-leaf", "all target the module or all target a subgraph"),
    ],
)
def test_reduce_resolution_rejects_regions_that_share_a_leaf_and_do_not_nest(
    two_layer_model: TwoLayerModel, case: str, match: str, reverse: bool
) -> None:
    # GIVEN two specs on regions that share a leaf, in either order
    model = two_layer_model
    graph = model.to_graph_module()
    q_proj = model.layer_1.attn.q_proj
    cases: dict[str, tuple[Region, Region]] = {
        "span-around-a-leaf": (Span(start=model.layer_0.mlp.down, end=q_proj), q_proj),
        "span-around-a-module": (Span(start=model.layer_0.mlp.up, end=q_proj), model.layer_0.mlp),
        "module-and-span-on-one-leaf": (Span(start=q_proj, end=q_proj), q_proj),
    }
    specs = [make_spec(region=region, fn=noop) for region in cases[case]]
    if reverse:
        specs.reverse()

    # WHEN we reduce
    # THEN it is refused, because it is not clear which module each spec gets
    with pytest.raises(ValueError, match=match):
        reduce_resolution(graph, specs)


def test_reduce_resolution_opens_a_fold_around_another_target(
    two_layer_model: TwoLayerModel,
) -> None:
    # GIVEN specs on a fold and on a leaf in it
    model = two_layer_model
    graph = model.to_graph_module()
    x = torch.randn(1, 8)
    expected = model(x)
    mlp, down = model.layer_0.mlp, model.layer_0.mlp.down
    specs = [make_spec(region=mlp), make_spec(region=down)]

    # WHEN we reduce
    reduced, remapped = reduce_resolution(graph, specs)

    # THEN the leaf is in the fold. The fold stays in the graph. The output does not change.
    assert [spec.region for spec in remapped] == [mlp, down]
    fold = reduced.node_ref(mlp)
    assert fold.id in reduced._fold_ids
    assert reduced.node(reduced.node_ref(down)).parent == fold
    torch.testing.assert_close(reduced(x), expected)


def test_reduce_resolution_multi_output_fold_unwraps_first_output(
    dual_out_model: DualOutModel,
) -> None:
    # GIVEN a model whose inner fold returns TWO outputs consumed independently
    model = dual_out_model
    graph = model.to_graph_module()
    x = torch.randn(1, 8)
    expected = model(x)

    # WHEN we reduce with no specs, leaving the multi-output fold coarse
    reduced, _ = reduce_resolution(graph, [])

    # THEN forward execution must unwrap output 0 (not pass the whole tuple downstream)
    torch.testing.assert_close(reduced(x), expected)


def test_reduce_resolution_repeated_input_binding_to_fold() -> None:
    # GIVEN a 2-input fold whose positional inputs are BOTH bound to the same external ref
    add_module = Add()
    graph = GraphModule()
    inp = graph.add_input("x")
    (out,) = graph.add_subgraph(
        "add", add_module.to_graph_module(), [inp, inp], original_module=add_module
    )
    graph.add_output(out)
    x = torch.randn(1, 5)
    expected = add_module(x, x)

    # WHEN we reduce with no specs (fold stays coarse, must be called as add(x, x))
    reduced, _ = reduce_resolution(graph, [])

    # THEN forward must preserve the duplicate binding rather than deduping to add(x)
    torch.testing.assert_close(reduced(x), expected)


def test_node_with_no_inputs_executes_once(rng_tensor: RNGTensor) -> None:
    """Test that nodes with no inputs execute once."""
    # GIVEN a GraphModule with a tensor generator that has no inputs
    graph = GraphModule()
    x = graph.add_input("x")

    # Node with NO inputs - just generates a tensor
    y = graph.add_node("get_tensor", rng_tensor, args=[])

    # Node that uses both x and the generated y
    (result,) = graph.add_subgraph("add", Add().to_graph_module(), [x, y])
    graph.add_output(result)

    # WHEN we execute the graph
    x_input = torch.randn(5)
    output = graph(x_input)

    # THEN the output should be a valid tensor (x + y)
    assert output.shape == (5,)
    assert isinstance(output, torch.Tensor)


def _add_two_input_graph() -> GraphModule:
    """Two-input graph computing x + y, batch-by-batch."""
    graph = GraphModule()
    x = graph.add_input("x")
    y = graph.add_input("y")
    out = graph.add_node("add", Add(), [x, y])
    graph.add_output(out)
    return graph


def test_graph_accepts_named_kwargs() -> None:
    # GIVEN two-input graph and one batch of named tensors
    graph = _add_two_input_graph()
    x = torch.tensor([1.0])
    y = torch.tensor([2.0])

    # WHEN we call with kwargs matching input_names
    result = graph(x=x, y=y)

    # THEN it returns the expected sum
    assert torch.allclose(result, torch.tensor([3.0]))


def test_graph_accepts_positional_tensors() -> None:
    # GIVEN two-input graph and two positional tensors in declared order
    graph = _add_two_input_graph()

    # WHEN we call positionally
    result = graph(torch.tensor([1.0]), torch.tensor([2.0]))

    # THEN positional binding follows input_names order
    assert torch.allclose(result, torch.tensor([3.0]))


def test_graph_accepts_mixed_positional_and_keyword_tensors() -> None:
    # GIVEN a two-input graph with one tensor given positionally and one by name
    graph = _add_two_input_graph()

    # WHEN we call with a positional arg bound to the first input and a kwarg for the second
    result = graph(torch.tensor([1.0]), y=torch.tensor([2.0]))

    # THEN the positional arg binds to x (declared first) and the kwarg binds to y
    assert torch.allclose(result, torch.tensor([3.0]))


def test_graph_accepts_per_input_lists_of_batches() -> None:
    # GIVEN a two-input graph and N batches per input as parallel lists
    graph = _add_two_input_graph()
    xs = [torch.tensor([float(i)]) for i in range(3)]
    ys = [torch.tensor([float(10 * i)]) for i in range(3)]

    # WHEN we pass parallel lists per named input
    results = graph(x=xs, y=ys)

    # THEN each batch is summed independently
    expected = [x + y for x, y in zip(xs, ys)]
    flat = next(iter(results.values()))  # single context
    for got, exp in zip(flat, expected):
        assert torch.allclose(got, exp)


def test_graph_accepts_iterable_of_dict_batches() -> None:
    # GIVEN a two-input graph and an iterable yielding dicts whose keys match input_names
    #   (the natural shape produced by HF DataLoaders)
    graph = _add_two_input_graph()
    batches = [
        {"x": torch.tensor([1.0]), "y": torch.tensor([10.0])},
        {"x": torch.tensor([2.0]), "y": torch.tensor([20.0])},
        {"x": torch.tensor([3.0]), "y": torch.tensor([30.0])},
    ]

    # WHEN we hand the iterable over as a single positional argument
    results = graph(batches)

    # THEN each dict is splatted onto the named inputs
    expected = [b["x"] + b["y"] for b in batches]
    flat = next(iter(results.values()))
    for got, exp in zip(flat, expected):
        assert torch.allclose(got, exp)


def test_graph_accepts_iterable_of_tuple_batches() -> None:
    # GIVEN a two-input graph and an iterable yielding (x, y) tuples
    graph = _add_two_input_graph()
    batches = [
        (torch.tensor([1.0]), torch.tensor([10.0])),
        (torch.tensor([2.0]), torch.tensor([20.0])),
    ]

    # WHEN we pass the iterable as a single positional argument
    results = graph(batches)

    # THEN tuple positions bind to declared input order
    expected = [x + y for x, y in batches]
    flat = next(iter(results.values()))
    for got, exp in zip(flat, expected):
        assert torch.allclose(got, exp)


def test_graph_accepts_iterable_of_dataclass_batches() -> None:
    @dataclasses.dataclass
    class Batch:
        x: torch.Tensor
        y: torch.Tensor

    # GIVEN a two-input graph and an iterable of dataclass batches with matching field names
    graph = _add_two_input_graph()
    batches = [
        Batch(x=torch.tensor([1.0]), y=torch.tensor([10.0])),
        Batch(x=torch.tensor([2.0]), y=torch.tensor([20.0])),
    ]

    # WHEN we pass the iterable as a single positional argument
    results = graph(batches)

    # THEN dataclass fields bind to inputs by name
    expected = [b.x + b.y for b in batches]
    flat = next(iter(results.values()))
    for got, exp in zip(flat, expected):
        assert torch.allclose(got, exp)


def test_node_ref_unknown_module_raises(model: Model) -> None:
    # GIVEN a graph and a module that is not part of it
    graph = model.to_graph_module()
    stranger = torch.nn.Linear(3, 3)

    # WHEN we look up a NodeRef for the foreign module
    # THEN node_ref raises (the module has no node in the graph)
    with pytest.raises(ValueError, match="not found in Graphmodule"):
        graph.node_ref(stranger)


def test_add_input_duplicate_name_raises() -> None:
    # GIVEN a graph that already has an input named "x"
    graph = GraphModule()
    graph.add_input("x")

    # WHEN we add a second input with the same name
    # THEN it raises rather than silently shadowing the first
    with pytest.raises(ValueError, match="Duplicate input name"):
        graph.add_input("x")


def test_add_output_unknown_node_raises() -> None:
    # GIVEN a NodeRef that does not belong to the graph
    graph = GraphModule()
    foreign_ref = NodeRef(id=uuid.uuid4(), name="foreign")

    # WHEN we register it as an output
    # THEN it raises because the node is not in the graph
    with pytest.raises(ValueError, match="Unknown node name"):
        graph.add_output(foreign_ref)


def test_add_output_non_noderef_attribute_raises() -> None:
    # GIVEN an AttributeRef whose base resolves to an InputRef (not a NodeRef)
    graph = GraphModule()
    input_ref = graph.add_input("x")
    attr_of_input = input_ref[0]

    # WHEN we try to use it as a graph output
    # THEN it raises because outputs must resolve to a NodeRef
    with pytest.raises(ValueError, match="has to resolve to a NodeRef"):
        graph.add_output(attr_of_input)


def test_add_node_duplicate_id_raises() -> None:
    # GIVEN a graph with a node added under an explicit id
    graph = GraphModule()
    inp = graph.add_input("x")
    node_id = uuid.uuid4()
    graph.add_node("first", torch.nn.Identity(), [inp], node_id=node_id)

    # WHEN we add another node reusing that id
    # THEN it raises rather than overwriting the existing node
    with pytest.raises(ValueError, match="Duplicate node id"):
        graph.add_node("second", torch.nn.Identity(), [inp], node_id=node_id)


def test_add_node_keeps_the_name_of_the_first_node_of_a_module() -> None:
    # GIVEN a graph with a node that runs a linear layer
    graph = GraphModule()
    inp = graph.add_input("x")
    linear = torch.nn.Linear(2, 2)
    first = graph.add_node("linear", linear, [inp])

    # WHEN a second node runs the same layer
    graph.add_node("linear@1", linear, [first])

    # THEN the layer has one name, so each of its tensors has one `state_dict` key
    assert list(graph.state_dict()) == ["linear.weight", "linear.bias"]


def test_add_node_keeps_the_name_of_a_module_that_the_graph_holds() -> None:
    # GIVEN a graph that holds a block of two linear layers before its first node
    graph = GraphModule()
    inp = graph.add_input("x")
    block = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    graph.add_module("block", block)

    # WHEN nodes with other names run the block and one of its layers
    first = graph.add_node("first", block, [inp])
    graph.add_node("second", block[0], [first])

    # THEN the block and its layers keep their names
    assert list(graph.state_dict()) == [
        "block.0.weight",
        "block.0.bias",
        "block.1.weight",
        "block.1.bias",
    ]


def test_add_node_keeps_the_name_of_the_module_of_an_earlier_node_for_its_children() -> None:
    # GIVEN a graph with a node that runs a block of two linear layers
    graph = GraphModule()
    inp = graph.add_input("x")
    block = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    first = graph.add_node("block", block, [inp])

    # WHEN a second node runs one layer of the block
    graph.add_node("layer", block[1], [first])

    # THEN the layer keeps its name in the block
    assert [name for name, _ in graph.named_modules()] == ["", "block", "block.0", "block.1"]


def test_add_node_keeps_the_name_of_a_module_that_the_graph_got_after_its_first_node() -> None:
    # GIVEN a graph with a node, that then gets a linear layer
    graph = GraphModule()
    inp = graph.add_input("x")
    first = graph.add_node("identity", torch.nn.Identity(), [inp])
    linear = torch.nn.Linear(2, 2)
    graph.add_module("linear", linear)

    # WHEN a node with another name runs the layer
    graph.add_node("second", linear, [first])

    # THEN the layer keeps its name
    assert list(graph.state_dict()) == ["linear.weight", "linear.bias"]


def test_add_node_registers_a_module_that_the_graph_no_longer_holds() -> None:
    # GIVEN a graph with a node that runs a linear layer, and the layer is then removed
    graph = GraphModule()
    inp = graph.add_input("x")
    linear = torch.nn.Linear(2, 2)
    first = graph.add_node("linear", linear, [inp])
    del graph.linear

    # WHEN a second node runs the layer
    graph.add_node("again", linear, [first])

    # THEN the layer gets the name of the second node
    assert list(graph.state_dict()) == ["again.weight", "again.bias"]


def test_add_node_removes_the_name_of_a_module_that_the_module_of_a_later_node_holds() -> None:
    # GIVEN a graph with a node that runs one linear layer of a block
    graph = GraphModule()
    inp = graph.add_input("x")
    block = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    first = graph.add_node("layer", block[1], [inp])

    # WHEN a second node runs the block
    graph.add_node("block", block, [first])

    # THEN the layer keeps only its name in the block
    assert list(graph.state_dict()) == [
        "block.0.weight",
        "block.0.bias",
        "block.1.weight",
        "block.1.bias",
    ]


def test_add_subgraph_without_outputs_raises() -> None:
    # GIVEN a subgraph that never declared an output
    graph = GraphModule()
    inp = graph.add_input("x")
    empty_subgraph = GraphModule()
    empty_subgraph.add_input("x")

    # WHEN we inline it
    # THEN it raises because there is nothing to wire as the fold's output
    with pytest.raises(ValueError, match="no output nodes"):
        graph.add_subgraph("sub", empty_subgraph, [inp])


def test_add_subgraph_wrong_input_count_raises() -> None:
    # GIVEN an Add subgraph that expects two inputs
    graph = GraphModule()
    inp = graph.add_input("x")

    # WHEN we inline it with only one positional arg
    # THEN it raises on the input-count mismatch
    with pytest.raises(ValueError, match="inputs"):
        graph.add_subgraph("add", Add().to_graph_module(), [inp])


def test_add_subgraph_unknown_kwarg_raises() -> None:
    # GIVEN an Add subgraph (inputs named "x" and "y")
    graph = GraphModule()
    inp = graph.add_input("x")

    # WHEN we bind a keyword that is not one of its inputs
    # THEN it raises naming the offending kwarg
    with pytest.raises(ValueError, match="does not have input 'z'"):
        graph.add_subgraph("add", Add().to_graph_module(), [inp], {"z": Const(1.0)})


def test_add_subgraph_duplicate_binding_raises() -> None:
    # GIVEN an Add subgraph where "x" is already bound positionally
    graph = GraphModule()
    inp = graph.add_input("x")

    # WHEN we also bind "x" as a keyword (so "x" gets two values, "y" none)
    # THEN it raises on the duplicate binding for "x"
    with pytest.raises(ValueError, match="duplicate binding for 'x'"):
        graph.add_subgraph("add", Add().to_graph_module(), [inp], {"x": Const(1.0)})


def test_ancestors_strict_no_path_reports_not_reached(model: Model) -> None:
    # GIVEN two real nodes where the stop lies downstream of the target
    graph = model.to_graph_module()
    sigmoid = graph.node_ref(graph.get_submodule("sigmoid"))
    residual_1_linear = graph.node_ref(model.residual_1.linear)

    # WHEN we ask for the strict path with stop downstream of target
    nodes, reached = ancestors(graph, residual_1_linear, stop=sigmoid, strict=True)

    # THEN no path exists
    assert reached is False
    assert nodes == set()


def test_ancestors_strict_and_nonstrict() -> None:
    # GIVEN a join node fed by two branches: src -> mid -> dst, and other -> dst
    graph = GraphModule()
    x = graph.add_input("x")
    y = graph.add_input("y")
    src = graph.add_node("src", torch.nn.Identity(), [x])
    mid = graph.add_node("mid", torch.nn.Identity(), [src])
    other = graph.add_node("other", torch.nn.Identity(), [y])
    dst = graph.add_node("dst", Add(), [mid, other])
    graph.add_output(dst)

    # WHEN non-strict: full closure includes the off-path branch
    closure, _ = ancestors(graph, dst, stop=src)
    assert closure == {src, mid, dst, other}

    # WHEN strict: only nodes on a src -> dst path
    on_path, reached = ancestors(graph, dst, stop=src, strict=True)
    assert reached is True
    assert on_path == {src, mid, dst}


def test_descendants_strict_no_path_reports_not_reached(model: Model) -> None:
    # GIVEN two real nodes where the stop lies upstream of the target
    graph = model.to_graph_module()
    sigmoid = graph.node_ref(graph.get_submodule("sigmoid"))
    residual_1_linear = graph.node_ref(model.residual_1.linear)

    # WHEN we ask for the strict path with stop upstream of target
    nodes, reached = descendants(graph, sigmoid, stop=residual_1_linear, strict=True)

    # THEN no path exists
    assert reached is False
    assert nodes == set()


def test_descendants_strict_and_nonstrict() -> None:
    # GIVEN a fork node feeding two branches: src -> mid -> dst, and src -> other
    graph = GraphModule()
    x = graph.add_input("x")
    src = graph.add_node("src", torch.nn.Identity(), [x])
    mid = graph.add_node("mid", torch.nn.Identity(), [src])
    other = graph.add_node("other", torch.nn.Identity(), [src])
    dst = graph.add_node("dst", torch.nn.Identity(), [mid])
    graph.add_output(dst)
    graph.add_output(other)

    # WHEN non-strict: full closure includes the off-path branch
    closure, _ = descendants(graph, src, stop=dst)
    assert closure == {src, mid, dst, other}

    # WHEN strict: only nodes on a src -> dst path
    on_path, reached = descendants(graph, src, stop=dst, strict=True)
    assert reached is True
    assert on_path == {src, mid, dst}


def test_topological_sort_with_closure() -> None:
    # GIVEN a chain a -> b -> c -> d
    graph = GraphModule()
    inp = graph.add_input("x")
    a = graph.add_node("a", torch.nn.Identity(), [inp])
    b = graph.add_node("b", torch.nn.Identity(), [a])
    c = graph.add_node("c", torch.nn.Identity(), [b])
    d = graph.add_node("d", torch.nn.Identity(), [c])
    graph.add_output(d)

    # WHEN we sort a closed subset
    result = topological_sort(graph, {d, b, c})
    assert result == [b, c, d]


def test_topological_sort_closure_rejects_non_leaf_nodes() -> None:
    # GIVEN a graph holding a fold (non-leaf) node alongside its leaves
    residual = Residual()
    graph = GraphModule()
    inp = graph.add_input("x")
    (out,) = graph.add_subgraph("res", residual.to_graph_module(), [inp], original_module=residual)
    assert isinstance(out, NodeRef)
    graph.add_output(out)
    (fold,) = (graph._node_refs[fold_id] for fold_id in graph._fold_ids)

    # WHEN the closure contains the fold node
    # THEN topological_sort rejects it
    with pytest.raises(ValueError, match="non-leaf nodes"):
        topological_sort(graph, {out, fold})


def test_topological_sort_circular_dependency_raises() -> None:
    # GIVEN a graph with two nodes wired into a dependency cycle
    graph = GraphModule()
    inp = graph.add_input("x")
    a = graph.add_node("a", torch.nn.Identity(), [inp])
    b = graph.add_node("b", torch.nn.Identity(), [a])
    # Force a cycle: rebind node "a" so it also depends on "b".
    graph._nodes[a.id] = dataclasses.replace(graph._nodes[a.id], args=[inp, b])

    # WHEN we topologically sort the leaves
    # THEN the cycle is detected
    with pytest.raises(ValueError, match="Circular dependency"):
        topological_sort(graph)


def test_find_cycle() -> None:
    # GIVEN an acyclic graph
    a, b, c = (NodeRef(id=uuid.uuid4(), name=n) for n in ("a", "b", "c"))
    assert find_cycle({a: {b}, b: {c}, c: set()}) is None

    # GIVEN a cyclic graph a -> b -> c -> a
    edges = {a: {b}, b: {c}, c: {a}}
    cycle = find_cycle(edges)
    assert cycle is not None
    assert cycle[0] == cycle[-1]
    assert set(cycle) == {a, b, c}


def test_remap_subgraph_reference_unknown_ref_type_raises() -> None:
    # GIVEN a _BaseRef subclass that is none of NodeRef/InputRef/Const/AttributeRef
    class _UnknownRef(_BaseRef):
        pass

    unknown = _UnknownRef()

    # WHEN remapping it
    # THEN the match's exhaustiveness guard fires
    with pytest.raises(AssertionError, match="Unexpected reference type"):
        remap_subgraph_reference(unknown, {}, {}, "")


def test_input_ref_and_const_repr() -> None:
    # GIVEN an InputRef and a Const
    input_ref = InputRef(id=uuid.uuid4(), name="x")
    const = Const(value=42)

    # WHEN we repr them
    # THEN the representations surface the name / value
    assert repr(input_ref) == "InputRef(x)"
    assert repr(const) == "Const(42)"


def test_reduce_resolution_keeps_the_folds_that_enclose_a_target(
    two_layer_model: TwoLayerModel,
) -> None:
    # GIVEN a 2-layer model with a leaf target inside layer_0.attn
    model = two_layer_model
    graph = model.to_graph_module()
    specs = [make_spec(region=model.layer_0.attn.q_proj, fn=noop)]

    # WHEN we reduce with that spec
    reduced, _ = reduce_resolution(graph, specs)

    # THEN the opened folds stay in the hierarchy, and only they
    folds = {reduced._nodes[fold_id].target for fold_id in reduced._fold_ids}
    assert folds == {model.layer_0, model.layer_0.attn}

    # THEN every node keeps its enclosing fold, so a leaf names layer_0 through layer_0.attn
    def parent_of(module: torch.nn.Module) -> object:
        parent = reduced.node(reduced.node_ref(module)).parent
        return None if parent is None else reduced.node(parent).target

    assert parent_of(model.layer_0.attn.q_proj) is model.layer_0.attn
    assert parent_of(model.layer_0.attn) is model.layer_0
    assert parent_of(model.layer_0.mlp) is model.layer_0
    assert parent_of(model.layer_0) is None
    assert parent_of(model.layer_1) is None


def test_reduce_resolution_keeps_the_call_of_each_retained_fold(
    two_layer_model: TwoLayerModel,
) -> None:
    # GIVEN a 2-layer model with a leaf target inside layer_1.attn
    model = two_layer_model
    graph = model.to_graph_module()
    specs = [make_spec(region=model.layer_1.attn.q_proj, fn=noop)]

    # WHEN we reduce with that spec
    reduced, _ = reduce_resolution(graph, specs)

    # THEN the retained folds read the output of the coarse layer_0 call
    layer_0 = reduced.node_ref(model.layer_0)
    for fold in (model.layer_1, model.layer_1.attn):
        assert tuple(reduced.node(reduced.node_ref(fold)).args) == (layer_0,)

    # AND only the leaves read it, not the folds
    readers = {reduced.node(reader).target for reader, _, _ in reduced.readers(layer_0)}
    attn = model.layer_1.attn
    assert readers == {attn.q_proj, attn.k_proj, attn.v_proj}


def test_reduce_resolution_exports_retained_fold_inputs_inside_a_span(
    two_layer_model: TwoLayerModel,
) -> None:
    # GIVEN a span that consumes the input of the retained MLP fold
    model = two_layer_model
    graph = model.to_graph_module()
    specs = [
        make_spec(region=Span(start=model.layer_0.attn.out_proj, end=model.layer_0.mlp.up), fn=noop)
    ]
    x = torch.randn(1, 8)

    # WHEN reducing the graph without checkpointing
    reduced, remapped = reduce_resolution(graph, specs)

    # THEN the original forward result is preserved
    torch.testing.assert_close(reduced(x), model(x))

    # AND the retained fold reads its original input from an extra subgraph output
    subgraph = remapped[0].region
    assert isinstance(subgraph, GraphModule)
    original_input = graph.node_ref(model.layer_0.attn.out_proj)
    output_index = subgraph._outputs.index(original_input)
    subgraph_ref = reduced.node_ref(subgraph)
    fold = reduced.node(reduced.node_ref(model.layer_0.mlp))
    assert fold.args == (subgraph_ref[output_index],)


def test_readers_at_fold_resolution_give_the_fold_arguments() -> None:
    # GIVEN a decoder layer whose attention fold reads the graph input
    model = DecoderLayer()
    graph = model.to_graph_module()
    x = graph._inputs["x"]
    attn = graph.node_ref(model.attn)

    # WHEN we ask for the readers of the input, with and without the fold
    leaf_readers = {graph.node(reader).target for reader, _, _ in graph.readers(x)}
    fold_readers = graph.readers(x, folds=[attn])

    # THEN the leaves inside the fold read it by default
    assert leaf_readers == {model.attn.q_proj, model.attn.k_proj, model.attn.v_proj}

    # AND at fold resolution, the fold reads it once, as its argument
    assert fold_readers == [(attn, 0, x)]


def test_readers_at_fold_resolution_keep_the_leaves_of_a_fold_that_encloses_the_value() -> None:
    # GIVEN a value inside the attention fold
    model = DecoderLayer()
    graph = model.to_graph_module()
    attn = graph.node_ref(model.attn)
    q_proj = graph.node_ref(model.attn.q_proj)

    # WHEN we ask for its readers at the resolution of that fold
    # THEN they are the leaves inside the fold
    assert graph.readers(q_proj, folds=[attn]) == graph.readers(q_proj)


def test_readers_at_fold_resolution_reject_a_read_that_is_not_a_fold_argument() -> None:
    # GIVEN a node inside the MLP fold that reads a value inside the attention fold
    model = DecoderLayer()
    graph = model.to_graph_module()
    mlp = graph.node_ref(model.mlp)
    q_proj = graph.node_ref(model.attn.q_proj)
    graph.add_node("extra", torch.nn.Identity(), [q_proj], parent=mlp)

    # WHEN we ask for the readers of that value at the resolution of the MLP fold
    # THEN the fold cannot read it, because no argument of the fold is that value
    with pytest.raises(ValueError, match="not an argument of the fold"):
        graph.readers(q_proj, folds=[mlp])


def test_replace_all_uses_with_replaces_the_args_and_the_fold_bindings() -> None:
    # GIVEN a fold whose leaf reads a marker, given to the fold as an argument
    subgraph = GraphModule()
    sub_x, sub_device = subgraph.add_input("x"), subgraph.add_input("device")
    ones = subgraph.add_node(
        "ones", torch.ones_like, [sub_x], {"device": sub_device}, op=Op.call_function
    )
    subgraph.add_output(ones)
    graph = GraphModule()
    x = graph.add_input("x")
    marker = Const(None)
    (out,) = graph.add_subgraph("fold", subgraph, [x, marker], original_module=torch.nn.Module())
    assert isinstance(out, NodeRef)
    graph.add_output(out)
    device = graph.add_node("device", torch.nn.Identity(), [x])

    # WHEN we replace the marker with the device node
    graph.replace_all_uses_with(marker, device)

    # THEN the leaf and the fold binding read the device node, and no node reads the marker
    (fold_id,) = graph._fold_ids
    assert graph._fold_bindings[fold_id] == (x, device)
    assert graph.node(out).kwargs == {"device": device}
    for node in graph._nodes.values():
        assert marker not in (*node.args, *node.kwargs.values())
