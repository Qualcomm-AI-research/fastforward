# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import ast

import fastforward as ff
import pytest
import syrupy


def _autoquantize_str(input: str, as_module: bool = False, use_type_inference: bool = False) -> str:
    autoquant_result = ff.testing.autoquant.autoquantize_str(
        input, as_module=as_module, as_cst=False, use_type_inference=use_type_inference
    )
    assert isinstance(autoquant_result, str)
    return autoquant_result


@pytest.mark.slow
def test_raise(snapshot: syrupy.assertion.SnapshotAssertion) -> None:
    # Autoquant for `raise` behaves similarly to `return`. I.e., no new
    # quantizer should be introduced after 'resetting the quantization status'.
    # In the case below, the assignment to `x` in the if branch is not 'live'
    # after the raise statement. Hence, no quantization calls must be
    # introduced due to the multiplication in the final return statement.
    input = """
    def my_function(self, x: torch.Tensor) -> torch.Tensor:
        if True:
            x = some_function(x) # reset quantization status
            raise ValueError("msg")
        return x * x
    """
    result = _autoquantize_str(input)
    assert snapshot == result


@pytest.mark.slow
def test_autoquant_ignore_annotations(snapshot: syrupy.assertion.SnapshotAssertion) -> None:
    # Autoquant must ignore all annotations and leave them unchanged.
    input = """
    def my_func_with_annotations(self, x: int | float, y: float | int) -> str | bool:
        z: str | bool = y | x
        return z
    """
    result = _autoquantize_str(input, use_type_inference=True)
    assert snapshot == result


@pytest.mark.slow
def test_autoquant_preserves_tensor_bound_type_variable() -> None:
    """Quantize tensor operations whose operand is annotated with a type variable."""
    # GIVEN a Tensor-bound type variable used as a multiplication operand.
    input = """
    import torch
    from typing import TypeVar

    T = TypeVar("T", bound=torch.Tensor)

    def forward(self, x: T):
        return x * 2
    """

    # WHEN the selected type backend informs quantizer insertion.
    result = _autoquantize_str(input, use_type_inference=True)

    # THEN both the tensor input and multiplication output retain their quantizers.
    assert "x = self.quantizer_x(x)" in result
    assert "fastforward.nn.functional.mul" in result
    assert "output_quantizer=self.quantizer_mul" in result
    assert result.count("self.quantizer_") == 2


@pytest.mark.slow
def test_autoquant_skip_isolation_for_if_expr(snapshot: syrupy.assertion.SnapshotAssertion) -> None:
    # Autoquant must not isolate expressions in the `body` or `orelse` of an
    # if-expression since isolation would lead to unnecessary compute (i.e.,
    # both branches are evaluated).
    input = """
    def my_func_with_annotations(self, x: Tensor, y: Tensor, flag: bool) -> Tensor:
        out = x + y if flag else y - x
        return out
    """
    result = _autoquantize_str(input)
    assert snapshot == result


@pytest.mark.slow
@pytest.mark.parametrize(
    ("input", "use_type_inference"),
    [
        pytest.param(
            """
            def forward(self, x: torch.Tensor, idx: int) -> torch.Tensor:
                y = x + 1
                z = y[idx] * 0 + y
                return z
            """,
            False,
            id="subscript_load_before_assignment",
        ),
        pytest.param(
            """
            def forward(self, image_flags: list[int], lengths: torch.Tensor):
                valid_mask = []
                for flag, length in zip(image_flags, lengths):
                    valid_mask.extend([flag] * length)
                return valid_mask
            """,
            False,
            id="loop_list_load_before_assignment",
        ),
        pytest.param(
            """
            def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
                selected_W = self.W[cat_ids]
                selected_b = self.b[cat_ids]
                return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)
            """,
            True,
            id="selected_b_unsqueeze_load_before_assignment_with_type_inference",
        ),
    ],
)
def test_autoquant_load_before_assignment(
    snapshot: syrupy.assertion.SnapshotAssertion,
    input: str,
    use_type_inference: bool,
) -> None:
    """Verifies autoquant can emit quantized expressions that read local variables before assignment."""
    result = _autoquantize_str(input, use_type_inference=use_type_inference)

    ast.parse(result)
    assert snapshot == result


@pytest.mark.slow
@pytest.mark.parametrize(
    "input",
    [
        pytest.param(
            """
            def forward(self, values: list[tuple[int, int]], b: torch.Tensor):
                hw_list = []
                for x, y in values:
                    hw_list.extend([(x, y)] * b + [(x, y)] * b)
                return hw_list
            """,
            id="loop_tuple_shared_quantized_value",
        ),
        pytest.param(
            """
            def forward(self, x: torch.Tensor, idx: int) -> torch.Tensor:
                y = x + 1
                a = y[idx] * 2
                b = y[idx] * 3
                return a + b
            """,
            id="repeated_subscript_shared_quantized_value",
        ),
    ],
)
def test_autoquant_shared_quantized_value(
    snapshot: syrupy.assertion.SnapshotAssertion,
    input: str,
) -> None:
    result = _autoquantize_str(input)

    ast.parse(result)
    assert snapshot == result


@pytest.mark.slow
@pytest.mark.parametrize(
    "input",
    [
        pytest.param(
            """
            def forward(self, xs: list[torch.Tensor], ys: list[torch.Tensor]) -> list[torch.Tensor]:
                return [x + y for x, y in zip(xs, ys)]
            """,
            id="comprehension_fallback",
        ),
        pytest.param(
            """
            def forward(self, x: torch.Tensor, y: torch.Tensor, flag: bool):
                return x if flag and y.sum() > 0 else y
            """,
            id="boolean_and_fallback",
        ),
    ],
)
def test_autoquant_unsupported_contexts_fallback_inline(
    snapshot: syrupy.assertion.SnapshotAssertion, input: str
) -> None:
    # These expression contexts cannot always be safely rewritten via explicit
    # hoisted temporaries while preserving evaluation semantics.
    result = _autoquantize_str(input)
    ast.parse(result)
    assert snapshot == result


@pytest.mark.slow
def test_autoquant_translates_like_ops_and_creates_output_quantizers() -> None:
    # GIVEN code that constructs tensors with the torch *_like factories
    input = """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.ones_like(x)
        b = torch.zeros_like(x)
        c = torch.full_like(x, 5.0)
        d = torch.empty_like(x)
        return a
    """

    # WHEN autoquant processes the function
    result = _autoquantize_str(input)
    ast.parse(result)

    # THEN each torch.*_like call is rewritten to its ff.nn.functional equivalent
    # with a freshly created output_quantizer (like every other quantized op).
    assert (
        "fastforward.nn.functional.ones_like(x, output_quantizer=self.quantizer_ones_like)"
        in result
    )
    assert (
        "fastforward.nn.functional.zeros_like(x, output_quantizer=self.quantizer_zeros_like)"
        in result
    )
    assert (
        "fastforward.nn.functional.full_like(x, 5.0, output_quantizer=self.quantizer_full_like)"
        in result
    )
    assert (
        "fastforward.nn.functional.empty_like(x, output_quantizer=self.quantizer_empty_like)"
        in result
    )
    assert "torch.ones_like" not in result
    assert "torch.zeros_like" not in result
    assert "torch.full_like" not in result
    assert "torch.empty_like" not in result


@pytest.mark.slow
@pytest.mark.parametrize("use_type_inference", [False, True])
def test_autoquant_replaces_cat_exp_sin_cos_rms_norm(use_type_inference: bool) -> None:
    # Regression test for issue #563: autoquant left torch.cat / torch.exp /
    # torch.sin / torch.cos / torch.rms_norm unreplaced.  torch.exp/sin/cos/
    # rms_norm were missing from the operator registry; torch.cat was present
    # but not marked as a replacement candidate under type inference because
    # its first argument is `list[Tensor]` (not `Tensor`) and the second-chance
    # pass filtered out C-implemented builtins.
    #
    # GIVEN a function that uses each of these ops on tensor(-like) arguments
    input = """
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        a = torch.exp(x)
        b = torch.sin(x)
        c = torch.cos(x)
        d = torch.cat([a, b, c], dim=-1)
        return torch.rms_norm(d, (4,), w)
    """

    # WHEN autoquant processes the function
    result = _autoquantize_str(input, use_type_inference=use_type_inference)
    ast.parse(result)

    # THEN each call is rewritten to its ff.nn.functional equivalent with a
    # freshly created output_quantizer, and no bare torch.<op> call remains.
    for op in ("exp", "sin", "cos", "cat", "rms_norm"):
        expected_call = f"fastforward.nn.functional.{op}("
        expected_kwarg = f"output_quantizer=self.quantizer_{op}"
        assert expected_call in result, f"{op!r} was not replaced. Full output:\n{result}"
        assert expected_kwarg in result, (
            f"{op!r} was replaced without an output_quantizer. Full output:\n{result}"
        )
        assert f"torch.{op}(" not in result, (
            f"bare torch.{op} call still present. Full output:\n{result}"
        )
