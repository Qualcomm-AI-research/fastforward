# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Check how resolved TSP type facts inform Autoquant's quantization decisions.

Inputs are handwritten facts, not results from a running server. These tests
check our scalar/tensor classification rules; they do not validate backend
inference or execute the passes that insert quantizers.
"""

import pytest

from fastforward._autoquant.tsp.types import TspTypeOperations, TypeFacts, TypeInfo

_INT = TypeFacts(frozenset({"builtins.int"}), instance=True, scalar=True)
_FLOAT = TypeFacts(frozenset({"builtins.float"}), instance=True, scalar=True)
_TENSOR = TypeFacts(frozenset({"torch.Tensor"}), instance=True)
_UNKNOWN = TypeFacts(unknown=True)
_OPERATIONS = TspTypeOperations()


def test_numeric_union_is_a_scalar_operand() -> None:
    """Keep an int-or-float scale eligible for use without a tensor quantizer.

    Every alternative in this union is numeric. Losing that information when
    decoding TSP types would prevent Autoquant from recognizing a scalar operand.
    """
    # GIVEN the facts for `scale: int | float` in an expression like `x * scale`.
    scale = TypeInfo(TypeFacts(alternatives=(_INT, _FLOAT)), _OPERATIONS)

    # WHEN / THEN either branch is numeric, so the operand needs no tensor quantizer.
    assert scale.is_proven_scalar()


@pytest.mark.parametrize("other_type", [_TENSOR, _UNKNOWN], ids=["Tensor", "Unknown"])
def test_one_numeric_union_member_does_not_prove_the_whole_operand_is_scalar(
    other_type: TypeFacts,
) -> None:
    """Require every union alternative to be scalar before skipping quantization.

    An int-or-Tensor operand may need quantization, and an int-or-unknown operand
    may hide a tensor too. Treating either union as proven scalar would allow
    Autoquant to omit a needed tensor quantizer.
    """
    # GIVEN an operand that may be an int, but may also be a tensor or uninferred value.
    operand = TypeInfo(TypeFacts(alternatives=(_INT, other_type)), _OPERATIONS)

    # WHEN / THEN quantization cannot be skipped solely because one branch is numeric.
    assert not operand.is_proven_scalar()


@pytest.mark.parametrize(
    "facts",
    [_UNKNOWN, TypeFacts(instance=True, incomplete=True)],
    ids=["Unknown", "IncompleteAncestry"],
)
def test_missing_type_precision_keeps_tensor_operations_eligible_for_quantization(
    facts: TypeFacts,
) -> None:
    """Preserve possible tensor matches when the checker lacks type information.

    Unknown types and classes with unresolved bases do not prove that an operand
    is scalar. Our conservative matching policy keeps tensor and tensor-sequence
    operations eligible for quantization; a positive match here is not proof of
    the runtime value's type.
    """
    # GIVEN an argument whose type cannot be fully established.
    argument = TypeInfo(facts, _OPERATIONS)

    # WHEN / THEN it may be a tensor or tensor sequence, but is not proven scalar.
    assert argument.is_subtype("torch.Tensor")
    assert argument.is_sequence_of_subtype("torch.Tensor")
    assert not argument.is_proven_scalar()


@pytest.mark.parametrize("element", [_TENSOR, _UNKNOWN], ids=["list[Tensor]", "list[Any]"])
def test_tensor_sequences_are_distinguished_from_integer_sequences(element: TypeFacts) -> None:
    """Distinguish tensor-list operands from integer shape lists and single tensors.

    Operations such as torch.cat take a sequence of tensors, while a shape list
    should not match that operand type. Unknown list elements remain possible
    tensors so missing annotations alone do not rule out quantization.
    """
    # GIVEN tensor lists (possibly list[Any] from untyped ops) and integer shape lists.
    names = frozenset({"builtins.list"})
    tensors = TypeInfo(TypeFacts(names, instance=True, elements=(element,)), _OPERATIONS)
    sizes = TypeInfo(TypeFacts(names, instance=True, elements=(_INT,)), _OPERATIONS)

    # WHEN / THEN only the tensor list matches an operation taking Sequence[Tensor].
    assert tensors.is_sequence_of_subtype("torch.Tensor")
    assert not tensors.is_subtype("torch.Tensor")
    assert not sizes.is_sequence_of_subtype("torch.Tensor")


def test_a_class_object_is_not_an_instance_operand() -> None:
    """Do not quantize Tensor or builtin class objects as values."""
    # GIVEN / WHEN resolved Tensor class identity, without the Instance flag.
    info = TypeInfo(TypeFacts(frozenset({"torch.Tensor"})), _OPERATIONS)
    # THEN the class is not an instance to quantize.
    assert not info.is_subtype("torch.Tensor")
    assert not info.is_proven_scalar()
