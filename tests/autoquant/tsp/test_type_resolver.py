# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Check how handwritten TSP replies resolve into type facts.

Replies are TSP 0.4 excerpts with only the fields the resolver reads. The
query mock stands in for the server's types of class base expressions.
"""

from typing import Any
from unittest.mock import Mock

import pytest

from fastforward._autoquant.tsp.type_resolver import (
    ClassBase,
    ClassIdentity,
    ClassSource,
    TypeResolver,
    class_identity,
    class_source,
)
from fastforward._autoquant.tsp.types import TspTypeOperations, TypeInfo
from libcst.metadata import CodePosition, CodeRange

_URI = "file:///model.py"
_OPERATIONS = TspTypeOperations()


def class_type(uri: str, name: str, line: int = 0, flags: int = 2) -> dict[str, Any]:
    """Construct a regular class declaration whose name starts at column 6."""
    return {
        "kind": 3,
        "flags": flags,
        "declaration": {
            "kind": 0,
            "category": 6,
            "name": name,
            "node": {
                "uri": uri,
                "range": {
                    "start": {"line": line, "character": 6},
                    "end": {"line": line, "character": 6 + len(name)},
                },
            },
        },
    }


def identity(typ: dict[str, Any]) -> ClassIdentity:
    """Return the identity of a declaration that the test knows is complete."""
    result = class_identity(typ)
    assert result is not None
    return result


_TENSOR = class_type("file:///torch.pyi", "Tensor")
_INT = class_type("file:///builtins.pyi", "int")
_LIST = class_type("file:///builtins.pyi", "list", line=1)
_TUPLE = class_type("file:///builtins.pyi", "tuple", line=2)
_KNOWN_CLASSES = {
    "torch.Tensor": identity(_TENSOR),
    "builtins.int": identity(_INT),
    "builtins.list": identity(_LIST),
    "builtins.tuple": identity(_TUPLE),
}


def resolve(typ: dict[str, Any], query: Mock | None = None, source: str | None = None) -> TypeInfo:
    """Resolve a reply against _KNOWN_CLASSES, with `source` as the text of _URI."""
    resolver = TypeResolver(
        query or Mock(return_value=None),
        lambda uri: source if uri == _URI else None,
        _KNOWN_CLASSES,
    )
    return TypeInfo(resolver.resolve(typ), _OPERATIONS)


def test_aliases_and_transitive_bases_resolve_by_declaration_identity() -> None:
    """Follow source base expressions, not the spelling of an imported alias."""
    # GIVEN Descendant(Child) and Child(Parent), where Parent is the actual Tensor.
    query = Mock(side_effect=[class_type(_URI, "Child", flags=1), _TENSOR])
    source = "class Child(Parent): pass\nclass Descendant(Child): pass\n"

    # WHEN the descendant's ancestors are collected.
    info = resolve(class_type(_URI, "Descendant", line=1), query, source)

    # THEN it is a Tensor, and the predicates need no further server calls.
    query.reset_mock()
    assert info.is_subtype("torch.Tensor")
    assert not info.is_proven_scalar()
    query.assert_not_called()


def test_same_named_class_in_another_file_does_not_match_tensor() -> None:
    """A short name must not replace resolved identity."""
    # GIVEN / WHEN an unrelated Tensor class without bases in the user's module.
    info = resolve(class_type(_URI, "Tensor"), source="class Tensor: pass\n")

    # THEN its actual declaration does not match the requested Tensor.
    assert not info.is_subtype("torch.Tensor")


def test_missing_source_may_derive_from_any_class() -> None:
    """Do not drop quantization when a class's bases cannot be inspected."""
    # GIVEN / WHEN a regular declaration whose source cannot be read.
    info = resolve(class_type("file:///missing.pyi", "Subclass"))

    # THEN it may be a Tensor, but it is not a proven scalar.
    assert info.is_subtype("torch.Tensor")
    assert not info.is_proven_scalar()


def test_specialized_base_resolves_through_its_unspecialized_class() -> None:
    """Query the base class object, which always has the base's declaration."""
    # GIVEN a class whose base is a specialized generic Tensor subclass.
    query = Mock(return_value=_TENSOR)

    # WHEN its ancestry is resolved.
    info = resolve(class_type(_URI, "Child"), query, "class Child(Parent[int]): pass\n")

    # THEN the base is queried once, at the unspecialized `Parent`.
    assert info.is_subtype("torch.Tensor")
    assert query.call_count == 1
    assert query.call_args.args[1].end.column == len("class Child(Parent")


def test_sequence_subclass_uses_the_element_types_of_its_base() -> None:
    """Element types of a sequence base apply to its subclasses."""
    # GIVEN Tensors(list[Tensor]), where the specialized base reports its type argument.
    specialized = {**_LIST, "flags": 1, "typeArgs": [_TENSOR]}
    query = Mock(side_effect=[_LIST, specialized])

    # WHEN / THEN the subclass is a sequence of tensors.
    info = resolve(class_type(_URI, "Tensors"), query, "class Tensors(list[Tensor]): pass\n")
    assert info.is_sequence_of_subtype("torch.Tensor")
    assert not info.is_subtype("torch.Tensor")


def test_special_form_base_ends_the_ancestry() -> None:
    """A typing special-form base needs identity, not a class definition."""
    # GIVEN a generic class based on the actual Protocol declaration.
    protocol = class_type("file:///typing.pyi", "Protocol", flags=1)
    resolver = TypeResolver(
        Mock(return_value=protocol),
        lambda uri: "class Child(Protocol[T]): pass\n",
        {"typing.Protocol": identity(protocol)},
    )

    # WHEN / THEN the complete ancestry excludes Tensor.
    info = TypeInfo(resolver.resolve(class_type(_URI, "Child")), _OPERATIONS)
    assert not info.is_subtype("torch.Tensor")
    assert not info.is_sequence_of_subtype("torch.Tensor")
    assert not info.is_proven_scalar()


@pytest.mark.parametrize(
    ("container", "element", "expected"),
    [(_TUPLE, _TENSOR, True), (_TUPLE, _INT, False), (_LIST, _TENSOR, False)],
    ids=["tuple[Tensor, ...]", "tuple[int, ...]", "list[Tensor, ...]"],
)
def test_tuple_ellipsis_denotes_repetition_instead_of_an_element_type(
    container: dict[str, Any], element: dict[str, Any], expected: bool
) -> None:
    """Only a tuple's trailing ellipsis repeats the preceding element type."""
    # GIVEN / WHEN container arguments containing a trailing ellipsis.
    info = resolve({**container, "typeArgs": [element, {"kind": 0, "name": "ellipsis"}]})

    # THEN only tuple[Tensor, ...] is a sequence of tensors.
    assert info.is_sequence_of_subtype("torch.Tensor") is expected


@pytest.mark.parametrize(
    ("literal", "names"),
    [(True, {"builtins.bool", "builtins.int"}), (1, {"builtins.int"}), ("text", {"builtins.str"})],
)
def test_literals_resolve_to_builtin_classes(literal: object, names: set[str]) -> None:
    """Literal replies carry a value instead of a declaration."""
    # GIVEN / WHEN an instance literal reply.
    info = resolve({"kind": 3, "flags": 10, "literalValue": literal})

    # THEN it derives from the builtin classes of its value.
    assert all(info.is_subtype(name) for name in names)
    assert info.is_proven_scalar() is (not isinstance(literal, str))


def test_recursive_type_references_cannot_prove_scalar_membership() -> None:
    """Resolve IDs within a snapshot without recursing forever on a cycle."""
    # GIVEN a recursive union containing a scalar and a reference to itself.
    response = {
        "kind": 4,
        "id": 1,
        "subTypes": [
            {"kind": 3, "flags": 10, "literalValue": 1},
            {"kind": 9, "typeReferenceId": 1},
        ],
    }

    # WHEN / THEN the cycle remains unproven rather than becoming scalar evidence.
    assert not resolve(response).is_proven_scalar()


def test_a_function_is_not_its_return_value() -> None:
    """A function returning a scalar is neither a scalar nor a tensor operand."""
    # GIVEN / WHEN a function reply with a literal return type.
    info = resolve({"kind": 2, "returnType": {"kind": 3, "flags": 10, "literalValue": 1}})

    # THEN the function itself is not an operand.
    assert not info.is_proven_scalar()
    assert not info.is_subtype("torch.Tensor")
    assert not info.is_sequence_of_subtype("torch.Tensor")


def test_type_variables_cannot_exclude_tensor_membership() -> None:
    """Keep quantizers when a type variable's bound is unavailable."""
    # GIVEN / WHEN a type variable reply without its bound.
    info = resolve({"kind": 6, "name": "T"})

    # THEN it may be a Tensor or sequence of tensors, but is not a proven scalar.
    assert info.is_subtype("torch.Tensor")
    assert info.is_sequence_of_subtype("torch.Tensor")
    assert not info.is_proven_scalar()


@pytest.mark.parametrize(
    "response",
    [
        {"kind": 8, "flags": 2, "stubContent": "class Tensor: ..."},
        {"kind": 3, "flags": 2, "declaration": {"name": "Tensor"}},
    ],
    ids=["synthesized", "name-only declaration"],
)
def test_instance_without_class_identity_may_derive_from_any_class(
    response: dict[str, Any],
) -> None:
    """A stub or a short name alone cannot establish the class's identity."""
    # GIVEN / WHEN an instance reply without a regular class declaration.
    info = resolve(response)

    # THEN it may be a Tensor, but it is not a proven scalar.
    assert info.is_subtype("torch.Tensor")
    assert not info.is_proven_scalar()


def test_class_lookup_uses_the_declaration_position() -> None:
    """Find a class by location even after non-ASCII text."""
    # GIVEN a class after a Unicode string on a preceding line.
    source = ClassSource('label = "😀"\nclass Child: pass\n')

    # WHEN / THEN lookup uses the declaration's exact coordinates.
    assert source.bases(ClassIdentity(_URI, "Child", 1, 6)) == ()
    assert source.bases(ClassIdentity(_URI, "Child", 0, 6)) is None


def test_base_ranges_count_characters_not_bytes() -> None:
    """Report base ranges in libcst columns after a non-ASCII class name."""
    # GIVEN a non-ASCII class name before a plain and a specialized base.
    source = ClassSource("class Ä(Parent, Box[int]): pass\n")

    # WHEN / THEN the ranges count characters, while `ast` reports UTF-8 bytes.
    def at(start: int, end: int) -> CodeRange:
        return CodeRange(CodePosition(1, start), CodePosition(1, end))

    assert source.bases(ClassIdentity(_URI, "Ä", 0, 6)) == (
        ClassBase(at(8, 14)),
        ClassBase(at(16, 19), at(16, 24)),
    )


def test_sources_are_parsed_once_per_text() -> None:
    """Share parsed sources across resolvers, and skip invalid ones."""
    # GIVEN / WHEN the same text is parsed twice.
    text = "class Shared: pass\n"

    # THEN the parsed source is reused, and invalid Python has no classes.
    assert class_source(text) is class_source(text)
    assert class_source("class (:\n") is None
