# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Type metadata shared by native and remote type-checker adapters."""

import dataclasses

from typing import Any, Protocol, TypeVar

_TypeT = TypeVar("_TypeT", contravariant=True)


class TypeOperations(Protocol[_TypeT]):
    """Interpret a backend's type representation without exposing it to passes."""

    def is_proven_scalar(self, typ: _TypeT) -> bool:
        """Return whether every possible value has a supported numeric type."""
        ...

    def is_subtype(self, typ: _TypeT, qualified_name: str) -> bool:
        """Check membership in the requested type."""
        ...

    def is_sequence_of_subtype(self, typ: _TypeT, qualified_name: str) -> bool:
        """Check membership in a sequence of the requested type."""
        ...


@dataclasses.dataclass
class TypeInfo:
    """Shared metadata with backend-specific type operations.

    The opaque type is retained for diagnostics. Transformation passes use
    the predicates, so a native checker can preserve its subtype semantics
    without serializing its internal objects into the TSP wire format.
    """

    typ: Any
    _operations: TypeOperations[Any] = dataclasses.field(repr=False)

    def is_proven_scalar(self) -> bool:
        """Return whether the backend has positive evidence of a scalar."""
        return self._operations.is_proven_scalar(self.typ)

    def is_subtype(self, qualified_name: str) -> bool:
        """Check whether the type is a subtype of the requested type."""
        return self._operations.is_subtype(self.typ, qualified_name)

    def is_sequence_of_subtype(self, qualified_name: str) -> bool:
        """Check whether the type is a sequence of the requested type."""
        return self._operations.is_sequence_of_subtype(self.typ, qualified_name)


@dataclasses.dataclass(frozen=True)
class TypeFacts:
    """The parts of a TSP type that the type predicates need.

    Attributes:
        names: Qualified names of the known classes that the type derives from.
        instance: Whether the type describes an instance rather than a class object.
        scalar: Whether the type is a numeric scalar.
        unknown: Whether the type is `Any` or unknown.
        alternatives: The members of a union type.
        elements: The element types of a sequence type.
        incomplete: Whether some class bases could not be resolved, so `names`
            may miss an ancestor.
    """

    names: frozenset[str] = frozenset()
    instance: bool = False
    scalar: bool = False
    unknown: bool = False
    alternatives: tuple["TypeFacts", ...] | None = None
    elements: tuple["TypeFacts", ...] | None = None
    incomplete: bool = False


class TspTypeOperations:
    """Evaluate type predicates on facts resolved from TSP replies.

    Unknown types and classes with unresolved bases may match any class, so
    both are treated as possible subtypes, but never as proven scalars.
    """

    def is_proven_scalar(self, typ: TypeFacts) -> bool:
        """Require positive numeric evidence for every union member."""
        if typ.alternatives is not None:
            return bool(typ.alternatives) and all(map(self.is_proven_scalar, typ.alternatives))
        return typ.instance and typ.scalar

    def is_subtype(self, typ: TypeFacts, qualified_name: str) -> bool:
        """Match the resolved ancestors of every union member."""
        if typ.alternatives is not None:
            return bool(typ.alternatives) and all(
                self.is_subtype(member, qualified_name) for member in typ.alternatives
            )
        if typ.unknown:
            return True
        return typ.instance and (qualified_name in typ.names or typ.incomplete)

    def is_sequence_of_subtype(self, typ: TypeFacts, qualified_name: str) -> bool:
        """Match the element types of every sequence union member."""
        if typ.alternatives is not None:
            return bool(typ.alternatives) and all(
                self.is_sequence_of_subtype(member, qualified_name) for member in typ.alternatives
            )
        if typ.unknown:
            return True
        if not typ.instance:
            return False
        if typ.elements is None:
            return typ.incomplete
        return all(self.is_subtype(element, qualified_name) for element in typ.elements)
