# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Resolve TSP type replies into facts about known classes.

TSP identifies a class only by its short name and the location of its
declaration. It reports neither the qualified name nor the bases. The resolver
reads each class definition and queries the type of every base expression,
until it reaches one of the known classes.

A declaration location does not tell which class it is: `torch.Tensor` is
declared as `Tensor` in `torch/_tensor.py`, and the path depends on the
environment and on whether the checker uses stubs. So the client first asks
the server where each of the KNOWN_CLASSES is declared, and the resolver
recognizes a known class when its declaration location matches exactly.
"""

import ast
import dataclasses
import enum
import hashlib
import warnings

from typing import Any, Callable, Mapping, NamedTuple, Sequence

from libcst.metadata import CodePosition, CodeRange

from fastforward._autoquant.tsp.types import TypeFacts


class TypeKind(enum.IntEnum):
    """TSP 0.4 `TypeKind` values used by the resolver."""

    BUILTIN = 0
    CLASS = 3
    UNION = 4
    TYPE_VAR = 6
    SYNTHESIZED = 8
    TYPE_REFERENCE = 9


class TypeFlags(enum.IntFlag):
    """TSP 0.4 `TypeFlags` values used by the resolver."""

    INSTANCE = 2
    LITERAL = 8


_REGULAR_DECLARATION = 0
_CLASS_DECLARATION_CATEGORY = 6

_NUMERIC = frozenset({"builtins.int", "builtins.float", "builtins.bool"})
_SEQUENCES = frozenset({
    "builtins.list",
    "builtins.tuple",
    "typing.Sequence",
    "collections.abc.Sequence",
})
# Ancestry stops at a known class, so bases between known classes are listed here.
_KNOWN_BASES = {"builtins.bool": frozenset({"builtins.int"})}

# The classes that type predicates ask about, by qualified name. The client
# locates their declarations once per server. `typing.Generic` and
# `typing.Protocol` are special forms without a class definition, so ancestry
# must stop at them.
KNOWN_CLASSES = (
    *sorted(_NUMERIC | _SEQUENCES),
    "builtins.str",
    "torch.Tensor",
    "typing.Generic",
    "typing.Protocol",
)

TypeQuery = Callable[[str, CodeRange], dict[str, Any] | None]


class ClassIdentity(NamedTuple):
    """The location of a class declaration, which distinguishes same-named classes."""

    uri: str
    name: str
    line: int
    character: int


def class_identity(typ: dict[str, Any]) -> ClassIdentity | None:
    """Return the identity of a class type's regular declaration."""
    declaration = typ.get("declaration") or {}
    if (
        declaration.get("kind") != _REGULAR_DECLARATION
        or declaration.get("category") != _CLASS_DECLARATION_CATEGORY
    ):
        return None
    node = declaration.get("node") or {}
    start = (node.get("range") or {}).get("start") or {}
    if not node.get("uri") or not declaration.get("name") or not start:
        return None
    return ClassIdentity(node["uri"], declaration["name"], start["line"], start["character"])


@dataclasses.dataclass(frozen=True)
class _Ancestry:
    names: frozenset[str]
    elements: tuple[TypeFacts, ...] | None = None
    incomplete: bool = False


_UNRESOLVED = _Ancestry(frozenset(), incomplete=True)


@dataclasses.dataclass(frozen=True)
class ClassBase:
    """A positional base of a class definition.

    Attributes:
        value: The range of the base class object, e.g. `Parent` in `Parent[int]`.
        specialization: The range of a subscripted base, e.g. `Parent[int]`.
    """

    value: CodeRange
    specialization: CodeRange | None = None


class ClassSource:
    """The positional bases of each class definition in a module.

    This uses `ast` rather than libcst, which is much slower on large stubs
    such as `builtins.pyi`. It keeps only base positions, not the source.
    """

    def __init__(self, text: str) -> None:
        """Parse the class definitions of the source text.

        Raises:
            SyntaxError: The text is not valid Python.
            ValueError: The text contains null bytes.
        """
        lines = text.split("\n")

        def position(line: int, offset: int) -> CodePosition:
            # `ast` offsets count UTF-8 bytes, libcst columns count characters.
            return CodePosition(line, len(lines[line - 1].encode()[:offset].decode()))

        def code_range(node: ast.expr) -> CodeRange:
            assert node.end_lineno is not None and node.end_col_offset is not None
            start = position(node.lineno, node.col_offset)
            return CodeRange(start, position(node.end_lineno, node.end_col_offset))

        with warnings.catch_warnings():
            # Library sources may contain invalid escape sequences.
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
        self._classes: dict[tuple[str, CodePosition], tuple[ClassBase, ...]] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            # The name follows the `class` keyword, which the node starts with.
            keyword = position(node.lineno, node.col_offset)
            column = lines[node.lineno - 1].find(node.name, keyword.column + len("class"))
            bases = tuple(
                ClassBase(code_range(base.value), code_range(base))
                if isinstance(base, ast.Subscript)
                else ClassBase(code_range(base))
                for base in node.bases
            )
            self._classes[node.name, CodePosition(node.lineno, column)] = bases

    def bases(self, identity: ClassIdentity) -> tuple[ClassBase, ...] | None:
        """Return the bases of the class whose name starts at the identity's position."""
        start = CodePosition(identity.line + 1, identity.character)
        return self._classes.get((identity.name, start))


# Parsed sources by text digest, shared by all resolvers. Each call starts a
# new server and resolver but reads the same library sources again.
_class_sources: dict[bytes, ClassSource | None] = {}


def class_source(text: str) -> ClassSource | None:
    """Return the parsed source text, or None if it is not valid Python."""
    key = hashlib.blake2b(text.encode(errors="surrogatepass"), digest_size=16).digest()
    if key not in _class_sources:
        try:
            _class_sources[key] = ClassSource(text)
        except (SyntaxError, ValueError):
            _class_sources[key] = None
    return _class_sources[key]


def _literal_facts(typ: dict[str, Any]) -> TypeFacts | None:
    flags = TypeFlags(typ.get("flags", 0))
    if TypeFlags.INSTANCE | TypeFlags.LITERAL not in flags:
        return None
    literal_names: dict[type, str] = {bool: "bool", int: "int", float: "float", str: "str"}
    name = literal_names.get(type(typ.get("literalValue")))
    if name is None:
        return None
    names = _with_known_bases({f"builtins.{name}"})
    return TypeFacts(names, instance=True, scalar=bool(names & _NUMERIC))


def _with_known_bases(names: set[str]) -> frozenset[str]:
    for name in list(names):
        names.update(_KNOWN_BASES.get(name, ()))
    return frozenset(names)


class TypeResolver:
    """Resolve type replies within a single analysis snapshot."""

    def __init__(
        self,
        query: TypeQuery,
        read_source: Callable[[str], str | None],
        known_classes: Mapping[str, ClassIdentity],
    ) -> None:
        """Initialize the resolver.

        Args:
            query: Returns the computed type at a source range of a URI.
            read_source: Returns the text of a URI, or None if unavailable.
            known_classes: The declarations of KNOWN_CLASSES, by qualified name.
        """
        self._query = query
        self._read_source = read_source
        self._known_classes = known_classes
        self._sources: dict[str, ClassSource | None] = {}
        self._ancestors: dict[ClassIdentity, _Ancestry] = {}
        self._references: dict[int, dict[str, Any]] = {}

    def resolve(self, typ: dict[str, Any], visited: frozenset[int] = frozenset()) -> TypeFacts:
        """Resolve unions, literals, type references and class ancestry."""
        self._index_references(typ)
        kind = typ.get("kind")
        instance = TypeFlags.INSTANCE in TypeFlags(typ.get("flags", 0))
        if kind == TypeKind.BUILTIN:
            return TypeFacts(unknown=typ.get("name") in ("any", "unknown"))
        if kind == TypeKind.TYPE_VAR:
            return TypeFacts(unknown=True)
        if kind == TypeKind.TYPE_REFERENCE:
            reference = typ.get("typeReferenceId")
            if reference in visited or reference not in self._references:
                return TypeFacts(unknown=True)
            return self.resolve(self._references[reference], visited | {reference})
        if kind == TypeKind.UNION:
            members = typ.get("subTypes") or []
            return TypeFacts(alternatives=tuple(self.resolve(t, visited) for t in members))
        if kind == TypeKind.SYNTHESIZED:
            # A synthesized type has no declaration to read bases from.
            return TypeFacts(instance=instance, incomplete=True)
        if kind != TypeKind.CLASS:
            # Functions and modules are not class instances.
            return TypeFacts()
        literal = _literal_facts(typ)
        if literal is not None:
            return literal
        identity = class_identity(typ)
        ancestry = self._ancestry(identity, frozenset()) if identity else _UNRESOLVED
        elements = ancestry.elements
        args = typ.get("typeArgs")
        if ancestry.names & _SEQUENCES:
            if args is not None:
                elements = self._elements(args, ancestry.names, visited)
            elif elements is None:
                elements = (TypeFacts(unknown=True),)
        return TypeFacts(
            names=ancestry.names,
            instance=instance,
            scalar=bool(ancestry.names & _NUMERIC),
            elements=elements,
            incomplete=ancestry.incomplete,
        )

    def _elements(
        self,
        args: Sequence[dict[str, Any]],
        names: frozenset[str],
        visited: frozenset[int] = frozenset(),
    ) -> tuple[TypeFacts, ...]:
        # The ellipsis in tuple[T, ...] repeats T; it is not an element type.
        if "builtins.tuple" in names and len(args) == 2 and args[1].get("name") == "ellipsis":
            args = args[:1]
        return tuple(self.resolve(t, visited) for t in args)

    def _source(self, uri: str) -> ClassSource | None:
        if uri not in self._sources:
            text = self._read_source(uri)
            self._sources[uri] = class_source(text) if text is not None else None
        return self._sources[uri]

    def _ancestry(self, identity: ClassIdentity, visiting: frozenset[ClassIdentity]) -> _Ancestry:
        if identity in self._ancestors:
            return self._ancestors[identity]
        if identity in visiting:
            return _UNRESOLVED
        known = {name for name, location in self._known_classes.items() if location == identity}
        if known:
            return _Ancestry(_with_known_bases(known))
        source = self._source(identity.uri)
        bases = source.bases(identity) if source is not None else None
        if bases is None:
            return _UNRESOLVED
        names: set[str] = set()
        elements = None
        incomplete = False
        for base in bases:
            # The unspecialized class object always has the base's declaration.
            typ = self._query(identity.uri, base.value)
            parent = class_identity(typ) if typ is not None else None
            if parent is None:
                incomplete = True
                continue
            ancestry = self._ancestry(parent, visiting | {identity})
            names |= ancestry.names
            incomplete |= ancestry.incomplete
            if not ancestry.names & _SEQUENCES:
                continue
            elements = ancestry.elements
            if base.specialization is not None:
                typ = self._query(identity.uri, base.specialization)
                args = typ.get("typeArgs") if typ is not None else None
                elements = self._elements(args, ancestry.names) if args is not None else None
        result = _Ancestry(frozenset(names), elements, incomplete)
        self._ancestors[identity] = result
        return result

    def _index_references(self, value: Any) -> None:
        if isinstance(value, dict):
            if value.get("kind") != TypeKind.TYPE_REFERENCE and isinstance(value.get("id"), int):
                self._references[value["id"]] = value
            for item in value.values():
                self._index_references(item)
        elif isinstance(value, list):
            for item in value:
                self._index_references(item)
