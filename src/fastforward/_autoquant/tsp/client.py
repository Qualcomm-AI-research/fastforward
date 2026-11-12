# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Type-query clients for native adapters and remote TSP servers."""

import itertools

from pathlib import Path
from typing import Any, Protocol, Sequence
from urllib.parse import urlsplit
from urllib.request import url2pathname

from libcst.metadata import CodePosition, CodeRange

from fastforward._autoquant.tsp import jsonrpc
from fastforward._autoquant.tsp.type_resolver import (
    KNOWN_CLASSES,
    ClassIdentity,
    TypeResolver,
    class_identity,
)
from fastforward._autoquant.tsp.types import TspTypeOperations, TypeInfo

_OPERATIONS = TspTypeOperations()
# LSP uses these codes when content changes or the server cancels a request.
_RETRYABLE_CODES = (jsonrpc.LSP_CONTENT_MODIFIED, jsonrpc.LSP_SERVER_CANCELLED)


class StaleSnapshotError(RuntimeError):
    """A query refers to an analysis state that is no longer current."""


class TypeClient(Protocol):
    """The document and type-query subset shared by mypy and TSP adapters."""

    def open_document(self, uri: str, text: str) -> None:
        """Analyze source text at the specified URI."""
        ...

    def close_document(self, uri: str) -> None:
        """Release a document's analysis state."""
        ...

    def get_snapshot(self) -> int:
        """Return the current analysis snapshot."""
        ...

    def get_computed_type(self, uri: str, code_range: CodeRange, snapshot: int) -> TypeInfo | None:
        """Look up a source range expressed in libcst coordinates."""
        ...

    def close(self) -> None:
        """Release the client's resources."""
        ...


def _uri_to_path(uri: str) -> Path | None:
    parsed = urlsplit(uri)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        return None
    return Path(url2pathname(parsed.path))


class TspClient:
    """Translate the shared client interface to TSP 0.4 JSON-RPC requests."""

    def __init__(self, command: Sequence[str]) -> None:
        self._connection = jsonrpc.JsonRpcConnection(command)
        self._documents: dict[str, list[str]] = {}
        self._versions = itertools.count(1)
        self._snapshot: int | None = None
        self._known_classes: dict[str, ClassIdentity] | None = None
        # Valid for the current snapshot and set of open documents only.
        self._resolver: TypeResolver | None = None
        self._types: dict[tuple[str, CodeRange], dict[str, Any] | None] = {}
        self._file_lines: dict[str, list[str] | None] = {}
        try:
            self._connection.request(
                "initialize",
                {
                    "processId": None,
                    "rootUri": None,
                    "capabilities": {"general": {"positionEncodings": ["utf-16"]}},
                },
            )
            self._connection.notify("initialized", {})
            version = self._connection.request("typeServer/getSupportedProtocolVersion")
            if not isinstance(version, str) or not version.startswith("0.4."):
                msg = f"Unsupported Type Server Protocol version: {version!r}; expected 0.4.x."
                raise RuntimeError(msg)
        except BaseException:
            self._connection.close()
            raise

    def open_document(self, uri: str, text: str) -> None:
        """Synchronize the virtual source using LSP document notifications."""
        if self._known_classes is None:
            self._known_classes = self._locate_known_classes(uri)
        self._open(uri, text)

    def close_document(self, uri: str) -> None:
        """Close the virtual document, including after failed analysis."""
        if self._documents.pop(uri, None) is not None:
            self._connection.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
            self._invalidate()

    def get_snapshot(self) -> int:
        """Obtain the server's current snapshot identifier."""
        snapshot: int = self._connection.request("typeServer/getSnapshot")
        if snapshot != self._snapshot:
            self._invalidate()
        self._snapshot = snapshot
        return snapshot

    def get_computed_type(self, uri: str, code_range: CodeRange, snapshot: int) -> TypeInfo | None:
        """Query a node and resolve the known classes it derives from."""
        if self._snapshot is None:
            self._snapshot = snapshot
        typ = self._type_at(uri, code_range)
        if typ is None:
            return None
        if self._resolver is None:
            self._resolver = TypeResolver(
                self._type_at, self._read_source, self._known_classes or {}
            )
        return TypeInfo(self._resolver.resolve(typ), _OPERATIONS)

    def resolve_import(self, source_uri: str, module: str) -> str | None:
        """Return the URI of the module that an absolute import resolves to."""
        result = self._request(
            "typeServer/resolveImport",
            {
                "sourceUri": source_uri,
                "moduleDescriptor": {"leadingDots": 0, "nameParts": module.split(".")},
            },
        )
        return result if isinstance(result, str) else None

    def close(self) -> None:
        """Shut down the server and release its process even if shutdown fails."""
        try:
            self._connection.request("shutdown")
            self._connection.notify("exit")
        finally:
            self._documents.clear()
            self._invalidate()
            self._connection.close()

    def _open(self, uri: str, text: str) -> None:
        self._documents[uri] = text.split("\n")
        self._invalidate()
        self._connection.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "languageId": "python",
                    "version": next(self._versions),
                    "text": text,
                }
            },
        )

    def _invalidate(self) -> None:
        self._resolver = None
        self._types.clear()
        self._file_lines.clear()

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        """Send a snapshot-bound request, retrying once on a newer snapshot."""
        if self._snapshot is None:
            self.get_snapshot()
        try:
            return self._connection.request(method, {**params, "snapshot": self._snapshot})
        except jsonrpc.JsonRpcError as exc:
            if exc.code not in _RETRYABLE_CODES:
                raise
        self.get_snapshot()
        return self._connection.request(method, {**params, "snapshot": self._snapshot})

    def _type_at(self, uri: str, code_range: CodeRange) -> dict[str, Any] | None:
        """Query the computed type of an open document or a readable module."""
        key = (uri, code_range)
        if key in self._types:
            return self._types[key]
        lines = self._documents.get(uri)
        if lines is None:
            if uri not in self._file_lines:
                text = self._read_source(uri)
                self._file_lines[uri] = text.split("\n") if text is not None else None
            lines = self._file_lines[uri]
        if lines is None:
            return None

        def position(point: CodePosition) -> dict[str, int]:
            line = lines[point.line - 1]
            return {
                "line": point.line - 1,
                "character": len(line[: point.column].encode("utf-16-le")) // 2,
            }

        range_ = {"start": position(code_range.start), "end": position(code_range.end)}
        params = {"arg": {"uri": uri, "range": range_}}
        result: dict[str, Any] | None = self._request("typeServer/getComputedType", params)
        self._types[key] = result
        return result

    def _read_source(self, uri: str) -> str | None:
        if uri in self._documents:
            return "\n".join(self._documents[uri])
        path = _uri_to_path(uri)
        if path is None:
            return None
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None

    def _locate_known_classes(self, source_uri: str) -> dict[str, ClassIdentity]:
        """Ask the server where each of the KNOWN_CLASSES is declared.

        TSP 0.4 has no request for the declaration of a qualified name, only
        for the type at a document position. So this opens an in-memory
        document that refers to each known class on its own line, queries the
        type of each line, and keeps the class declarations. Nothing is written
        to disk, and this runs once per server.

        The document's URI is beside the analyzed source, so the server
        resolves its imports like the source's, e.g. a local `torch` package
        shadows the installed one. Otherwise user classes could derive from a
        different `torch.Tensor` declaration than the one found here.
        """
        source = _uri_to_path(source_uri)
        directory = source.parent if source is not None else Path.cwd()
        uri = (directory / "_fastforward_known_classes.py").absolute().as_uri()
        modules = sorted({name.rpartition(".")[0] for name in KNOWN_CLASSES})
        imports = [f"import {module}" for module in modules]
        self._open(uri, "\n".join((*imports, *KNOWN_CLASSES, "")))
        try:
            self.get_snapshot()
            known_classes = {}
            for line, name in enumerate(KNOWN_CLASSES, start=len(imports) + 1):
                location = CodeRange(CodePosition(line, 0), CodePosition(line, len(name)))
                typ = self._type_at(uri, location)
                identity = class_identity(typ) if typ is not None else None
                if identity is not None:
                    known_classes[name] = identity
            return known_classes
        finally:
            self.close_document(uri)
