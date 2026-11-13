# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Check Pyrefly's startup configuration and readiness wait.

JSON-RPC is mocked: these tests check what the client asks Pyrefly to do, not
whether Pyrefly resolves imports. The real backend runs in test_type_provider.py.
"""

import json
import sys
import sysconfig
import time

from pathlib import Path
from typing import Any, Iterator
from unittest.mock import Mock, patch

import pytest

from fastforward._autoquant.pyrefly import client as pyrefly_client
from fastforward._autoquant.pyrefly import source_db
from fastforward._autoquant.pyrefly.client import PyreflyTspClient
from fastforward._autoquant.tsp.client import TspClient
from fastforward._autoquant.tsp.jsonrpc import JsonRpcError


@pytest.fixture
def connection() -> Iterator[Mock]:
    """Patch the server connection, leaving each test to answer import lookups."""
    with patch("fastforward._autoquant.tsp.client.jsonrpc.JsonRpcConnection") as factory:
        rpc = factory.return_value
        # Pipelined requests are answered as the individual requests they consist of.
        rpc.request_all.side_effect = lambda method, params: [
            rpc.request(method, p) for p in params
        ]
        yield factory


def _server(resolve_import: Any) -> Any:
    snapshots = iter(range(1, 100))

    def request(method: str, params: Any = None) -> Any:
        replies: dict[str, Any] = {
            "initialize": {"capabilities": {}},
            "typeServer/getSupportedProtocolVersion": "0.4.1",
            "shutdown": None,
        }
        if method == "typeServer/resolveImport":
            return resolve_import(params)
        if method == "typeServer/getSnapshot":
            return next(snapshots)
        return replies[method]

    return request


def test_import_roots_exclude_the_interpreters_own_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave the standard library and site-packages to Pyrefly's own resolution."""
    # GIVEN a project root, the interpreter's libraries and a missing path on sys.path.
    paths = [str(tmp_path), sysconfig.get_path("stdlib"), sysconfig.get_path("purelib")]
    monkeypatch.setattr(sys, "path", [*paths, str(tmp_path / "missing")])

    # WHEN / THEN only the existing project root is an import root.
    assert pyrefly_client._project_roots() == [str(tmp_path.resolve())]


def test_startup_waits_until_the_source_database_is_loaded(
    connection: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No caller can query types before Pyrefly knows the runtime module names."""
    monkeypatch.setattr(time, "sleep", lambda _: None)
    # GIVEN a server that resolves the probe module on the third lookup.
    lookups: list[dict[str, Any]] = []

    def resolve_import(params: dict[str, Any]) -> str | None:
        lookups.append(params)
        return params["sourceUri"] if len(lookups) == 3 else None

    connection.return_value.request.side_effect = _server(resolve_import)

    # WHEN the client starts.
    client = PyreflyTspClient("pyrefly-executable")
    command = connection.call_args.args[0]
    config = Path(command[-1]).read_text().splitlines()
    client.close()

    # THEN it waited for the probe and configured Pyrefly with this interpreter.
    assert len(lookups) == 3
    assert lookups[0]["moduleDescriptor"] == {
        "leadingDots": 0,
        "nameParts": ["_fastforward_pyrefly_ready"],
    }
    assert command[:3] == ("pyrefly-executable", "tsp", "--config")
    settings = dict(line.split(" = ", 1) for line in config if " = " in line)
    assert json.loads(settings["python-interpreter-path"]) == sys.executable
    query = json.loads(settings["command"])
    assert query[:3] == [sys.executable, "-I", source_db.__file__]
    assert (Path(query[3]) / "_fastforward_pyrefly_ready.py").as_uri() == lookups[0]["sourceUri"]
    assert not Path(command[-1]).exists()


def test_failed_startup_removes_temporary_files(connection: Mock) -> None:
    """Release the server and configuration when the readiness wait fails."""

    # GIVEN a server that rejects import lookups.
    def resolve_import(_params: dict[str, Any]) -> None:
        msg = "lookup failed"
        raise JsonRpcError(msg)

    connection.return_value.request.side_effect = _server(resolve_import)

    # WHEN / THEN startup reports the failure after releasing its resources.
    with pytest.raises(JsonRpcError, match="lookup failed"):
        PyreflyTspClient()
    assert not Path(connection.call_args.args[0][-1]).exists()
    connection.return_value.close.assert_called_once()


def test_open_document_waits_for_its_package(
    connection: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wait for a newly queried package even after the initial probe is ready."""
    # GIVEN a package that the source database recognizes on its third lookup.
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    model = package / "model.py"
    model.write_text("value = 1\n")
    lookups: list[dict[str, Any]] = []

    def resolve_import(params: dict[str, Any]) -> str | None:
        if params["sourceUri"] != model.as_uri():
            return str(params["sourceUri"])
        lookups.append(params)
        return client._probe_uri if len(lookups) == 3 else None

    connection.return_value.request.side_effect = _server(resolve_import)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    client = PyreflyTspClient()

    # WHEN a real document is opened after startup.
    with patch.object(TspClient, "open_document") as open_document:
        client.open_document(model.as_uri(), "value = 1\n")
    client.close()

    # THEN analysis waits for this document's source database, preserving its contents.
    open_document.assert_called_once_with(model.as_uri(), "value = 1\n")
    assert len(lookups) == 3
    assert all(
        lookup["moduleDescriptor"]["nameParts"] == ["_fastforward_pyrefly_ready"]
        for lookup in lookups
    )


def test_open_library_document_uses_pyreflys_own_resolution(
    connection: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Library documents do not require membership in a project build target."""
    # GIVEN a library file excluded from the custom source database.
    module = tmp_path / "module.py"
    module.write_text("value = 1\n")
    monkeypatch.setattr(source_db, "library_roots", lambda: [tmp_path])
    connection.return_value.request.side_effect = _server(lambda params: params["sourceUri"])
    client = PyreflyTspClient()

    # WHEN the library document is opened.
    with patch.object(TspClient, "open_document"), patch.object(client, "_wait_for_import") as wait:
        client.open_document(module.as_uri(), "value = 1\n")
    client.close()

    # THEN Pyrefly's own library resolver supplies its imports.
    wait.assert_not_called()
