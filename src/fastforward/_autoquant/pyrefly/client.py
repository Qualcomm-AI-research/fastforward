# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Start Pyrefly's type server with the current interpreter's import context."""

import json
import os
import sys
import tempfile
import time

from pathlib import Path

from typing_extensions import override

from fastforward._autoquant.pyrefly import source_db
from fastforward._autoquant.tsp.client import TspClient, _uri_to_path

_PROBE_MODULE = "_fastforward_pyrefly_ready"
_STARTUP_TIMEOUT = 60.0


def _project_roots() -> list[str]:
    """Return `sys.path` directories outside the interpreter's own libraries.

    Pyrefly resolves the standard library and site-packages from the
    interpreter itself, preferring typeshed and stub packages to sources.
    """
    libraries = source_db.library_roots()
    roots = []
    for entry in sys.path:
        path = Path(entry or os.curdir).resolve()
        if path.is_dir() and not any(path.is_relative_to(library) for library in libraries):
            roots.append(str(path))
    return list(dict.fromkeys(roots))


def _configuration(roots: list[str], manifest_roots: list[str]) -> str:
    command = [sys.executable, "-I", source_db.__file__, *manifest_roots]
    # JSON strings and arrays are valid TOML values.
    return "\n".join((
        f"python-interpreter-path = {json.dumps(sys.executable)}",
        f"search-path = {json.dumps(roots)}",
        "enable-fallback-search-path = true",
        "[build-system]",
        'type = "custom"',
        f"command = {json.dumps(command)}",
        "",
    ))


class PyreflyTspClient(TspClient):
    """A TSP client for Pyrefly that resolves imports like the current interpreter.

    Pyrefly maps `sys.path` modules through a custom build system, so modules
    keep their runtime names even when Pyrefly cannot infer them from paths.
    """

    def __init__(self, executable: str = "pyrefly") -> None:
        """Start Pyrefly and wait until it has loaded the source database.

        Args:
            executable: The Pyrefly executable to run.
        """
        self._directory = tempfile.TemporaryDirectory(prefix="fastforward-pyrefly-")
        try:
            directory = Path(self._directory.name).resolve()
            # The probe module is only importable through the source database.
            probe_root = directory / "probe"
            probe_root.mkdir()
            probe = probe_root / f"{_PROBE_MODULE}.py"
            probe.write_text("")
            self._probe_uri = probe.as_uri()
            roots = _project_roots()
            config = directory / "pyrefly.toml"
            config.write_text(_configuration(roots, [str(probe_root), *roots]))
            super().__init__((executable, "tsp", "--config", str(config)))
        except BaseException:
            self._directory.cleanup()
            raise
        try:
            self._wait_for_source_db(probe.as_uri())
        except BaseException:
            self.close()
            raise

    @override
    def open_document(self, uri: str, text: str) -> None:
        """Wait for the source database to recognize a real document's package."""
        super().open_document(uri, text)
        path = _uri_to_path(uri)
        if path is None or not path.is_file():
            return
        if any(path.resolve().is_relative_to(library) for library in source_db.library_roots()):
            return
        self._wait_for_import(uri, _PROBE_MODULE, self._probe_uri)

    def _wait_for_source_db(self, probe_uri: str) -> None:
        # Pyrefly loads the source database in the background after a
        # document opens, and resolves imports without it until then.
        self._open(probe_uri, "")
        try:
            self._wait_for_import(probe_uri, _PROBE_MODULE, probe_uri)
        finally:
            self.close_document(probe_uri)

    def _wait_for_import(self, source_uri: str, module: str, expected_uri: str) -> None:
        deadline = time.monotonic() + _STARTUP_TIMEOUT
        while self.resolve_import(source_uri, module) != expected_uri:
            if time.monotonic() > deadline:
                msg = "Pyrefly did not load the FastForward source database."
                raise RuntimeError(msg)
            time.sleep(0.05)
            self.get_snapshot()

    @override
    def close(self) -> None:
        """Shut down Pyrefly and remove its temporary configuration."""
        try:
            super().close()
        finally:
            self._directory.cleanup()
