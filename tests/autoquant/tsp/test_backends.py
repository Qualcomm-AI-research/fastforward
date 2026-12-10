# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Check backend selection and client reuse."""

from unittest.mock import Mock

import libcst
import pytest

from fastforward._autoquant import tsp_provider
from fastforward._autoquant.tsp import types as tsp_types


def test_remote_backend_reuses_its_client_in_nested_call_scopes() -> None:
    """Use the same factory for metadata collection and enclosing call scopes."""
    # GIVEN a remote backend with a recording client, not a running checker.
    client = Mock()
    client.get_snapshot.return_value = 1
    client.get_computed_types.return_value = list[tsp_types.TypeInfo | None]()
    factory = Mock(return_value=client)
    backend = tsp_provider._tsp_backend(factory)
    factory.assert_not_called()

    # WHEN two modules are analyzed inside nested scopes.
    with backend.scoped_cache():
        with backend.scoped_cache():
            libcst.MetadataWrapper(libcst.parse_module("a = 1\n")).resolve(backend.provider)
        libcst.MetadataWrapper(libcst.parse_module("b = 2\n")).resolve(backend.provider)
        client.close.assert_not_called()

    # THEN one client serves both documents and is closed at the call boundary.
    factory.assert_called_once_with()
    assert client.open_document.call_count == client.close_document.call_count == 2
    client.close.assert_called_once()


def test_pyrefly_is_selected_only_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the opt-in backend without changing the default."""
    # GIVEN / WHEN no backend is explicitly selected.
    monkeypatch.delenv(tsp_provider.ENV_VAR, raising=False)
    assert tsp_provider._select_backend() == tsp_provider._BACKENDS["mypy"]

    # THEN an explicit selector chooses the remote provider.
    monkeypatch.setenv(tsp_provider.ENV_VAR, "pyrefly")
    assert tsp_provider._select_backend() == tsp_provider._BACKENDS["pyrefly"]


def test_unknown_backend_lists_supported_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a typo rather than silently changing inference behavior."""
    # GIVEN / WHEN / THEN a backend name that is not registered.
    monkeypatch.setenv(tsp_provider.ENV_VAR, "missing")
    with pytest.raises(ValueError, match="Supported backends: mypy, pyrefly"):
        tsp_provider._select_backend()
