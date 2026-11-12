# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Check the source database that maps runtime module names for Pyrefly."""

import json
import subprocess
import sys
import sysconfig

from pathlib import Path

import pytest

from fastforward._autoquant.pyrefly import source_db


def test_modules_keep_runtime_names_without_being_imported(tmp_path: Path) -> None:
    """Follow Python's finder without executing package initializers."""
    # GIVEN a hyphenated package whose initializer would fail if it were imported.
    package = tmp_path / "model-v2"
    package.mkdir()
    marker = tmp_path / "executed"
    (package / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError()\n"
    )
    (package / "modeling.py").write_text("VALUE: int = 3\n")

    # WHEN the sources of the root are collected.
    sources = source_db.module_sources([str(tmp_path)])

    # THEN the modules keep their runtime names and project code remains unexecuted.
    assert sources == {
        "model-v2": [str(package / "__init__.py")],
        "model-v2.modeling": [str(package / "modeling.py")],
    }
    assert not marker.exists()
    assert "model-v2" not in sys.modules


def test_stubs_precede_sources_and_earlier_roots_shadow_later_ones(tmp_path: Path) -> None:
    """Keep the database aligned with Python import lookup and stub priority."""
    # GIVEN a paired stub plus packages with the same name in two roots.
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        package = root / "pkg"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "child.py").write_text("value = 1\n")
    (first / "pkg" / "child.pyi").write_text("value: int\n")
    (second / "pkg" / "later.py").write_text("value = 2\n")

    # WHEN the sources of both roots are collected.
    sources = source_db.module_sources([str(first), str(second)])

    # THEN only the first package contributes and its stub comes first.
    assert sources == {
        "pkg": [str(first / "pkg" / "__init__.py")],
        "pkg.child": [str(first / "pkg" / "child.pyi"), str(first / "pkg" / "child.py")],
    }


def test_symlinked_package_cycles_are_visited_once(tmp_path: Path) -> None:
    """A package that links to itself must not recurse forever."""
    # GIVEN a package containing a symlink to itself.
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "loop").symlink_to(package, target_is_directory=True)

    # WHEN / THEN collection terminates with the package's own module.
    assert source_db.module_sources([str(tmp_path)])["pkg"] == [str(package / "__init__.py")]


@pytest.mark.slow
def test_query_runs_as_an_isolated_script(tmp_path: Path) -> None:
    """Pyrefly runs the query with `python -I`, so it must not import FastForward."""
    # GIVEN an import root with one module.
    (tmp_path / "model.py").write_text("")

    # WHEN Pyrefly runs the query with the root and a response file argument.
    output = subprocess.run(
        [sys.executable, "-I", source_db.__file__, str(tmp_path), "@ignored"],
        capture_output=True,
        check=True,
        text=True,
    ).stdout

    # THEN the manifest maps the module and ignores the response file.
    target = json.loads(output)["db"][source_db.TARGET]
    assert target["srcs"] == {"model": [str(tmp_path / "model.py")]}
    assert target["python_version"] == f"{sys.version_info.major}.{sys.version_info.minor}"


@pytest.mark.slow
def test_query_uses_the_requested_files_package_root(tmp_path: Path) -> None:
    """Resolve each requested package before same-named configured packages."""
    # GIVEN two same-named packages, with only the first on the configured import path.
    roots = [tmp_path / name for name in ("first", "second")]
    target_ids = []
    for root in roots:
        package = root / "pkg" / "nested"
        package.mkdir(parents=True)
        (root / "pkg" / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "model.py").write_text("from .dependency import value\n")
        (package / "dependency.py").write_text("value = 1\n")
    response = tmp_path / "files"

    for root in roots:
        model = root / "pkg" / "nested" / "model.py"
        response.write_text(f"--\n--file\n{model}\n")

        # WHEN the isolated query receives Pyrefly's file response argument.
        output = subprocess.run(
            [sys.executable, "-I", source_db.__file__, str(roots[0]), f"@{response}"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout

        # THEN the requested package's own dependencies take precedence.
        targets = json.loads(output)["db"]
        target_id, target = next(
            (name, target)
            for name, target in targets.items()
            if target["srcs"]["pkg.nested.model"] == [str(model)]
        )
        target_ids.append(target_id)
        sources = target["srcs"]
        assert sources["pkg.nested.model"] == [str(model)]
        assert sources["pkg.nested.dependency"] == [str(model.with_name("dependency.py"))]
    assert target_ids[0] != target_ids[1]


@pytest.mark.parametrize("library_key", ["stdlib", "purelib"])
def test_query_leaves_interpreter_libraries_to_pyrefly(tmp_path: Path, library_key: str) -> None:
    """Keep queried libraries out of custom targets to preserve stub priority."""
    # GIVEN a file requested from an interpreter library directory.
    library = Path(sysconfig.get_path(library_key))
    response = tmp_path / "files"
    response.write_text(f"--\n--file\n{library / 'module.py'}\n")

    # WHEN / THEN its library root does not become a project import root.
    assert source_db._query_roots([f"@{response}"]) == []
