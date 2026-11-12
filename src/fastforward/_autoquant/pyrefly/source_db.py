# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Pyrefly custom build-system query that maps module names to project sources.

Pyrefly runs this file as a script with the import roots as arguments and
`@argfile` arguments containing the files it checks. Their package roots
preserve relative imports outside `sys.path`. This script must only use the
standard library, since it runs with `python -I`.

Pyrefly consults this database before its search path. Modules missing from
it, such as the standard library, site-packages and namespace packages, fall
through to Pyrefly's own import resolution.
"""

import hashlib
import json
import os
import pkgutil
import site
import sys
import sysconfig

from importlib.machinery import PathFinder
from pathlib import Path
from typing import Sequence

TARGET = "//fastforward:all"


def module_sources(roots: Sequence[str]) -> dict[str, list[str]]:
    """Return the source and stub files of the modules that the roots provide.

    Earlier roots shadow later ones, as on `sys.path`.
    """
    sources: dict[str, list[str]] = {}
    names: set[str] = set()
    visited: set[str] = set()

    def walk(locations: Sequence[str], prefix: str) -> None:
        for module in pkgutil.iter_modules(locations):
            name = prefix + module.name
            if "." in module.name or name in names:
                continue
            names.add(name)
            spec = PathFinder.find_spec(module.name, locations)
            if spec is None or spec.origin is None or not os.path.isfile(spec.origin):
                continue
            origin = Path(spec.origin)
            stem = "__init__" if spec.submodule_search_locations is not None else module.name
            paths = [origin.with_name(f"{stem}.pyi")]
            if origin.suffix == ".py":
                paths.append(origin)
            files = [os.path.realpath(path) for path in paths if path.is_file()]
            if files:
                sources[name] = files
            packages = [
                os.path.realpath(location)
                for location in spec.submodule_search_locations or ()
                if os.path.realpath(location) not in visited
            ]
            visited.update(packages)
            if packages:
                walk(packages, f"{name}.")

    walk(roots, "")
    return sources


def import_root(path: Path) -> Path:
    """Return the import root of a file within regular Python packages."""
    root = path.resolve().parent
    while (root / "__init__.py").is_file() or (root / "__init__.pyi").is_file():
        root = root.parent
    return root


def library_roots() -> list[Path]:
    """Return interpreter libraries that Pyrefly resolves with its own stubs."""
    keys = ("stdlib", "platstdlib", "purelib", "platlib")
    paths = [sysconfig.get_path(key) for key in keys]
    paths += [*site.getsitepackages(), site.getusersitepackages()]
    return [Path(path).resolve() for path in paths if path]


def _query_roots(argv: Sequence[str]) -> list[str]:
    roots = []
    libraries = library_roots()
    for arg in argv:
        if not arg.startswith("@"):
            continue
        try:
            arguments = Path(arg[1:]).read_text().splitlines()
        except OSError:
            continue
        for flag, filename in zip(arguments, arguments[1:]):
            if flag != "--file":
                continue
            root = import_root(Path(filename))
            if not any(root.is_relative_to(library) for library in libraries):
                roots.append(str(root))
    return list(dict.fromkeys(roots))


def main(argv: Sequence[str]) -> None:
    """Write the source database for the import roots to standard output."""
    roots = [arg for arg in argv if not arg.startswith("@")]
    settings = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_platform": sys.platform,
    }
    targets = {TARGET: {"srcs": module_sources(roots), **settings}}
    for root in _query_roots(argv):
        if root in roots:
            continue
        # Pyrefly retains targets across queries. Distinct roots need distinct
        # targets, including when they provide the same module names.
        identity = hashlib.blake2b(root.encode(), digest_size=8).hexdigest()
        targets[f"{TARGET}-{identity}"] = {
            "srcs": module_sources([root, *roots]),
            **settings,
        }
    manifest = {
        "root": os.getcwd(),
        "db": targets,
    }
    json.dump(manifest, sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1:])
