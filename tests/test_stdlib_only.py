"""The package imports only the standard library, except that
``metastasis.fastapi`` may import FastAPI and Starlette."""

import ast
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "metastasis"

# Third-party imports allowed per module, keyed by path within the package.
EXTRAS = {"fastapi.py": {"fastapi", "starlette"}}


def _core_modules() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py"))


def _in_package(path: Path) -> str:
    return path.relative_to(PACKAGE).as_posix()


def _top_level_imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("path", _core_modules(), ids=_in_package)
def test_imports_only_the_stdlib(path: Path) -> None:
    name = _in_package(path)
    allowed = set(sys.stdlib_module_names) | {"metastasis"} | EXTRAS.get(name, set())
    foreign = _top_level_imports(path) - allowed
    assert not foreign, f"{name} imports {sorted(foreign)}"
