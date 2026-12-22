"""Every name in the public API exists, is documented and has resolvable hints."""

import inspect
import types
import typing

import pytest

import metastasis
import metastasis.events
import metastasis.tasks


@pytest.mark.parametrize("name", metastasis.__all__)
def test_public_name_documented(name: str) -> None:
    obj = getattr(metastasis, name)
    assert inspect.getdoc(obj), f"metastasis.{name} has no docstring"


def test_public_methods_documented() -> None:
    for name in metastasis.__all__:
        obj = getattr(metastasis, name)
        if not inspect.isclass(obj) or issubclass(obj, BaseException):
            continue
        for attr, member in vars(obj).items():
            if attr.startswith("_") or not callable(member):
                continue
            assert inspect.getdoc(member), f"metastasis.{name}.{attr} has no docstring"


# Container and Module import each other only for the type checker, so these
# hints cannot be resolved at runtime.
UNRESOLVED_HINTS = {"Container.install", "Container.install_guarded", "Module.install"}


@pytest.mark.parametrize("module", [metastasis, metastasis.events, metastasis.tasks],
                         ids=lambda m: m.__name__)
def test_public_type_hints_resolve(module: types.ModuleType) -> None:
    unresolved = []
    for name in module.__all__:
        obj = getattr(module, name)
        members = [(name, obj)]
        if inspect.isclass(obj):
            members += [(f"{name}.{attr}", member) for attr, member in vars(obj).items()
                        if inspect.isfunction(member)
                        and (not attr.startswith("_") or attr == "__init__")]
        for label, member in members:
            if label in UNRESOLVED_HINTS:
                continue
            try:
                typing.get_type_hints(member)
            except NameError as exc:
                unresolved.append(f"{label}: {exc}")
    assert unresolved == []


def test_version_set() -> None:
    assert metastasis.__version__
