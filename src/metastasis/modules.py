"""``Module``, a group of registrations, and ``discover()`` to find them."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import pkgutil
import traceback
import types
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from .errors import Problem, RegistrationError

if TYPE_CHECKING:
    from .container import Container

__all__ = ["Module", "Discovered", "discover"]


class Module(ABC):
    """A group of registrations, installed into a container.

    Subclasses set a unique ``name`` and register their classes in
    ``install()``. Install one with ``Container.install()``, or with
    ``Container.install_guarded()`` if a broken one must not stop the rest.
    """

    name: ClassVar[str]

    @abstractmethod
    def install(self, container: Container) -> None:
        """Register this module's classes, instances and factories."""


@dataclasses.dataclass(frozen=True)
class Discovered:
    """One subpackage found by ``discover()``.

    ``module`` is the ``Module`` subclass defined in its ``module.py``, or
    None if there is none. Callers may still use a subpackage without one for
    its other files, such as a ``contract.py`` or migrations.

    ``error`` is set, and ``module`` is None, if the subpackage or its
    ``module.py`` raised on import. Handle it like a problem from
    ``install_guarded()``: skip the subpackage, report the problem and boot
    the rest.
    """

    name: str
    package: str
    module: type[Module] | None
    error: Problem | None = None

    @property
    def wired(self) -> bool:
        """Whether the subpackage has a ``Module`` to install."""
        return self.module is not None


def discover(package: str | types.ModuleType) -> list[Discovered]:
    """Every direct subpackage of ``package``, in name order.

    Only each subpackage and its ``module.py`` are imported. A subpackage that
    fails to import is listed with its ``error``, and discovery goes on. A
    ``module.py`` defining more than one ``Module`` subclass, or two modules
    with the same ``name``, raises ``RegistrationError``.
    """
    root = importlib.import_module(package) if isinstance(package, str) else package
    paths = getattr(root, "__path__", None)
    if paths is None:
        raise TypeError(f"discover() takes a package, not the module {root.__name__!r}")
    found: list[Discovered] = []
    names: dict[str, str] = {}
    for sub in _subpackages(paths):
        dotted = f"{root.__name__}.{sub}"
        try:
            module_cls = _module_class(f"{dotted}.module")
        except RegistrationError:
            raise
        except Exception as exc:
            found.append(Discovered(sub, dotted, None, Problem(
                f"{dotted}.module failed to import: {type(exc).__name__}: {exc}",
                _failure_location(exc))))
            continue
        if module_cls is not None:
            name = getattr(module_cls, "name", None)
            if not isinstance(name, str) or not name:
                raise RegistrationError(f"{dotted}.module: {module_cls.__qualname__} has no name")
            if name in names:
                raise RegistrationError(
                    f"two modules are named {name!r}: {names[name]} and {dotted}")
            names[name] = dotted
        found.append(Discovered(sub, dotted, module_cls))
    return found


def _subpackages(paths: Iterable[str]) -> list[str]:
    """The names of the subpackages under ``paths``, including folders without
    an ``__init__.py``, which may hold only a contract or migrations."""
    names: set[str] = set()
    for info in pkgutil.iter_modules(paths):
        if info.ispkg:
            names.add(info.name)
    for base in paths:
        for entry in Path(base).iterdir():
            if entry.is_dir() and entry.name.isidentifier() and entry.name != "__pycache__":
                names.add(entry.name)
    return sorted(names)


def _failure_location(exc: BaseException) -> str | None:
    """``file:line`` where an import failed, from a ``SyntaxError`` or else
    the innermost frame outside the import machinery."""
    if isinstance(exc, SyntaxError) and exc.filename:
        return f"{exc.filename}:{exc.lineno}"
    frames = [f for f in traceback.extract_tb(exc.__traceback__)
              if not f.filename.startswith("<") and "importlib" not in Path(f.filename).parts]
    return f"{frames[-1].filename}:{frames[-1].lineno}" if frames else None


def _module_class(dotted: str) -> type[Module] | None:
    if importlib.util.find_spec(dotted) is None:
        return None
    loaded = importlib.import_module(dotted)
    classes = [obj for obj in vars(loaded).values()
               if inspect.isclass(obj) and issubclass(obj, Module) and obj is not Module
               and obj.__module__ == dotted and not inspect.isabstract(obj)]
    if len(classes) > 1:
        raise RegistrationError(
            f"{dotted} defines more than one Module: "
            + ", ".join(c.__qualname__ for c in classes))
    return classes[0] if classes else None
