"""Running a module's ``install()``, and rolling back what it did if it fails."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

from ..errors import Problem, RegistrationError
from . import validation
from .names import qualified_name, source_location

if TYPE_CHECKING:
    from ..modules import Module
    from .binding import Binding
    from .container import Container


def install(container: Container, module: Module) -> None:
    """``Container.install()``."""
    container._refuse_while_verifying("install")
    with container._lock:
        name = _module_name(container, module)
        if name in container._modules:
            raise RegistrationError(f"a module named {name!r} is already installed")
        snapshot = _snapshot(container)
        try:
            _run_install(container, name, module)
        except BaseException:
            _restore(container, snapshot)
            raise
        container._modules[name] = module


def install_guarded(
    container: Container, module: Module, *,
    verify: Callable[[Sequence[object]], Iterable[Problem]] | None,
) -> list[Problem]:
    """``Container.install_guarded()``."""
    container._refuse_while_verifying("install_guarded")
    with container._lock:
        location = source_location(type(module))
        try:
            name = _module_name(container, module)
        except (TypeError, RegistrationError) as exc:
            return [Problem(str(exc), location)]
        if name in container._modules:
            return [Problem(f"a module named {name!r} is already installed", location)]
        snapshot = _snapshot(container)
        try:
            _run_install(container, name, module)
        except Exception as exc:
            _restore(container, snapshot)
            return [Problem(
                f"module {name!r}: install() raised {type(exc).__name__}: {exc}", location)]
        except BaseException:
            _restore(container, snapshot)
            raise
        before = {b.id for b in snapshot.bindings}
        added = [b for b in container._bindings if b.id not in before]
        try:
            problems = validation.graph_problems(container, only=added)
        except BaseException:  # KeyboardInterrupt, or CancelledError from a constructor
            _restore(container, snapshot)
            raise
        if problems:
            _restore(container, snapshot)
            return problems
        if verify is not None:
            existing = {id(o) for o in snapshot.singletons.values()}
            existing.update(id(b.target) for b in container._bindings if b.kind == "instance")
            existing.update(id(b.target) for stack in container._overrides.values()
                            for b in stack)
            built = tuple(o for o in _built_by(container, added) if id(o) not in existing)
            container._verifying = threading.get_ident()
            try:
                problems = [p if isinstance(p, Problem) else Problem(
                    f"module {name!r}: verify returned {p!r}, not a Problem", location)
                    for p in verify(built)]
            except Exception as exc:
                problems = [Problem(
                    f"module {name!r}: verify raised {type(exc).__name__}: {exc}",
                    location)]
            except BaseException:
                _restore(container, snapshot)
                raise
            finally:
                container._verifying = None
            if problems:
                _restore(container, snapshot)
                return problems
        container._modules[name] = module
        return []


def _built_by(container: Container, bindings: Sequence[Binding]) -> tuple[object, ...]:
    """The singletons built for ``bindings``, in order and once each.
    ``register_instance`` objects are skipped, as they were never built."""
    seen: set[int] = set()
    out: list[object] = []
    for binding in bindings:
        if binding.kind == "instance" or binding.id not in container._singletons:
            continue
        obj = container._singletons[binding.id]
        if id(obj) not in seen:
            seen.add(id(obj))
            out.append(obj)
    return tuple(out)


def _module_name(container: Container, module: Module) -> str:
    if container._sealed:
        raise RegistrationError("the container is sealed; modules install before seal()")
    name = getattr(type(module), "name", None)
    if not isinstance(name, str) or not name:
        raise TypeError(f"{qualified_name(module)} needs a non-empty name")
    return name


def _run_install(container: Container, name: str, module: Module) -> None:
    outer = container._installing  # a module may install another inside its own
    container._installing = name
    try:
        module.install(container)
    finally:
        container._installing = outer


def _snapshot(container: Container) -> _Snapshot:
    return _Snapshot(
        bindings=list(container._bindings),
        by_iface={k: list(v) for k, v in container._by_iface.items()},
        singletons=dict(container._singletons),
        built=list(container._built),
        modules=dict(container._modules),
        overrides={k: list(v) for k, v in container._overrides.items()},
        sealed=container._sealed)


def _restore(container: Container, snapshot: _Snapshot) -> None:
    container._bindings = snapshot.bindings
    container._by_iface = snapshot.by_iface
    container._singletons = snapshot.singletons
    container._built = snapshot.built
    container._modules = snapshot.modules
    container._overrides = snapshot.overrides
    container._sealed = snapshot.sealed


@dataclasses.dataclass
class _Snapshot:
    bindings: list[Binding]
    by_iface: dict[type, list[Binding]]
    singletons: dict[int, object]
    built: list[tuple[Binding, object]]
    modules: dict[str, Module]
    overrides: dict[type, list[Binding]]
    sealed: bool
