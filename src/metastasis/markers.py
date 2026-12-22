"""Decorators that mark classes and functions for the container.

Each decorator sets a ``__metastasis__`` attribute on the object and returns
the same object. Nothing is registered, so importing a marked class has no
effect until it is registered with a container.

Marks are read from the object's own ``__dict__``, so subclasses do not
inherit them. ``@provides`` on a base class says nothing about what a
subclass provides.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

__all__ = ["provides", "internal", "extension_point", "handles", "task"]

_C = TypeVar("_C", bound=type)
_F = TypeVar("_F", bound=Callable[..., Any])
_T = TypeVar("_T")

MARK = "__metastasis__"


@dataclasses.dataclass(frozen=True)
class Marks:
    """Everything the markers can say about one object."""

    provides: tuple[type, ...] = ()
    priority: int | None = None  # None if no @provides gave one
    internal: bool = False
    extension_point: bool = False
    handles: tuple[type, ...] = ()
    task: tuple[str, int] | None = None

    @property
    def rank(self) -> int:
        """The priority used to order extension point providers, 0 if none
        was given."""
        return 0 if self.priority is None else self.priority


def marks_of(obj: object) -> Marks | None:
    """The marks set on ``obj`` itself, ignoring inherited ones, or None."""
    try:
        own = vars(obj)
    except TypeError:
        return None
    if not isinstance(own, Mapping):
        return None
    found = own.get(MARK)
    return found if isinstance(found, Marks) else None


def _mark(obj: _T, **changes: Any) -> _T:
    current = marks_of(obj) or Marks()
    setattr(obj, MARK, dataclasses.replace(current, **changes))
    return obj


def _require_classes(what: str, items: tuple[object, ...]) -> None:
    if not items:
        raise TypeError(f"{what} needs at least one class")
    for item in items:
        if not inspect.isclass(item):
            raise TypeError(f"{what} takes classes, not {item!r}")


def provides(*ifaces: type, priority: int | None = None) -> Callable[[_C], _C]:
    """Mark a class as providing ``ifaces``.

    The class is registered under these interfaces instead of under itself.
    ``priority`` (default 0) orders it among an extension point's providers,
    lowest first. Stacking ``@provides`` combines the interfaces. A class has
    a single priority, so any one of them may set it, but two different
    priorities raise ``TypeError``.
    """
    _require_classes("@provides", ifaces)
    if priority is not None and (isinstance(priority, bool) or not isinstance(priority, int)):
        raise TypeError(f"@provides priority must be an int, not {priority!r}")

    def decorate(cls: _C) -> _C:
        if not inspect.isclass(cls):
            raise TypeError(f"@provides marks a class, not {cls!r}")
        earlier = marks_of(cls)
        kept = earlier.priority if earlier else None
        if priority is not None and kept is not None and kept != priority:
            raise TypeError(
                f"{cls.__qualname__} has @provides priorities {kept} and {priority}; "
                "a class has one")
        merged = (earlier.provides if earlier else ()) + tuple(
            i for i in ifaces if not earlier or i not in earlier.provides)
        return _mark(cls, provides=merged, priority=priority if priority is not None else kept)

    return decorate


def internal(obj: _T) -> _T:
    """Mark a class or factory function as internal to its package.

    An internal binding can only be injected into classes and factories whose
    ``__module__`` shares its ``<pkg>.<name>`` prefix, and ``resolve()`` never
    returns it. Extension point contributions are exempt, because they exist
    to be used from outside.
    """
    if not (inspect.isclass(obj) or inspect.isfunction(obj)):
        raise TypeError(f"@internal marks a class or a function, not {obj!r}")
    return _mark(obj, internal=True)


def extension_point(cls: _C) -> _C:
    """Mark an interface as one that many providers may fill.

    Consumers inject ``Sequence[I]``, which is empty if nothing provides it.
    Injecting a bare ``I`` is an error.
    """
    if not inspect.isclass(cls):
        raise TypeError(f"@extension_point marks a class, not {cls!r}")
    return _mark(cls, extension_point=True)


def handles(*events: type) -> Callable[[_F], _F]:
    """Mark a method as a handler of ``events`` (sync or async).

    ``Container.bind_hooks(events=sink)`` subscribes this method on every built
    singleton that has it.
    """
    _require_classes("@handles", events)

    def decorate(fn: _F) -> _F:
        earlier = marks_of(fn)
        merged = (earlier.handles if earlier else ()) + tuple(
            e for e in events if not earlier or e not in earlier.handles)
        return _mark(fn, handles=merged)

    return decorate


def task(name: str, *, every: int) -> Callable[[_F], _F]:
    """Mark a method as a periodic task named ``name``, run every ``every``
    seconds (a positive int).

    ``Container.bind_hooks(tasks=runner)`` adds this method on every built
    singleton that has it. For a loop whose interval changes at runtime, start
    a long-running task from ``on_start`` instead.
    """
    if not isinstance(name, str) or not name:
        raise TypeError(f"@task needs a non-empty name, not {name!r}")
    if isinstance(every, bool) or not isinstance(every, int) or every <= 0:
        raise ValueError(f"@task every= takes a positive int of seconds, not {every!r}")

    def decorate(fn: _F) -> _F:
        return _mark(fn, task=(name, every))

    return decorate
