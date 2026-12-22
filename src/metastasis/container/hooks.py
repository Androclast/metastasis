"""Finding ``@handles`` and ``@task`` methods on a class, and binding them to
an ``EventSink`` or ``TaskRunner``."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Protocol

from ..errors import HookShapeError, RegistrationError
from ..markers import marks_of
from .names import qualified_name

if TYPE_CHECKING:
    from .container import Container


class EventSink(Protocol):
    """An event bus that ``bind_hooks`` subscribes ``@handles`` methods to."""

    def subscribe(self, event_type: type, fn: Callable[..., Any]) -> None:
        """Call ``fn`` with every ``event_type`` emitted."""


class TaskRunner(Protocol):
    """A scheduler that ``bind_hooks`` adds ``@task`` methods to."""

    def add(self, name: str, every: int, fn: Callable[..., Any]) -> None:
        """Run ``fn`` every ``every`` seconds under ``name``."""


def hook_members(cls: type) -> Iterator[tuple[str, object]]:
    """Yield ``(name, raw attribute)`` for each attribute of ``cls``, inherited
    ones included, marked ``@handles`` or ``@task``, directly or on the
    function inside a static or class method."""
    for name in dir(cls):
        try:
            raw = inspect.getattr_static(cls, name)
        except AttributeError:
            continue
        inner = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else None
        for candidate in (raw, inner):
            marks = marks_of(candidate) if candidate is not None else None
            if marks and (marks.handles or marks.task):
                yield name, raw
                break


def hook_marked(cls: type) -> bool:
    return next(hook_members(cls), None) is not None


def bind_hooks(container: Container, *, events: EventSink | None,
               tasks: TaskRunner | None) -> None:
    """``Container.bind_hooks()``."""
    container._refuse_while_verifying("bind_hooks")
    with container._lock:
        subscriptions: list[tuple[tuple[int, str, object], type, Callable[..., Any]]] = []
        schedule: list[tuple[tuple[int, str, object], str, int, Callable[..., Any]]] = []
        names = set(container._task_names)
        fresh: list[int] = []
        for obj in _built_objects(container):
            if id(obj) in container._hooked or id(obj) in fresh:
                continue
            fresh.append(id(obj))
            for attr, raw in hook_members(type(obj)):
                where = f"{qualified_name(obj)}.{attr}"
                if not inspect.isfunction(raw):
                    raise HookShapeError(
                        f"{where}: @handles/@task mark a plain or async function, "
                        f"not a {type(raw).__name__}")
                marks = marks_of(raw)
                assert marks is not None
                bound = getattr(obj, attr)
                for event_type in marks.handles:
                    key: tuple[int, str, object] = (id(obj), attr, event_type)
                    if key in container._bound:
                        continue
                    if events is None:
                        raise TypeError(f"{where} handles events: pass bind_hooks(events=)")
                    subscriptions.append((key, event_type, bound))
                if marks.task and (id(obj), attr, "task") not in container._bound:
                    name, every = marks.task
                    if tasks is None:
                        raise TypeError(f"{where} is a task: pass bind_hooks(tasks=)")
                    if name in names:
                        raise RegistrationError(f"two tasks are named {name!r} ({where})")
                    names.add(name)
                    schedule.append(((id(obj), attr, "task"), name, every, bound))
        for key, event_type, fn in subscriptions:
            assert events is not None
            events.subscribe(event_type, fn)
            container._bound.add(key)
        for key, name, every, fn in schedule:
            assert tasks is not None
            tasks.add(name, every, fn)
            container._bound.add(key)
            container._task_names.add(name)
        container._hooked.update(fresh)


def _built_objects(container: Container) -> list[object]:
    """Built singletons, dependencies first, each instance once."""
    seen: set[int] = set()
    out: list[object] = []
    for _, obj in container._built:
        if id(obj) not in seen:
            seen.add(id(obj))
            out.append(obj)
    return out
