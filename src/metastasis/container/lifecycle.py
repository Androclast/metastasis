"""Calling ``on_start`` on the built singletons, dependencies first, and
``on_stop`` in reverse."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import inspect
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .binding import Binding
    from .container import Container


# The start() the current task runs inside, if any. An on_start sees it, and so
# does every task it creates, since tasks copy the context. A stop() called
# from any of them therefore does not wait.
_inside_start: contextvars.ContextVar[Starting | None] = contextvars.ContextVar(
    "metastasis_inside_start", default=None)


@dataclasses.dataclass
class Starting:
    """A ``start()`` in progress, with what it has started and whether a
    ``stop()`` asked it to abort."""

    started: list[object]
    settled: asyncio.Event  # set once start() has returned or raised
    aborted: bool = False


async def _call_hook(obj: object, name: str) -> None:
    hook = getattr(obj, name, None)
    if callable(hook):
        result = hook()
        if inspect.isawaitable(result):
            await result


async def start(container: Container) -> None:
    """``Container.start()``."""
    container._refuse_while_verifying("start")
    if container._running is not None or container._starting is not None:
        raise RuntimeError("the container is already started; stop() it first")
    starting = Starting(started=[], settled=asyncio.Event())
    container._starting = starting
    container._loop = asyncio.get_running_loop()
    token = _inside_start.set(starting)  # tasks an on_start creates copy it
    try:
        for obj in _lifecycle_order(container):
            if starting.aborted:
                break
            try:
                await _call_hook(obj, "on_start")
            except BaseException as exc:
                await _roll_back(starting.started, exc)
                raise
            starting.started.append(obj)
        if starting.aborted:
            error = RuntimeError(
                "stop() was called while start() was running; what had started is stopped")
            await _roll_back(starting.started, error)
            raise error
        container._running = starting.started
    finally:
        _inside_start.reset(token)
        container._starting = None
        if container._running is None:
            container._loop = None
        starting.settled.set()


async def _roll_back(started: list[object], exc: BaseException) -> None:
    """Stop ``started`` in reverse for a ``start()`` that will raise ``exc``.

    An ``on_stop`` failure is added to ``exc`` as a note. A ``BaseException``
    that is not an ``Exception``, such as ``CancelledError``, propagates
    instead.
    """
    try:
        await _stop_all(list(reversed(started)))
    except Exception as stop_exc:
        exc.add_note(f"stopping what had started also failed: {stop_exc!r}")


async def stop(container: Container) -> None:
    """``Container.stop()``."""
    container._refuse_while_verifying("stop")
    _check_loop(container)
    starting = container._starting
    if starting is not None:
        starting.aborted = True
        if _inside_start.get() is not starting:
            await starting.settled.wait()
        return
    running, container._running = container._running, None
    container._loop = None
    if running:
        await _stop_all(list(reversed(running)))


def _check_loop(container: Container) -> None:
    loop = container._loop
    if loop is None or loop.is_closed():
        return
    try:
        current: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    if current is not loop:
        raise RuntimeError(
            "stop() must run on the event loop start() ran on, which is still open; "
            "call it there (from another thread: asyncio.run_coroutine_threadsafe)")


async def _stop_all(objects: list[object]) -> None:
    errors: list[BaseException] = []
    for obj in objects:
        try:
            await _call_hook(obj, "on_stop")
        except BaseException as exc:
            errors.append(exc)
    fatal = [e for e in errors if not isinstance(e, Exception)]
    if fatal:
        raise fatal[0]
    if errors:
        raise ExceptionGroup("on_stop failed", cast(list[Exception], errors))


def _lifecycle_order(container: Container) -> list[object]:
    """Built singletons, each after its dependencies, which include the
    providers of the extension points it injects."""
    built = {binding.id: (binding, obj) for binding, obj in container._built}
    done: set[int] = set()
    seen: set[int] = set()
    order: list[object] = []

    def visit(binding: Binding) -> None:
        if binding.id in done:
            return
        done.add(binding.id)  # before the deps, so a cycle through a view stops here
        for dep in binding.deps():
            if dep.iface is None or dep.problem:
                continue
            providers = container._providers(dep.iface)
            if not dep.many and len(providers) != 1:
                continue
            for provider in providers:
                if provider.id in built:
                    visit(provider)
        obj = built[binding.id][1]
        if id(obj) not in seen:
            seen.add(id(obj))
            order.append(obj)

    for binding, _ in container._built:
        visit(binding)
    return order
