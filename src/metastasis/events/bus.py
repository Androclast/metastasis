"""``EventBus``, its reporting hooks, and its handling of emits inside a transaction."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal, Protocol, TypeVar

from .event import CancellableEvent, Event

# The documented default logger is the package logger, so __name__ is not used.
_logger = logging.getLogger("metastasis.events")


_E = TypeVar("_E", bound=Event)


class HandlerErrorHook(Protocol):
    """Called as ``on_handler_error(handler, event, exc)`` when a handler raises.

    It runs on the emitter's thread inside the ``except`` block, so
    ``logger.exception`` works in it. The bus then moves on to the next
    handler. If the hook itself raises an ``Exception``, the bus logs it on
    its logger and still moves on.
    """

    def __call__(
        self, handler: Callable[[Any], object], event: Event, exc: Exception, /
    ) -> None: ...


class AwaitableResultHook(Protocol):
    """Called as ``on_awaitable_result(handler, event)`` when a handler returns an awaitable.

    The awaitable is never run, and a coroutine is closed before the hook is
    called. A hook that raises is logged the same way as a raising
    ``HandlerErrorHook``.
    """

    def __call__(self, handler: Callable[[Any], object], event: Event, /) -> None: ...


class TxHandle(Protocol):
    """An open transaction, as returned by a ``transaction_probe``.

    The bus only needs ``after_commit(fn)``, which runs ``fn()`` after the
    transaction commits and never if it rolls back.

    The probe may keep returning the handle while the ``after_commit``
    callbacks run. The bus handles this: an emit made on that thread by a
    handler of a deferred event is dispatched immediately.
    """

    def after_commit(self, fn: Callable[[], None], /) -> object:
        """Run ``fn()`` after the transaction commits, and never if it rolls back."""


class EmitInsideTransaction(RuntimeError):
    """Raised by ``emit`` inside an open transaction when ``in_transaction_policy="raise"``."""


_POLICIES = ("dispatch", "defer", "raise")


def _is_async(fn: object) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        getattr(fn, "__call__", None))


def _describe(handler: object) -> str:
    qualname = getattr(handler, "__qualname__", None)
    return qualname if isinstance(qualname, str) else repr(handler)


class EventBus:
    """Dispatches each emitted ``Event`` to the handlers of its exact class.

    ``on_handler_error`` and ``on_awaitable_result`` replace the default
    reporting, which logs on ``logger`` (``metastasis.events`` by default).
    Pass your own hooks if you want the records to come from your code.

    ``async_policy="refuse"`` is the only policy. It makes ``subscribe``
    refuse async handlers.

    ``transaction_probe`` is a ``() -> TxHandle | None`` that returns the
    transaction open on the calling thread, or ``None``. While a transaction
    is open, ``in_transaction_policy`` decides what ``emit`` does.
    ``"dispatch"`` (the default) dispatches immediately, ``"defer"``
    dispatches through ``after_commit``, and ``"raise"`` raises
    ``EmitInsideTransaction``. The other two policies require a probe.

    While the bus runs a deferred dispatch, any ``emit`` or
    ``defer_until_commit`` on the same thread is dispatched immediately,
    under every policy, without asking the probe. That transaction has
    already committed, even if the probe still reports it. This also applies
    to a new transaction opened by a handler, so a handler that needs its
    emits deferred must hand that work to code outside the dispatch. Other
    threads are not affected.

    ``wrap_handler`` is applied to each handler in ``subscribe`` and
    ``unsubscribe``, after the async check has looked at the original
    handler. The bus stores, calls and reports the wrapper. ``unsubscribe``
    removes a stored wrapper that compares equal to the new one, so the
    wrapper's ``__eq__`` decides what matches. ``dispatch_context`` is
    entered around every dispatch, deferred ones included, and exited after
    the handlers have run.

    A ``CancellableEvent`` is always dispatched immediately, because its
    emitter reads the result when ``emit`` returns. ``defer_until_commit``
    refuses one. If one of its handlers raises or returns an awaitable, the
    bus cancels the event, naming the handler, before calling the reporting
    hook.

    The bus satisfies the ``EventSink`` protocol.
    """

    def __init__(
        self,
        *,
        on_handler_error: HandlerErrorHook | None = None,
        on_awaitable_result: AwaitableResultHook | None = None,
        logger: logging.Logger | None = None,
        async_policy: Literal["refuse"] = "refuse",
        transaction_probe: Callable[[], TxHandle | None] | None = None,
        in_transaction_policy: Literal["dispatch", "defer", "raise"] = "dispatch",
        wrap_handler: Callable[[Callable[[Any], object]], Callable[[Any], object]] | None = None,
        dispatch_context: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> None:
        if async_policy != "refuse":
            raise ValueError(f"unknown async_policy {async_policy!r}; the only one is 'refuse'")
        if in_transaction_policy not in _POLICIES:
            raise ValueError(
                f"unknown in_transaction_policy {in_transaction_policy!r}; "
                f"one of {', '.join(map(repr, _POLICIES))}")
        if in_transaction_policy != "dispatch" and transaction_probe is None:
            raise ValueError(
                f"in_transaction_policy={in_transaction_policy!r} needs a transaction_probe; "
                "without one there is never a transaction")
        self._probe = transaction_probe
        self._policy = in_transaction_policy
        self._logger = logger if logger is not None else _logger
        self._on_handler_error = (
            on_handler_error if on_handler_error is not None else self._log_handler_error)
        self._on_awaitable_result = (
            on_awaitable_result if on_awaitable_result is not None
            else self._log_awaitable_result)
        self._wrap = wrap_handler
        self._dispatch_context = dispatch_context if dispatch_context is not None else nullcontext
        self._handlers: dict[type[Event], list[Callable[[Any], object]]] = {}
        # Reentrant because unsubscribe compares handlers with ==, and a
        # handler's __eq__ may call back into the bus on the same thread.
        self._lock = threading.RLock()
        # How many deferred dispatches of this bus are running, per thread.
        self._committed = threading.local()

    def subscribe(self, event_type: type[_E], fn: Callable[[_E], object]) -> None:
        """Call ``fn(event)`` for every emitted instance of exactly ``event_type``.

        Raises ``TypeError`` if ``event_type`` is not an ``Event`` class or
        ``fn`` is async (a coroutine function, or an object whose
        ``__call__`` is one). A handler subscribed twice is called twice.
        """
        if not (isinstance(event_type, type) and issubclass(event_type, Event)):
            raise TypeError(f"subscribe to an Event class, not {event_type!r}")
        if _is_async(fn):
            raise TypeError(f"event handlers must be synchronous: {fn!r}")
        if self._wrap is not None:
            fn = self._wrap(fn)
        with self._lock:
            self._handlers.setdefault(event_type, []).append(fn)

    def unsubscribe(self, event_type: type[_E], fn: Callable[[_E], object]) -> None:
        """Remove one subscription of ``fn``. Does nothing if it is not subscribed."""
        if self._wrap is not None:
            fn = self._wrap(fn)
        with self._lock:
            handlers = self._handlers.get(event_type)
            if handlers:
                try:
                    handlers.remove(fn)
                except ValueError:
                    pass

    def has_handlers(self, event_type: type[Event]) -> bool:
        """Whether any handler is subscribed to exactly ``event_type``."""
        with self._lock:
            return bool(self._handlers.get(event_type))

    def emit(self, event: Event) -> None:
        """Call the handlers of ``event``'s exact class on this thread.

        Inside a transaction, ``in_transaction_policy`` decides whether this
        happens now, after the commit, or not at all. A ``CancellableEvent``
        is always dispatched now.

        Raises ``TypeError`` if ``event`` is not an ``Event``. A handler that
        raises an ``Exception`` is reported and the next handler runs. A
        ``BaseException`` such as ``KeyboardInterrupt`` propagates.
        """
        if not isinstance(event, Event):
            raise TypeError(f"emit an Event, not {event!r}")
        if (self._policy != "dispatch" and not isinstance(event, CancellableEvent)
                and not self._in_deferred_dispatch()):
            tx = self._probe() if self._probe is not None else None
            if tx is not None:
                if self._policy == "raise":
                    raise EmitInsideTransaction(
                        f"emit({type(event).__name__}) inside an open transaction; "
                        "emit after the commit, or use defer_until_commit()")
                tx.after_commit(functools.partial(self._dispatch_deferred, event))
                return
        self._dispatch(event)

    def defer_until_commit(self, event: Event) -> None:
        """Dispatch ``event`` after the open transaction commits, whatever the policy.

        The event goes to the handlers subscribed at commit time, and a
        rollback drops it. Called from a handler of a deferred dispatch, on
        the same thread, it dispatches immediately because that transaction
        has already committed.

        Raises ``TypeError`` if ``event`` is not an ``Event`` or is a
        ``CancellableEvent``, whose emitter needs the result straight away.
        Raises ``RuntimeError`` if no transaction is open or the bus has no
        ``transaction_probe``.
        """
        if not isinstance(event, Event):
            raise TypeError(f"emit an Event, not {event!r}")
        if isinstance(event, CancellableEvent):
            raise TypeError(
                f"defer_until_commit({type(event).__name__}): a CancellableEvent is "
                "dispatched at once, so its emitter can read the verdict; emit it instead")
        if self._probe is None:
            raise RuntimeError(
                f"defer_until_commit({type(event).__name__}): no transaction_probe is "
                "configured, so there is never a transaction; emit it instead")
        if self._in_deferred_dispatch():
            self._dispatch(event)
            return
        tx = self._probe()
        if tx is None:
            raise RuntimeError(
                f"defer_until_commit({type(event).__name__}) with no open transaction; "
                "emit it instead")
        tx.after_commit(functools.partial(self._dispatch_deferred, event))

    def _in_deferred_dispatch(self) -> bool:
        return bool(getattr(self._committed, "depth", 0))

    def _dispatch_deferred(self, event: Event) -> None:
        # Runs from after_commit. A unit of work may still report itself open
        # while its callbacks run. An emit from these handlers must not be
        # handed back to it, because nothing would ever run it.
        self._committed.depth = getattr(self._committed, "depth", 0) + 1
        try:
            self._dispatch(event)
        finally:
            self._committed.depth -= 1

    def _dispatch(self, event: Event) -> None:
        with self._lock:
            handlers = list(self._handlers.get(type(event), ()))
        with self._dispatch_context():
            self._call_handlers(handlers, event)

    def _call_handlers(self, handlers: list[Callable[[Any], object]], event: Event) -> None:
        for handler in handlers:
            try:
                result = handler(event)
            except Exception as exc:
                if isinstance(event, CancellableEvent):
                    event.cancel(f"{_describe(handler)} raised {exc!r}")
                try:
                    self._on_handler_error(handler, event, exc)
                except Exception:
                    self._log_hook_failure(self._on_handler_error, event)
                continue
            if inspect.isawaitable(result):
                if isinstance(event, CancellableEvent):
                    event.cancel(f"{_describe(handler)} returned an awaitable, which never ran")
                # A sync wrapper around an async function gets past the check
                # in subscribe(). Close the coroutine and report it.
                if inspect.iscoroutine(result):
                    result.close()
                try:
                    self._on_awaitable_result(handler, event)
                except Exception:
                    self._log_hook_failure(self._on_awaitable_result, event)

    def _log_hook_failure(self, hook: object, event: Event) -> None:
        # A failing hook must not stop the remaining handlers, or the other
        # deferred events of the same commit.
        self._logger.exception("event hook %r raised for %s", hook, type(event).__name__)

    def _log_handler_error(
        self, handler: Callable[[Any], object], event: Event, exc: Exception
    ) -> None:
        self._logger.exception(
            "event handler %r failed for %s", handler, type(event).__name__, exc_info=exc)

    def _log_awaitable_result(self, handler: Callable[[Any], object], event: Event) -> None:
        self._logger.error(
            "event handler %r for %s returned an awaitable; handlers must be synchronous",
            handler, type(event).__name__)
