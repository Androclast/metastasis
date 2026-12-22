"""Typed events and an in-process bus for them.

An event is a frozen, keyword-only dataclass that derives from ``Event``.
Its ``name`` class attribute is the key consumers store, for example in a
notification setting or a log. You can rename the class freely, but changing
``name`` breaks stored data.

    bus = EventBus()
    bus.subscribe(OrderCreated, handler)   # handler receives the event instance
    bus.emit(OrderCreated(order_id=1))

``emit`` calls the handlers synchronously, on the emitter's thread, in the
order they subscribed. Only handlers of the event's exact class are called,
never those of a base class. A handler that raises is reported, and the
remaining handlers still run. The bus has no retries, queues or per-handler
threads. To report a batch, emit one event for the whole batch.

A ``CancellableEvent`` lets handlers veto an action. Each handler may call
``cancel(reason)``, and the emitter checks ``cancelled`` after ``emit``
returns. Such an event is always dispatched immediately, and a handler that
raises cancels it.

Handlers must be plain functions. ``subscribe`` refuses an async handler,
because an emit can come from an event-loop task, a request's worker thread
or a background thread, and no single way of running a coroutine suits all
three. A handler with slow work passes it to a ``HandlerWorker`` and returns.

Inside a database transaction, an emit can be dispatched immediately,
deferred until the commit, or refused. Configure this with
``EventBus(transaction_probe=..., in_transaction_policy=...)``.
``defer_until_commit`` defers a single emit explicitly.

The code lives in ``event`` (``Event``, ``CancellableEvent``,
``check_event_names``), ``bus`` (``EventBus`` and its hooks) and ``worker``
(``HandlerWorker``).

The public API is the names in ``__all__``. Every other name is internal,
whether or not it starts with ``_``.
"""

from __future__ import annotations

from .bus import (
    AwaitableResultHook, EmitInsideTransaction, EventBus, HandlerErrorHook, TxHandle)
from .event import CancellableEvent, Event, check_event_names
from .worker import HandlerWorker, WorkFailureHook, WorkItem

__all__ = [
    "AwaitableResultHook",
    "CancellableEvent",
    "EmitInsideTransaction",
    "Event",
    "EventBus",
    "HandlerErrorHook",
    "HandlerWorker",
    "TxHandle",
    "WorkFailureHook",
    "WorkItem",
    "check_event_names",
]
