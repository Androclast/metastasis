# metastasis.events

Typed events, an in-process bus to deliver them, and a worker thread for the
slow part of a handler. It uses only the standard library.

## Defining events

An event is a frozen, keyword-only dataclass that derives from `Event`. Give
every concrete event a `name`. It is the key consumers store, so you can
rename the class later but should never change `name`.

```python
from dataclasses import dataclass
from typing import ClassVar

from metastasis.events import Event


@dataclass(frozen=True, kw_only=True)
class OrderCreated(Event):
    name: ClassVar[str] = "order.created"
    order_id: int
```

Events compare by value. A class that keeps the empty `name` and has
subclasses is treated as a base for their shared fields.

`check_event_names(classes)` returns a sorted list of problems: empty names
on concrete events, and names used by more than one class (a subclass that
inherits its parent's name counts). Nothing checks this at import time, so
call it from a test. If you collect classes by walking
`Event.__subclasses__()`, events defined in your tests are included too, so
give them names or filter them out.

## Subscribing and emitting

```python
from metastasis.events import EventBus

bus = EventBus()
bus.subscribe(OrderCreated, lambda event: print(event.order_id))
bus.emit(OrderCreated(order_id=1))
```

`emit` calls the handlers synchronously, on the emitter's thread, in the order
they subscribed. Only handlers of the event's exact class are called, so a
handler for a base class never sees a subclass. Changes to the subscriptions
made during an emit take effect from the next emit. The bus is thread-safe.

A handler subscribed twice is called twice, and `unsubscribe` removes one
subscription. `subscribe` and `emit` raise `TypeError` for anything that is
not an `Event` class or instance, and `subscribe` also refuses async handlers.
Slow work belongs on a `HandlerWorker`.

Two options let you adapt the bus. `wrap_handler` wraps each handler in
`subscribe` and `unsubscribe`, and `unsubscribe` removes a stored wrapper
that compares equal to the new one. `dispatch_context` is a context manager
factory entered once around each dispatch, even when there are no handlers.

## Handler failures and hooks

A handler that raises an `Exception` does not stop the others. The bus passes
it to `on_handler_error(handler, event, exc)`, called inside the `except`
block. The default hook logs it with `logger.exception` on the
`metastasis.events` logger, or on the `logger` you pass to `EventBus`. A
`BaseException` such as `KeyboardInterrupt` propagates, and later handlers do
not run.

A handler that returns an awaitable, for example a sync wrapper around an
async function, is reported to `on_awaitable_result(handler, event)`, which
logs an error by default. The awaitable is never run, and a coroutine is
closed. If a hook raises, the bus logs that and carries on.

## Transactions

Pass a `transaction_probe` that returns the transaction open on the current
thread, or `None`. The returned object needs one method,
`after_commit(fn)`, which calls `fn()` after the commit and drops it on
rollback. `in_transaction_policy` then decides what `emit` does inside a
transaction:

- `"dispatch"` (the default) dispatches immediately.
- `"defer"` dispatches after the commit, to the handlers subscribed at that
  point. A rollback drops the event.
- `"raise"` raises `EmitInsideTransaction`, a `RuntimeError`.

`"defer"` and `"raise"` require a probe. `defer_until_commit(event)` defers a
single event under any policy, and raises `RuntimeError` when no transaction
is open or the bus has no probe.

```python
bus = EventBus(transaction_probe=current_transaction, in_transaction_policy="defer")
```

A handler failure during a deferred dispatch is reported through the hooks
and never raised into the commit. While the bus runs a deferred dispatch, an
emit from its handlers on the same thread is dispatched immediately without
asking the probe, since some units of work still report themselves open
while their callbacks run. A handler that needs its emits deferred to a new
transaction should hand that work to code outside the dispatch, such as a
`HandlerWorker`. Emits from other threads follow the policy as usual.

## Cancellable events

A `CancellableEvent` lets its handlers veto an action. Each handler checks
the event and may call `cancel(reason)`. Every handler runs, and the emitter
reads the result after `emit` returns.

```python
from metastasis.events import CancellableEvent


@dataclass(frozen=True, kw_only=True)
class RelayRequested(CancellableEvent):
    name: ClassVar[str] = "relay.requested"
    author_id: int
    text: str


def from_allowed_user(event: RelayRequested) -> None:
    if event.author_id != ALLOWED:
        event.cancel("not the allowed user")


def no_mass_mention(event: RelayRequested) -> None:
    if "@everyone" in event.text or "@here" in event.text:
        event.cancel("mass mention")


bus.subscribe(RelayRequested, from_allowed_user)
bus.subscribe(RelayRequested, no_mass_mention)

event = RelayRequested(author_id=7, text="hi")
bus.emit(event)
if not event.cancelled:
    relay(event)
```

`reasons` holds every reason in order, and a blank reason raises
`ValueError`. The cancellation state does not affect equality or `repr`.

A handler that raises or returns an awaitable cancels the event, so a check
that did not finish never lets the action through. Keep handlers that are not
checks, such as an audit log, on a separate event. A cancellable event is
always dispatched immediately, whatever the transaction policy, and
`defer_until_commit` refuses it.

## HandlerWorker

`HandlerWorker` runs submitted calls one at a time, in order, on a daemon
thread that starts on the first `submit`.

```python
from metastasis.events import HandlerWorker

mailer = HandlerWorker("mailer")
bus.subscribe(OrderCreated, lambda e: mailer.submit(send_mail, e.order_id))
...
unsent = mailer.stop(timeout=10)   # on shutdown: the calls that never started
```

A call that raises an `Exception` goes to `on_failure(item, exc)`, which logs
it by default, and the next call runs. A call that raises a `BaseException`
ends the thread and is logged at CRITICAL. A new thread then picks up the
queued calls. `initializer`, if given, runs at the start of each thread. If
it raises, the thread ends and the next `submit` starts a new one.

`drain(timeout)` waits for the calls submitted so far and returns whether
they finished. `stop(timeout)` refuses new work, lets queued calls run until
the timeout, and returns those that never started. A call still running at
the deadline is not returned. The worker does not rate-limit, so put any
spacing between calls in the calls themselves.
