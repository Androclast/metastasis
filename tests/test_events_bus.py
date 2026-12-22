"""EventBus dispatch, hooks and handler wrapping."""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import sys
import threading
from collections.abc import Callable, Coroutine, Generator
from dataclasses import dataclass
from typing import ClassVar

import pytest

from metastasis import EventSink
from metastasis.events import CancellableEvent, Event, EventBus


@dataclass(frozen=True, kw_only=True)
class Ping(Event):
    name: ClassVar[str] = "test.ping"
    n: int = 0


@dataclass(frozen=True, kw_only=True)
class Pong(Event):
    name: ClassVar[str] = "test.pong"


@dataclass(frozen=True, kw_only=True)
class Ask(CancellableEvent):
    name: ClassVar[str] = "test.ask"


WAIT = 5.0  # seconds; reached only when something is broken

Handler = Callable[[Event], object]


async def work(e: Event) -> None:
    pass


def fail(e: Event) -> None:
    raise RuntimeError("boom")


def returns_coroutine(e: Event) -> Coroutine[None, None, None]:
    return work(e)


class FalsyHook:
    """A hook that is falsy and counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __len__(self) -> int:
        return 0

    def __call__(self, *args: object) -> None:
        self.calls += 1


class Context:
    """A dispatch context that records entering and leaving."""

    def __init__(self, log: list[str]) -> None:
        self.log = log

    def __enter__(self) -> None:
        self.log.append("enter")

    def __exit__(self, *exc: object) -> None:
        self.log.append("exit")


class Wrapped:
    """A handler wrapper that compares by the handler it wraps."""

    def __init__(self, fn: Handler) -> None:
        self.fn = fn

    def __call__(self, event: Event) -> object:
        return self.fn(event)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Wrapped) and other.fn == self.fn

    def __hash__(self) -> int:
        return hash(self.fn)


# ---------- subscribing ----------


@pytest.mark.parametrize(("target", "message"), [
    ("ping", r"^subscribe to an Event class, not 'ping'$"),
    (int, r"^subscribe to an Event class, not <class 'int'>$"),
    (Ping(), "^subscribe to an Event class, not "),
])
def test_subscribe_refuses_non_event_class(target: object, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        EventBus().subscribe(target, print)  # type: ignore[arg-type]


class AsyncCall:
    async def __call__(self, e: Ping) -> None:
        pass


@pytest.mark.parametrize("handler", [work, AsyncCall()])
def test_subscribe_refuses_async_handler(handler: Handler) -> None:
    bus = EventBus()
    with pytest.raises(TypeError, match="^event handlers must be synchronous: "):
        bus.subscribe(Ping, handler)
    assert not bus.has_handlers(Ping)


def test_refuse_is_the_only_async_policy() -> None:
    EventBus(async_policy="refuse")
    with pytest.raises(ValueError, match="async_policy"):
        EventBus(async_policy="run")  # type: ignore[arg-type]


def test_subscribe_twice_unsubscribe_once() -> None:
    bus = EventBus()
    bus.unsubscribe(Ping, print)  # nothing subscribed: no error
    seen: list[Event] = []
    bus.subscribe(Ping, seen.append)
    bus.subscribe(Ping, seen.append)
    bus.unsubscribe(Ping, print)  # not subscribed: no error
    bus.emit(Ping(n=1))
    assert seen == [Ping(n=1)] * 2
    bus.unsubscribe(Ping, seen.append)
    bus.emit(Ping(n=2))
    assert seen[2:] == [Ping(n=2)]


def test_unsubscribe_handler_whose_eq_calls_bus() -> None:
    # unsubscribe compares handlers under the bus lock. A handler whose
    # __eq__ calls back into the bus must not deadlock it.
    bus = EventBus()

    class Reentrant:
        def __call__(self, e: Ping) -> None:
            pass

        def __eq__(self, other: object) -> bool:
            bus.has_handlers(Ping)
            return self is other

    first, second = Reentrant(), Reentrant()
    bus.subscribe(Ping, first)
    bus.subscribe(Ping, second)
    done = threading.Event()

    def remove() -> None:
        bus.unsubscribe(Ping, second)
        done.set()

    threading.Thread(target=remove, daemon=True).start()
    assert done.wait(WAIT)
    bus.unsubscribe(Ping, first)
    assert not bus.has_handlers(Ping)


def test_has_handlers_exact_class() -> None:
    bus = EventBus()
    assert not bus.has_handlers(Ping)
    bus.subscribe(Ping, print)
    assert bus.has_handlers(Ping)
    assert not bus.has_handlers(Pong) and not bus.has_handlers(Event)
    bus.unsubscribe(Ping, print)
    assert not bus.has_handlers(Ping)


def test_bus_is_an_event_sink() -> None:
    # The assignment is checked by mypy --strict.
    bus = EventBus()
    sink: EventSink = bus
    assert list(inspect.signature(bus.subscribe).parameters) == ["event_type", "fn"]
    sink.subscribe(fn=print, event_type=Ping)
    assert bus.has_handlers(Ping)


def test_subscribe_from_many_threads() -> None:
    bus = EventBus()
    seen: list[int] = []
    gate = threading.Barrier(8)

    def subscribe_many(k: int) -> None:
        gate.wait()
        for i in range(100):
            bus.subscribe(Ping, functools.partial(lambda v, e: seen.append(v), k * 100 + i))

    threads = [threading.Thread(target=subscribe_many, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    bus.emit(Ping())
    assert sorted(seen) == list(range(800))


def test_subscribe_while_emitting_reaches_earlier_handlers() -> None:
    # Each emit must call every handler whose subscribe() returned before it began.
    bus = EventBus()
    subscribed: list[int] = []
    calls: list[tuple[int, int]] = []  # (handler, emit)
    before: dict[int, set[int]] = {}  # emit -> handlers subscribed before it
    errors: list[BaseException] = []
    gate = threading.Barrier(8)

    def handler_for(k: int) -> Callable[[Ping], None]:
        return lambda e: calls.append((k, e.n))

    def subscriber(t: int) -> None:
        try:
            gate.wait()
            for i in range(50):
                bus.subscribe(Ping, handler_for(t * 50 + i))
                subscribed.append(t * 50 + i)
        except BaseException as exc:
            errors.append(exc)

    def emitter(t: int) -> None:
        try:
            gate.wait()
            for i in range(50):
                n = t * 50 + i
                before[n] = set(subscribed[:])
                bus.emit(Ping(n=n))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=subscriber, args=(t,)) for t in range(4)]
    threads += [threading.Thread(target=emitter, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(WAIT)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    reached: dict[int, set[int]] = {}
    for k, n in calls:
        reached.setdefault(n, set()).add(k)
    assert len(before) == 200
    missed = {n: ks - reached.get(n, set()) for n, ks in before.items()
              if not ks <= reached.get(n, set())}
    assert missed == {}


# ---------- emitting ----------


@pytest.mark.parametrize(("event", "message"), [
    ("ping", r"^emit an Event, not 'ping'$"),
    (Ping, "^emit an Event, not <class "),
    ({"name": "test.ping"}, "^emit an Event, not "),
])
def test_emit_refuses_non_event(event: object, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        EventBus().emit(event)  # type: ignore[arg-type]


def test_emit_exact_class_only() -> None:
    @dataclass(frozen=True, kw_only=True)
    class LoudPing(Ping):
        name: ClassVar[str] = "test.loud_ping"

    bus = EventBus()
    seen: list[str] = []
    bus.subscribe(Ping, lambda e: seen.append("ping"))
    bus.subscribe(Event, lambda e: seen.append("event"))
    bus.subscribe(LoudPing, lambda e: seen.append("loud"))
    bus.emit(LoudPing())
    assert seen == ["loud"]


def test_emit_in_registration_order() -> None:
    bus = EventBus()
    order: list[str] = []
    for label in "abcde":
        bus.subscribe(Ping, functools.partial(lambda label, e: order.append(label), label))
    bus.emit(Ping())
    assert order == list("abcde")


def test_emit_iterates_a_copy() -> None:
    bus = EventBus()
    seen: list[str] = []

    def late(e: Ping) -> None:
        seen.append("late")

    def first(e: Ping) -> None:
        seen.append("first")
        bus.subscribe(Ping, late)
        bus.unsubscribe(Ping, second)

    def second(e: Ping) -> None:
        seen.append("second")

    bus.subscribe(Ping, first)
    bus.subscribe(Ping, second)
    bus.emit(Ping())
    assert seen == ["first", "second"]
    seen.clear()
    bus.emit(Ping())
    assert seen == ["first", "late"]


def test_emit_is_synchronous_on_callers_thread() -> None:
    bus = EventBus()
    seen: list[int] = []
    bus.subscribe(Ping, lambda e: seen.append(threading.get_ident()))

    def emit_then_mark() -> None:
        bus.emit(Ping())
        seen.append(-threading.get_ident())  # after emit has returned

    emit_then_mark()
    me = threading.get_ident()
    assert seen == [me, -me]
    seen.clear()
    other = threading.Thread(target=emit_then_mark)
    other.start()
    other.join()
    assert other.ident is not None
    assert seen == [other.ident, -other.ident]


def test_return_value_is_ignored() -> None:
    def no_awaitable(h: object, e: Event) -> None:
        pytest.fail("reported a plain return value")

    bus = EventBus(on_awaitable_result=no_awaitable)
    bus.subscribe(Ping, lambda e: 42)
    bus.emit(Ping())


def test_dispatch_context() -> None:
    log: list[str] = []

    def interrupt(e: Event) -> None:
        raise KeyboardInterrupt

    bus = EventBus(dispatch_context=lambda: Context(log))
    bus.subscribe(Ping, lambda e: log.append("a"))
    bus.subscribe(Ping, lambda e: log.append("b"))
    bus.emit(Ping())
    bus.emit(Pong())  # no handlers: the context is still entered
    assert log == ["enter", "a", "b", "exit", "enter", "exit"]
    log.clear()
    bus.subscribe(Pong, interrupt)
    with pytest.raises(KeyboardInterrupt):
        bus.emit(Pong())
    assert log == ["enter", "exit"]


# ---------- handler failures ----------


def test_raising_handler_is_reported_and_others_run() -> None:
    reported: list[tuple[object, Event, Exception, object]] = []
    bus = EventBus(on_handler_error=lambda h, e, x: reported.append((h, e, x, sys.exc_info()[1])))
    seen: list[str] = []
    boom = RuntimeError("boom")

    def bad(e: Ping) -> None:
        raise boom

    bus.subscribe(Ping, lambda e: seen.append("before"))
    bus.subscribe(Ping, bad)
    bus.subscribe(Ping, lambda e: seen.append("after"))
    bus.emit(Ping(n=1))
    assert seen == ["before", "after"]
    # The hook runs inside the except block.
    assert reported == [(bad, Ping(n=1), boom, boom)]


def test_falsy_hooks_are_used() -> None:
    on_error, on_awaitable = FalsyHook(), FalsyHook()
    bus = EventBus(on_handler_error=on_error, on_awaitable_result=on_awaitable)
    bus.subscribe(Ping, fail)
    bus.subscribe(Ping, returns_coroutine)
    bus.emit(Ping())
    assert (on_error.calls, on_awaitable.calls) == (1, 1)


@pytest.mark.parametrize("logger", [None, "consumer.bus"])
def test_default_hooks_log(logger: str | None, caplog: pytest.LogCaptureFixture) -> None:
    name = logger or "metastasis.events"
    bus = EventBus(logger=logging.getLogger(logger) if logger else None)
    bus.subscribe(Ping, fail)
    bus.subscribe(Ping, returns_coroutine)
    with caplog.at_level(logging.ERROR, logger=name):
        bus.emit(Ping())
    error, awaitable = caplog.records
    assert (error.name, error.levelno) == (name, logging.ERROR)
    assert error.msg == "event handler %r failed for %s"
    assert error.args == (fail, "Ping")
    assert error.exc_info and isinstance(error.exc_info[1], RuntimeError)
    assert (awaitable.name, awaitable.levelno) == (name, logging.ERROR)
    assert awaitable.msg == (
        "event handler %r for %s returned an awaitable; handlers must be synchronous")
    assert awaitable.args == (returns_coroutine, "Ping")
    assert awaitable.exc_info is None


def test_coroutine_result_is_closed_and_reported() -> None:
    reported: list[tuple[object, Event]] = []
    bus = EventBus(on_awaitable_result=lambda h, e: reported.append((h, e)))
    ran: list[Event] = []
    made: list[Coroutine[None, None, None]] = []

    async def record(e: Event) -> None:
        ran.append(e)

    def wrapper(e: Ping) -> Coroutine[None, None, None]:
        made.append(record(e))
        return made[-1]

    after: list[Event] = []
    bus.subscribe(Ping, wrapper)
    bus.subscribe(Ping, after.append)
    bus.emit(Ping())
    assert ran == []
    assert inspect.getcoroutinestate(made[0]) == inspect.CORO_CLOSED
    assert reported == [(wrapper, Ping())]
    assert after == [Ping()]


def test_other_awaitable_is_reported_not_closed() -> None:
    class Pending:
        closed = False

        def __await__(self) -> Generator[None, None, None]:
            yield

        def close(self) -> None:
            self.closed = True

    pending = Pending()
    reported: list[object] = []
    bus = EventBus(on_awaitable_result=lambda h, e: reported.append(h))
    bus.subscribe(Ping, lambda e: pending)
    bus.emit(Ping())
    assert len(reported) == 1
    assert not pending.closed


def test_coroutine_result_not_run_inside_event_loop() -> None:
    ran: list[Event] = []

    async def record(e: Event) -> None:
        ran.append(e)

    async def main() -> None:
        bus = EventBus(on_awaitable_result=lambda h, e: None)
        bus.subscribe(Ping, lambda e: record(e))
        bus.emit(Ping())
        await asyncio.sleep(0)

    asyncio.run(main())
    assert ran == []


def test_base_exception_propagates() -> None:
    def not_reported(h: object, e: Event, x: Exception) -> None:
        pytest.fail("a BaseException was reported")

    def interrupt(e: Ping) -> None:
        raise KeyboardInterrupt

    bus = EventBus(on_handler_error=not_reported)
    after: list[Event] = []
    bus.subscribe(Ping, interrupt)
    bus.subscribe(Ping, after.append)
    with pytest.raises(KeyboardInterrupt):
        bus.emit(Ping())
    assert after == []


def test_raising_hook_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    def broken_error_hook(h: object, e: Event, x: Exception) -> None:
        raise LookupError("error hook broke")

    def broken_awaitable_hook(h: object, e: Event) -> None:
        raise LookupError("awaitable hook broke")

    bus = EventBus(on_handler_error=broken_error_hook,
                   on_awaitable_result=broken_awaitable_hook,
                   logger=logging.getLogger("consumer.bus"))
    after: list[Event] = []
    bus.subscribe(Ping, fail)
    bus.subscribe(Ping, returns_coroutine)
    bus.subscribe(Ping, after.append)
    with caplog.at_level(logging.ERROR, logger="consumer.bus"):
        bus.emit(Ping())
    assert after == [Ping()]
    assert [(r.name, r.msg) for r in caplog.records] == [
        ("consumer.bus", "event hook %r raised for %s")] * 2
    assert [r.args for r in caplog.records] == [
        (broken_error_hook, "Ping"), (broken_awaitable_hook, "Ping")]
    assert [str(r.exc_info[1]) for r in caplog.records if r.exc_info] == [
        "error hook broke", "awaitable hook broke"]


# ---------- wrap_handler ----------


def test_wrap_handler() -> None:
    wrapped: list[Handler] = []

    def wrap(fn: Handler) -> Handler:
        wrapped.append(fn)
        return Wrapped(fn)

    errors: list[object] = []
    bus = EventBus(wrap_handler=wrap, on_handler_error=lambda h, e, x: errors.append(h))
    seen: list[Event] = []
    bus.subscribe(Ping, seen.append)
    bus.subscribe(Ping, fail)
    bus.emit(Ping(n=1))
    assert wrapped == [seen.append, fail]
    assert seen == [Ping(n=1)]
    assert errors == [Wrapped(fail)]
    # The async check sees the handler before it is wrapped.
    with pytest.raises(TypeError, match="synchronous"):
        bus.subscribe(Ping, work)
    assert len(wrapped) == 2


def test_unsubscribe_removes_equal_wrapper() -> None:
    bus = EventBus(wrap_handler=Wrapped)
    seen: list[Event] = []
    bus.subscribe(Ping, seen.append)
    bus.unsubscribe(Ping, seen.append)
    bus.emit(Ping())
    assert seen == []
    assert not bus.has_handlers(Ping)


# ---------- cancellable events ----------


def test_cancellable_every_handler_runs() -> None:
    bus = EventBus()
    seen: list[bool] = []
    bus.subscribe(Ask, lambda e: e.cancel("first says no"))
    bus.subscribe(Ask, lambda e: seen.append(e.cancelled))
    event = Ask()
    bus.emit(event)
    assert seen == [True]
    assert event.reasons == ("first says no",)


def test_raising_handler_cancels_before_hook() -> None:
    cancelled_when_reported: list[bool] = []
    bus = EventBus(on_handler_error=lambda h, e, x: cancelled_when_reported.append(
        isinstance(e, Ask) and e.cancelled))
    after: list[Ask] = []

    def check(e: Ask) -> None:
        raise RuntimeError("boom")

    bus.subscribe(Ask, check)
    bus.subscribe(Ask, after.append)
    event = Ask()
    bus.emit(event)
    [reason] = event.reasons
    assert reason.endswith(".<locals>.check raised RuntimeError('boom')")
    assert cancelled_when_reported == [True]
    assert after == [event]


def test_awaitable_result_cancels() -> None:
    bus = EventBus(on_awaitable_result=lambda h, e: None)

    def check(e: Ask) -> object:
        return work(e)

    bus.subscribe(Ask, check)
    event = Ask()
    bus.emit(event)
    [reason] = event.reasons
    assert reason.endswith(".<locals>.check returned an awaitable, which never ran")
