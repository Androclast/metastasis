"""EventBus emits inside a transaction."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import ClassVar, Literal

import pytest

from metastasis.events import (
    CancellableEvent, EmitInsideTransaction, Event, EventBus, TxHandle)

Policy = Literal["dispatch", "defer", "raise"]
POLICIES: list[Policy] = ["dispatch", "defer", "raise"]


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


class FakeTx:
    """Runs callbacks on commit and drops them on rollback.

    It keeps reporting itself open while commit() runs the callbacks.
    """

    def __init__(self) -> None:
        self.callbacks: list[Callable[[], object]] = []

    def after_commit(self, fn: Callable[[], object], /) -> None:
        self.callbacks.append(fn)

    def commit(self) -> None:
        callbacks, self.callbacks = self.callbacks, []
        for fn in callbacks:
            fn()

    def rollback(self) -> None:
        self.callbacks = []


class Probe:
    """Returns the open transaction, or None, and counts its calls."""

    def __init__(self) -> None:
        self.tx: FakeTx | None = None
        self.calls = 0

    def __call__(self) -> TxHandle | None:
        self.calls += 1
        return self.tx

    def begin(self) -> FakeTx:
        self.tx = FakeTx()
        return self.tx


def _bus(
    policy: Policy,
    probe: Probe | None = None,
    dispatch_context: Callable[[], AbstractContextManager[object]] | None = None,
) -> tuple[EventBus, list[Event]]:
    bus = EventBus(transaction_probe=probe, in_transaction_policy=policy,
                   dispatch_context=dispatch_context)
    seen: list[Event] = []
    bus.subscribe(Ping, seen.append)
    return bus, seen


def test_unknown_policy() -> None:
    with pytest.raises(ValueError, match="in_transaction_policy"):
        EventBus(in_transaction_policy="later")  # type: ignore[arg-type]


@pytest.mark.parametrize("policy", ["defer", "raise"])
def test_policy_needs_probe(policy: Policy) -> None:
    with pytest.raises(ValueError, match="needs a transaction_probe"):
        EventBus(in_transaction_policy=policy)


def test_no_probe_dispatches_now() -> None:
    bus, seen = _bus("dispatch")
    bus.emit(Ping())
    assert seen == [Ping()]


@pytest.mark.parametrize("policy", POLICIES)
def test_no_open_transaction_dispatches_now(policy: Policy) -> None:
    bus, seen = _bus(policy, Probe())
    bus.emit(Ping())
    assert seen == [Ping()]


def test_unit_of_work_with_none_callback_is_tx_handle() -> None:
    # Checked by mypy --strict: after_commit(fn: Callable[[], None]) satisfies TxHandle.
    class UnitOfWork:
        def __init__(self) -> None:
            self.callbacks: list[Callable[[], None]] = []

        def after_commit(self, fn: Callable[[], None]) -> None:
            self.callbacks.append(fn)

    uow = UnitOfWork()
    handle: TxHandle = uow
    seen: list[Event] = []
    bus = EventBus(transaction_probe=lambda: handle, in_transaction_policy="defer")
    bus.subscribe(Ping, seen.append)
    bus.emit(Ping())
    assert seen == []
    for callback in uow.callbacks:
        callback()
    assert seen == [Ping()]


def test_dispatch_policy_is_default() -> None:
    probe = Probe()
    tx = probe.begin()
    bus = EventBus(transaction_probe=probe)
    seen: list[Event] = []
    bus.subscribe(Ping, seen.append)
    bus.emit(Ping())
    assert seen == [Ping()]
    assert tx.callbacks == []
    assert probe.calls == 0  # the probe is not asked


def test_defer_dispatches_on_commit_in_order() -> None:
    probe = Probe()
    bus, seen = _bus("defer", probe)
    tx = probe.begin()
    bus.emit(Ping(n=1))
    bus.emit(Ping(n=2))
    assert seen == []
    tx.commit()
    assert seen == [Ping(n=1), Ping(n=2)]


def test_defer_drops_on_rollback() -> None:
    probe = Probe()
    bus, seen = _bus("defer", probe)
    tx = probe.begin()
    bus.emit(Ping())
    tx.rollback()
    tx.commit()
    assert seen == []


def test_deferred_event_uses_handlers_at_commit() -> None:
    probe = Probe()
    bus, seen = _bus("defer", probe)
    late: list[Event] = []
    tx = probe.begin()
    bus.emit(Ping())
    bus.unsubscribe(Ping, seen.append)
    bus.subscribe(Ping, late.append)
    tx.commit()
    assert seen == [] and late == [Ping()]


@pytest.mark.parametrize("policy", ["defer", "raise"])
def test_emit_from_deferred_handler_dispatches_now(policy: Policy) -> None:
    probe = Probe()
    bus = EventBus(transaction_probe=probe, in_transaction_policy=policy)
    pongs: list[Event] = []
    bus.subscribe(Ping, lambda e: bus.emit(Pong()))
    bus.subscribe(Pong, pongs.append)
    tx = probe.begin()
    bus.defer_until_commit(Ping())
    tx.commit()
    assert pongs == [Pong()]
    assert tx.callbacks == []  # nothing handed to the committed transaction


def test_defer_until_commit_from_deferred_handler_dispatches_now() -> None:
    probe = Probe()
    bus = EventBus(transaction_probe=probe, in_transaction_policy="defer")
    pongs: list[Event] = []
    bus.subscribe(Ping, lambda e: bus.defer_until_commit(Pong()))
    bus.subscribe(Pong, pongs.append)
    tx = probe.begin()
    bus.emit(Ping())
    tx.commit()
    assert pongs == [Pong()] and tx.callbacks == []


def test_defers_again_after_deferred_dispatch() -> None:
    probe = Probe()
    bus, seen = _bus("defer", probe)
    bus.subscribe(Pong, lambda e: 1 / 0)  # a failing handler still ends the dispatch
    tx = probe.begin()
    bus.emit(Pong())
    tx.commit()
    bus.emit(Ping())
    assert seen == [] and len(tx.callbacks) == 1


def test_other_threads_still_defer_during_deferred_dispatch() -> None:
    probe = Probe()
    bus = EventBus(transaction_probe=probe, in_transaction_policy="defer")
    pongs: list[Event] = []

    def emit_from_another_thread(e: Ping) -> None:
        other = threading.Thread(target=bus.emit, args=(Pong(),))
        other.start()
        other.join()

    bus.subscribe(Ping, emit_from_another_thread)
    bus.subscribe(Pong, pongs.append)
    tx = probe.begin()
    bus.emit(Ping())
    tx.commit()
    assert pongs == []
    assert len(tx.callbacks) == 1


def test_deferred_handler_failure_is_reported() -> None:
    probe = Probe()
    reported: list[Exception] = []
    bus = EventBus(transaction_probe=probe, in_transaction_policy="defer",
                   on_handler_error=lambda h, e, x: reported.append(x))
    after: list[Event] = []
    bus.subscribe(Ping, lambda e: 1 / 0)
    bus.subscribe(Ping, after.append)
    tx = probe.begin()
    bus.emit(Ping())
    tx.commit()  # does not raise
    assert [type(x) for x in reported] == [ZeroDivisionError]
    assert after == [Ping()]


def test_raising_hook_at_commit(caplog: pytest.LogCaptureFixture) -> None:
    probe = Probe()

    def broken_hook(h: object, e: Event, x: Exception) -> None:
        raise LookupError("hook broke")

    bus = EventBus(transaction_probe=probe, in_transaction_policy="defer",
                   on_handler_error=broken_hook)
    after: list[Event] = []
    bus.subscribe(Ping, lambda e: 1 / 0 if e == Ping(n=1) else None)
    bus.subscribe(Ping, after.append)
    tx = probe.begin()
    bus.emit(Ping(n=1))
    bus.emit(Ping(n=2))
    with caplog.at_level(logging.ERROR, logger="metastasis.events"):
        tx.commit()  # does not raise
    assert after == [Ping(n=1), Ping(n=2)]
    assert [r.args for r in caplog.records] == [(broken_hook, "Ping")]


def test_raise_policy() -> None:
    probe = Probe()
    bus, seen = _bus("raise", probe)
    tx = probe.begin()
    with pytest.raises(EmitInsideTransaction, match=r"^emit\(Ping\) inside an open transaction"):
        bus.emit(Ping())
    assert seen == [] and tx.callbacks == []
    assert issubclass(EmitInsideTransaction, RuntimeError)


@pytest.mark.parametrize("method", ["emit", "defer_until_commit"])
def test_non_event_refused_before_probe(method: str) -> None:
    probe = Probe()
    bus, _seen = _bus("raise", probe)
    probe.begin()
    with pytest.raises(TypeError, match="^emit an Event, not "):
        getattr(bus, method)("ping")
    assert probe.calls == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_defer_until_commit_under_every_policy(policy: Policy) -> None:
    probe = Probe()
    bus, seen = _bus(policy, probe)
    tx = probe.begin()
    bus.defer_until_commit(Ping())
    assert seen == []
    tx.commit()
    assert seen == [Ping()]


def test_defer_until_commit_without_transaction() -> None:
    bus, seen = _bus("defer", Probe())
    with pytest.raises(RuntimeError, match=r"^defer_until_commit\(Ping\) with no open transaction"):
        bus.defer_until_commit(Ping())
    no_probe, seen_too = _bus("dispatch")
    with pytest.raises(RuntimeError,
                       match=r"^defer_until_commit\(Ping\): no transaction_probe is configured"):
        no_probe.defer_until_commit(Ping())
    assert seen == [] and seen_too == []


def test_dispatch_context_wraps_deferred_dispatch() -> None:
    log: list[str] = []

    class Context:
        def __enter__(self) -> None:
            log.append("enter")

        def __exit__(self, *exc: object) -> None:
            log.append("exit")

    probe = Probe()
    bus, seen = _bus("defer", probe, dispatch_context=Context)
    tx = probe.begin()
    bus.emit(Ping(n=1))
    assert log == [] and seen == []
    tx.commit()
    assert seen == [Ping(n=1)]
    assert log == ["enter", "exit"]


@pytest.mark.parametrize("policy", POLICIES)
def test_cancellable_dispatches_now(policy: Policy) -> None:
    probe = Probe()
    bus = EventBus(transaction_probe=probe, in_transaction_policy=policy)
    bus.subscribe(Ask, lambda e: e.cancel("no"))
    tx = probe.begin()
    event = Ask()
    bus.emit(event)
    assert event.reasons == ("no",)
    assert tx.callbacks == [] and probe.calls == 0


def test_defer_until_commit_refuses_cancellable() -> None:
    probe = Probe()
    bus = EventBus(transaction_probe=probe, in_transaction_policy="defer")
    asked: list[Ask] = []
    bus.subscribe(Ask, asked.append)
    tx = probe.begin()
    with pytest.raises(TypeError, match=(r"^defer_until_commit\(Ask\): a CancellableEvent "
                                         "is dispatched at once")):
        bus.defer_until_commit(Ask())
    tx.commit()
    assert asked == []
