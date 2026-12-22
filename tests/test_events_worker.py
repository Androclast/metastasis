"""HandlerWorker.

Waits are on events or on drain()/stop() with a timeout that only matters when
a test fails. Nothing sleeps to synchronize.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest

from metastasis.events import HandlerWorker, WorkItem

WAIT = 5.0  # seconds; reached only when something is broken


def _thread_named(name: str) -> bool:
    return any(t.name == name for t in threading.enumerate())


def _hold(worker: HandlerWorker, ran: list[int]) -> threading.Event:
    """Submit a call that blocks until the returned event is set, then appends 0."""
    started, release = threading.Event(), threading.Event()

    def held() -> None:
        started.set()
        release.wait(WAIT)
        ran.append(0)

    worker.submit(held)
    assert started.wait(WAIT)
    return release


def _dying_worker(name: str) -> tuple[HandlerWorker, threading.Event, list[threading.Thread]]:
    """A worker running a call that raises SystemExit once the event is set."""
    worker = HandlerWorker(name)
    started, release = threading.Event(), threading.Event()
    threads: list[threading.Thread] = []

    def leave() -> None:
        threads.append(threading.current_thread())
        started.set()
        release.wait(WAIT)
        raise SystemExit

    worker.submit(leave)
    assert started.wait(WAIT)
    return worker, release, threads


def _fail_thread_start(monkeypatch: pytest.MonkeyPatch, which: int) -> None:
    """Make the given Thread.start() call (1-based) raise. Others start normally."""
    real_start = threading.Thread.start
    starts: list[threading.Thread] = []

    def start(self: threading.Thread) -> None:
        starts.append(self)
        if len(starts) == which:
            raise RuntimeError("can't start new thread")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)


def test_no_thread_until_first_submit() -> None:
    worker = HandlerWorker("w-idle")
    assert worker.drain(0.0)
    assert not _thread_named("w-idle")
    assert worker.stop(WAIT) == []


def test_calls_run_on_one_named_daemon_thread() -> None:
    worker = HandlerWorker("w-thread")
    seen: list[tuple[threading.Thread, int, str]] = []
    for i in range(3):
        worker.submit(lambda n, s: seen.append((threading.current_thread(), n, s)), i, "x")
    assert worker.drain(WAIT)
    assert [(n, s) for _, n, s in seen] == [(0, "x"), (1, "x"), (2, "x")]
    threads = {t for t, _, _ in seen}
    assert len(threads) == 1
    [thread] = threads
    assert thread is not threading.current_thread()
    assert thread.daemon and thread.name == "w-thread"
    worker.stop(WAIT)


def test_submit_does_not_wait() -> None:
    worker = HandlerWorker()
    release = threading.Event()
    done = threading.Event()

    def slow() -> None:
        release.wait(WAIT)
        done.set()

    worker.submit(slow)
    assert not done.is_set()
    release.set()
    assert worker.drain(WAIT)
    assert done.is_set()
    worker.stop(WAIT)


def test_fifo_order() -> None:
    worker = HandlerWorker()
    order: list[int] = []
    for i in range(200):
        worker.submit(order.append, i)
    assert worker.drain(WAIT)
    assert order == list(range(200))
    worker.stop(WAIT)


def test_failing_call_is_reported() -> None:
    reported: list[tuple[WorkItem, Exception]] = []
    worker = HandlerWorker(on_failure=lambda item, exc: reported.append((item, exc)))
    order: list[int] = []
    boom = RuntimeError("boom")

    def bad(n: int) -> None:
        raise boom

    worker.submit(order.append, 1)
    worker.submit(bad, 2)
    worker.submit(order.append, 3)
    assert worker.drain(WAIT)
    assert order == [1, 3]
    assert reported == [(WorkItem(bad, (2,)), boom)]
    worker.stop(WAIT)


def test_falsy_failure_hook_is_used() -> None:
    class FalsyHook:
        def __init__(self) -> None:
            self.calls = 0

        def __len__(self) -> int:
            return 0

        def __call__(self, item: WorkItem, exc: Exception) -> None:
            self.calls += 1

    hook = FalsyHook()
    worker = HandlerWorker(on_failure=hook)
    worker.submit(lambda: 1 / 0)
    assert worker.drain(WAIT)
    assert hook.calls == 1
    worker.stop(WAIT)


def test_default_failure_hook_logs(caplog: pytest.LogCaptureFixture) -> None:
    worker = HandlerWorker("w-log")

    def bad() -> None:
        raise RuntimeError("boom")

    with caplog.at_level(logging.ERROR, logger="metastasis.events"):
        worker.submit(bad)
        assert worker.drain(WAIT)
    [record] = caplog.records
    assert record.name == "metastasis.events"
    assert record.msg == "%s: %r failed"
    assert record.args == ("w-log", bad)
    assert record.exc_info and isinstance(record.exc_info[1], RuntimeError)
    worker.stop(WAIT)


def test_raising_failure_hook_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    def broken_hook(item: WorkItem, exc: Exception) -> None:
        raise LookupError("hook broke")

    worker = HandlerWorker("w-hook", on_failure=broken_hook)
    after: list[int] = []
    with caplog.at_level(logging.ERROR, logger="metastasis.events"):
        worker.submit(lambda: 1 / 0)
        worker.submit(after.append, 1)
        assert worker.drain(WAIT)
    assert after == [1]
    assert [r.msg for r in caplog.records] == ["%s: the failure hook raised"]
    worker.stop(WAIT)


@pytest.mark.parametrize("exc_type", [SystemExit, KeyboardInterrupt, asyncio.CancelledError])
def test_base_exception_ends_thread(
    exc_type: type[BaseException], caplog: pytest.LogCaptureFixture,
) -> None:
    reported: list[tuple[WorkItem, Exception]] = []
    worker = HandlerWorker("w-fatal", on_failure=lambda item, exc: reported.append((item, exc)))
    threads: list[threading.Thread] = []
    raised = exc_type()

    def leave() -> None:
        threads.append(threading.current_thread())
        raise raised

    with caplog.at_level(logging.CRITICAL, logger="metastasis.events"):
        worker.submit(leave)
        assert worker.drain(WAIT)  # the call counts as finished
    threads[0].join(WAIT)
    assert not threads[0].is_alive()
    [record] = caplog.records
    assert record.name == "metastasis.events" and record.levelno == logging.CRITICAL
    assert record.args == ("w-fatal", leave, exc_type.__name__)
    assert record.exc_info and record.exc_info[1] is raised
    assert reported == []
    worker.stop(WAIT)


def test_queued_calls_run_on_replacement_thread() -> None:
    worker, release, threads = _dying_worker("w-restart")
    ran: list[tuple[int, threading.Thread]] = []
    worker.submit(lambda: ran.append((1, threading.current_thread())))
    release.set()
    assert worker.drain(WAIT)  # no further submit needed
    assert [n for n, _ in ran] == [1]
    new = ran[0][1]
    assert new is not threads[0] and new.name == "w-restart" and new.daemon
    worker.submit(lambda: ran.append((2, threading.current_thread())))
    assert worker.drain(WAIT)
    assert ran[1][1] is new
    assert worker.stop(WAIT) == []


def test_replacement_that_cannot_start(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _fail_thread_start(monkeypatch, 2)
    worker, release, threads = _dying_worker("w-no-replacement")
    ran: list[int] = []
    worker.submit(ran.append, 1)
    with caplog.at_level(logging.CRITICAL, logger="metastasis.events"):
        release.set()
        started = time.monotonic()
        assert not worker.drain(WAIT)  # returns when the thread ends, call still queued
    assert time.monotonic() - started < WAIT / 2
    assert [r.args for r in caplog.records][-1] == ("w-no-replacement", 1, "RuntimeError")
    threads[0].join(WAIT)
    worker.submit(ran.append, 2)
    assert worker.drain(WAIT)
    assert ran == [1, 2]
    assert worker.stop(WAIT) == []


def test_stop_after_thread_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    _fail_thread_start(monkeypatch, 2)
    worker, release, threads = _dying_worker("w-dead-stop")
    ran: list[int] = []
    worker.submit(ran.append, 1)
    release.set()
    threads[0].join(WAIT)
    started = time.monotonic()
    assert worker.stop(WAIT) == [WorkItem(ran.append, (1,))]
    assert time.monotonic() - started < WAIT / 2
    assert ran == []


def test_submit_when_thread_cannot_start(monkeypatch: pytest.MonkeyPatch) -> None:
    _fail_thread_start(monkeypatch, 1)
    worker = HandlerWorker()
    ran: list[int] = []
    with pytest.raises(RuntimeError, match="can't start new thread"):
        worker.submit(ran.append, 1)
    assert worker.drain(0.0)  # the refused call was never counted
    worker.submit(ran.append, 2)
    assert worker.drain(WAIT)
    assert ran == [2]
    assert worker.stop(WAIT) == []


def test_initializer_runs_per_thread() -> None:
    log: list[tuple[str, threading.Thread]] = []
    worker = HandlerWorker(
        "w-init", initializer=lambda: log.append(("init", threading.current_thread())))
    worker.submit(lambda: log.append(("call", threading.current_thread())))
    worker.submit(lambda: log.append(("call", threading.current_thread())))
    assert worker.drain(WAIT)
    assert [what for what, _ in log] == ["init", "call", "call"]
    assert len({t.ident for _, t in log}) == 1 and log[0][1].name == "w-init"
    first = log[0][1]

    def leave() -> None:
        raise SystemExit

    worker.submit(leave)  # ends the thread
    assert worker.drain(WAIT)
    first.join(WAIT)
    worker.submit(lambda: log.append(("call", threading.current_thread())))
    assert worker.drain(WAIT)
    assert [what for what, _ in log] == ["init", "call", "call", "init", "call"]
    assert log[3][1] is log[4][1] and log[3][1] is not first
    worker.stop(WAIT)


def test_raising_initializer(caplog: pytest.LogCaptureFixture) -> None:
    attempts: list[threading.Thread] = []
    broke = LookupError("no connection")

    def initializer() -> None:
        attempts.append(threading.current_thread())
        if len(attempts) == 1:
            raise broke

    worker = HandlerWorker("w-init-fails", initializer=initializer)
    ran: list[int] = []
    with caplog.at_level(logging.CRITICAL, logger="metastasis.events"):
        worker.submit(ran.append, 1)
        started = time.monotonic()
        assert not worker.drain(WAIT)  # the thread ended with the call still queued
    assert time.monotonic() - started < WAIT / 2
    [record] = caplog.records
    assert record.levelno == logging.CRITICAL
    assert record.args == ("w-init-fails", "LookupError")
    assert record.exc_info and record.exc_info[1] is broke
    attempts[0].join(WAIT)
    worker.submit(ran.append, 2)
    assert worker.drain(WAIT)
    assert ran == [1, 2] and len(attempts) == 2
    worker.stop(WAIT)


def test_drain_false_while_running() -> None:
    worker = HandlerWorker()
    release = _hold(worker, [])
    assert not worker.drain(0.0)
    release.set()
    assert worker.drain(WAIT)
    worker.stop(WAIT)


def test_drain_ignores_later_submissions() -> None:
    worker = HandlerWorker("w-drain-snapshot")
    release = threading.Event()
    ran: list[int] = []

    def again(n: int) -> None:
        ran.append(n)
        if n == 0:
            release.wait(WAIT)
        worker.submit(again, n + 1)  # keeps the queue busy forever

    worker.submit(again, 0)
    release.set()
    assert worker.drain(WAIT)
    assert ran[0] == 0
    worker.stop(0)


def test_stop_runs_queued_calls() -> None:
    worker = HandlerWorker()
    order: list[int] = []
    release = _hold(worker, order)
    for i in range(1, 6):
        worker.submit(order.append, i)
    release.set()
    assert worker.stop(WAIT) == []
    assert order == [0, 1, 2, 3, 4, 5]


def test_stop_returns_unstarted_calls() -> None:
    worker = HandlerWorker()
    ran: list[int] = []
    release = _hold(worker, ran)
    worker.submit(ran.append, 1)
    worker.submit(ran.append, 2)
    assert worker.stop(0.0) == [WorkItem(ran.append, (1,)), WorkItem(ran.append, (2,))]
    assert worker.stop(0.0) == []
    release.set()  # the running call is not returned, so it finishes
    assert worker.drain(WAIT)
    assert ran == [0]


def test_submit_after_stop() -> None:
    worker = HandlerWorker("w-stopped")
    worker.stop(WAIT)
    with pytest.raises(RuntimeError, match="w-stopped is stopped"):
        worker.submit(print)


def test_stop_ends_thread() -> None:
    worker = HandlerWorker("w-ends")
    worker.submit(lambda: None)
    assert worker.drain(WAIT)
    assert _thread_named("w-ends")
    worker.stop(WAIT)
    assert not _thread_named("w-ends")


def test_stop_from_worker_thread() -> None:
    worker = HandlerWorker("w-selfstop")
    queued = threading.Event()
    result: list[list[WorkItem]] = []
    took: list[float] = []

    def stopper() -> None:
        queued.wait(WAIT)
        started = time.monotonic()
        result.append(worker.stop(WAIT))
        took.append(time.monotonic() - started)

    worker.submit(stopper)
    worker.submit(print, "never")
    queued.set()
    assert worker.drain(WAIT)
    assert [item.args for item in result[0]] == [("never",)]
    assert took[0] < WAIT / 2
