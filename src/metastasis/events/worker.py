"""``HandlerWorker``, a daemon thread that runs the slow work event handlers hand off."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

# The documented default logger is the package logger, so __name__ is not used.
_logger = logging.getLogger("metastasis.events")


class WorkItem(NamedTuple):
    """A call to ``fn(*args)`` submitted to a ``HandlerWorker``."""

    fn: Callable[..., object]
    args: tuple[Any, ...]


class WorkFailureHook(Protocol):
    """Called as ``on_failure(item, exc)`` when running ``item`` raises ``exc``.

    It runs on the worker's thread inside the ``except`` block, so
    ``logger.exception`` works in it. The worker then moves on to the next
    item. Only an ``Exception`` reaches the hook. A ``BaseException`` ends
    the thread and is logged at CRITICAL instead, so a hook that resubmits
    failed work never resubmits a ``SystemExit`` or ``asyncio.CancelledError``.
    """

    def __call__(self, item: WorkItem, exc: Exception, /) -> None: ...


class HandlerWorker:
    """A daemon thread that runs submitted calls one at a time, in FIFO order.

    An event handler passes slow work, such as I/O or a network call, to a
    worker and returns, so the emitter is not blocked. A call that raises an
    ``Exception`` is passed to ``on_failure``, which by default logs it on
    ``logger`` (``metastasis.events`` unless given), and the worker carries
    on. The worker does not rate-limit calls.

    A call that raises a ``BaseException`` ends the thread. The exception is
    logged at CRITICAL with its traceback and is not passed to
    ``on_failure``. If calls are still queued and ``stop`` has not been
    called, the ending thread starts a replacement to run them. If the
    replacement cannot start, that is logged at CRITICAL and the next
    ``submit`` tries again. ``drain`` and ``stop`` do not wait for a thread
    that has ended.

    ``initializer``, if given, is called once at the start of each worker
    thread, before its first call, like ``ThreadPoolExecutor``'s. If it
    raises, the error is logged at CRITICAL and the thread ends without a
    replacement, since a new thread would run the same initializer. The
    queued calls wait for the next ``submit``, which starts a new thread.

    The thread starts on the first ``submit``. Call ``stop`` on shutdown and
    decide what to do with the calls it returns.
    """

    def __init__(
        self,
        name: str = "metastasis-handler-worker",
        *,
        on_failure: WorkFailureHook | None = None,
        logger: logging.Logger | None = None,
        initializer: Callable[[], None] | None = None,
    ) -> None:
        self._name = name
        self._initializer = initializer
        self._logger = logger if logger is not None else _logger
        self._on_failure = on_failure if on_failure is not None else self._log_failure
        self._items: deque[WorkItem] = deque()
        self._unfinished = 0  # submitted and neither finished nor handed back
        self._submitted = 0  # every call ever submitted
        self._settled = 0  # every call that finished or was handed back
        self._closed = False  # stop() was called: no new submissions
        self._cut = False  # stop() is done waiting: run nothing more
        self._running = False  # a thread is started and has not ended
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None

    def submit(self, fn: Callable[..., object], /, *args: Any) -> None:
        """Queue ``fn(*args)`` to run on the worker's thread after earlier calls.

        Returns immediately. Starts a thread if none is running, which
        happens on the first call and after a thread ended without a
        replacement. If the thread cannot be started, the call is not queued
        and the error propagates. Raises ``RuntimeError`` after ``stop``.
        """
        with self._cond:
            if self._closed:
                raise RuntimeError(f"{self._name} is stopped; it takes no more work")
            self._items.append(WorkItem(fn, args))
            self._unfinished += 1
            self._submitted += 1
            if not self._running:
                try:
                    self._start_thread()
                except BaseException:
                    self._items.pop()
                    self._unfinished -= 1
                    self._submitted -= 1
                    raise
            self._cond.notify_all()

    def _start_thread(self) -> None:
        """Start a worker thread. The caller must hold ``self._cond``."""
        thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        thread.start()
        # Setting these after start() is safe. The new thread reads them only
        # under the lock the caller holds, and its initializer touches neither.
        self._thread = thread
        self._running = True

    def drain(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for every call submitted so far to finish.

        Returns ``True`` if all of them finished or were returned by
        ``stop``. Calls submitted after ``drain`` starts are not waited for.
        Returns ``False`` as soon as the thread ends with calls still queued.
        Never call it from the worker's own thread.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            target = self._submitted  # do not wait for later submissions
            while self._settled < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._running:
                    return False
                self._cond.wait(remaining)
            return True

    def stop(self, timeout: float) -> list[WorkItem]:
        """Stop accepting work and return the calls that never started.

        Queued calls keep running for up to ``timeout`` seconds. The calls
        that did not start are returned, oldest first. A call still running
        at the deadline is not returned and may still finish on the daemon
        thread. If the thread has already ended, the queued calls are
        returned immediately. A second ``stop`` returns ``[]``.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            # When called from a call on the worker's own thread, that call
            # cannot finish while we wait, so return what is queued now.
            on_worker = self._thread is threading.current_thread()
            while self._unfinished and self._running and not self._cut and not on_worker:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            self._cut = True
            leftovers = list(self._items)
            self._items.clear()
            self._unfinished -= len(leftovers)
            self._settled += len(leftovers)
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(max(0.0, deadline - time.monotonic()))
        return leftovers

    def _run(self) -> None:
        try:
            if self._initializer is not None:
                try:
                    self._initializer()
                except BaseException as exc:
                    self._logger.critical(
                        "%s: the initializer raised %s; the thread ends, "
                        "and the next submit starts a new one",
                        self._name, type(exc).__name__, exc_info=exc)
                    return
            while True:
                with self._cond:
                    while not self._items and not self._closed:
                        self._cond.wait()
                    if self._cut or not self._items:
                        return
                    item = self._items.popleft()
                ended = True  # the thread ends if _call itself does not return
                try:
                    ended = self._call(item)
                finally:
                    with self._cond:
                        self._unfinished -= 1
                        self._settled += 1
                        if ended:
                            # Done under the same lock as the counters, so
                            # any later submit starts the next thread.
                            self._running = False
                            if self._items and not self._closed:
                                self._replace_thread()
                        self._cond.notify_all()
                if ended:
                    return
        finally:
            with self._cond:
                # A thread that ended on a BaseException may already have a
                # replacement. Only the current thread clears the flag.
                if self._thread is threading.current_thread():
                    self._running = False
                self._cond.notify_all()

    def _replace_thread(self) -> None:
        """Start a thread for the queued calls. The caller must hold ``self._cond``."""
        try:
            self._start_thread()
        except BaseException as exc:
            self._logger.critical(
                "%s: could not start a thread for the %d queued calls (%s); "
                "the next submit tries again",
                self._name, len(self._items), type(exc).__name__, exc_info=exc)

    def _call(self, item: WorkItem) -> bool:
        """Run ``item`` and return ``True`` if a ``BaseException`` ends the thread."""
        try:
            try:
                item.fn(*item.args)
            except Exception as exc:
                try:
                    self._on_failure(item, exc)
                except Exception:
                    # A failing hook must not end the thread.
                    self._logger.exception("%s: the failure hook raised", self._name)
        except BaseException as exc:
            self._logger.critical(
                "%s: %r raised %s; the thread ends, and a new one takes the queued calls",
                self._name, item.fn, type(exc).__name__, exc_info=exc)
            return True
        return False

    def _log_failure(self, item: WorkItem, exc: Exception) -> None:
        self._logger.exception("%s: %r failed", self._name, item.fn, exc_info=exc)
