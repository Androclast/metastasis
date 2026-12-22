"""Tasks: the ``TaskRunner`` protocol, ``IntervalRunner`` and ``to_thread_sync``.

Any object with ``add(name, every, fn)`` is a ``TaskRunner``, and
``Container.bind_hooks(tasks=...)`` adds every ``@task`` method to it.
``IntervalRunner`` is a small asyncio runner for projects without a scheduler.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from .container import TaskRunner

__all__ = ["TaskRunner", "IntervalRunner", "TaskInfo", "to_thread_sync"]

_logger = logging.getLogger("metastasis.tasks")


Status = Literal["pending", "ok", "error"]


@dataclasses.dataclass(frozen=True)
class TaskInfo:
    """What ``IntervalRunner.list_tasks()`` reports about one task.

    ``last_run`` and ``run_count`` change when a run starts, ``last_status``
    when it ends.
    """

    name: str
    every: int
    last_run: float | None
    last_status: Status
    last_error: str | None
    run_count: int


@dataclasses.dataclass
class _Task:
    name: str
    every: int
    fn: Callable[[], Awaitable[None]]
    last_run: float | None = None  # wall-clock time, for TaskInfo
    last_tick: float | None = None  # the scheduling clock, for intervals
    last_status: Status = "pending"
    last_error: str | None = None
    run_count: int = 0


def _is_async(fn: Callable[..., Any]) -> bool:
    """Whether ``fn``, or its ``__call__``, is a coroutine function."""
    return (inspect.iscoroutinefunction(fn)
            or inspect.iscoroutinefunction(getattr(type(fn), "__call__", None)))


class IntervalRunner:
    """A ``TaskRunner`` that runs tasks on fixed intervals in an asyncio loop.

    After ``startup_delay`` seconds it wakes every ``tick`` seconds and runs,
    one at a time in the order added, each task whose last run began at
    least ``every`` seconds ago. Exceptions are logged and recorded. Runs
    never overlap and missed runs are not made up.

    Intervals use ``clock`` (monotonic) and ``last_run`` uses ``wall_clock``.
    ``sleep`` replaces the waits in tests, and with it ``stop()`` takes
    effect only when the current sleep returns.
    """

    def __init__(self, *, startup_delay: float = 15.0, tick: float = 15.0,
                 clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], float] = time.time,
                 logger: logging.Logger | None = None,
                 sleep: Callable[[float], Awaitable[None]] | None = None) -> None:
        if startup_delay < 0 or tick <= 0:
            raise ValueError("startup_delay must be >= 0 and tick > 0")
        self._startup_delay = startup_delay
        self._tick = tick
        self._clock = clock
        self._wall_clock = wall_clock
        self._logger = logger or _logger
        self._sleep = sleep
        self._tasks: list[_Task] = []
        self._stopping: asyncio.Event | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._pass_lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def add(self, name: str, every: int, fn: Callable[..., Any]) -> None:
        """Run ``fn()`` every ``every`` seconds (a positive int) under a unique
        ``name``. A sync ``fn`` runs in a worker thread."""
        if isinstance(every, bool) or not isinstance(every, int) or every <= 0:
            raise ValueError(f"every must be a positive int of seconds, not {every!r}")
        if any(t.name == name for t in self._tasks):
            raise ValueError(f"a task named {name!r} is already added")
        run = fn if _is_async(fn) else to_thread_sync(fn)
        self._tasks.append(_Task(name, every, run))

    def list_tasks(self) -> list[TaskInfo]:
        """Every task, in the order added, with how its last run went."""
        return [TaskInfo(t.name, t.every, t.last_run, t.last_status, t.last_error, t.run_count)
                for t in self._tasks]

    async def run_due(self) -> None:
        """Run every task that is due now, after any pass already running."""
        await self._pass(None)

    def _lock(self) -> asyncio.Lock:
        # One lock per event loop, for runners reused across asyncio.run() calls.
        loop = asyncio.get_running_loop()
        if self._pass_lock is None or self._lock_loop is not loop:
            self._pass_lock, self._lock_loop = asyncio.Lock(), loop
        return self._pass_lock

    async def _pass(self, stopping: asyncio.Event | None) -> None:
        async with self._lock():
            now = self._clock()
            for task in list(self._tasks):
                if stopping is not None and stopping.is_set():
                    return  # stop() was called, so start no new task
                if task.last_tick is not None and now - task.last_tick < task.every:
                    continue
                await self._run_one(task, now)

    async def _run_one(self, task: _Task, now: float) -> None:
        task.last_tick = now
        task.last_run = self._wall_clock()
        task.run_count += 1
        try:
            result = task.fn()
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError as exc:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise  # the loop itself is being cancelled
            # Something the task awaited was cancelled: an ordinary failure.
            self._record_failure(task, exc)
        except Exception as exc:
            self._record_failure(task, exc)
        else:
            task.last_status = "ok"
            task.last_error = None

    def _record_failure(self, task: _Task, exc: BaseException) -> None:
        task.last_status = "error"
        task.last_error = str(exc) or type(exc).__name__
        self._logger.error("scheduled task %s failed", task.name, exc_info=exc)

    async def run(self) -> None:
        """Run the loop and return when ``stop()`` ends it.

        Cancelling the caller cancels the loop. A ``stop()`` before ``run()``
        begins has no effect, so use ``start()`` if that can happen."""
        loop_task = self.start()
        try:
            await loop_task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise

    async def _loop(self, stopping: asyncio.Event) -> None:
        if not await self._wait(stopping, self._startup_delay):
            return
        while not stopping.is_set():
            await self._pass(stopping)
            if not await self._wait(stopping, self._tick):
                return

    def start(self) -> asyncio.Task[None]:
        """Run the loop as a task on the running event loop and return it.

        Until ``stop()``, calling it again returns the same task. A ``stop()``
        right after ``start()`` works even before the loop has run.
        """
        stopping_old = self._stopping is not None and self._stopping.is_set()
        if self._loop_task is None or self._loop_task.done() or stopping_old:
            stopping = self._stopping = asyncio.Event()
            self._loop_task = asyncio.get_running_loop().create_task(self._loop(stopping))
            self._loop_task.add_done_callback(self._loop_ended)
        return self._loop_task

    def _loop_ended(self, loop_task: asyncio.Task[None]) -> None:
        if not loop_task.cancelled() and loop_task.exception() is not None:
            self._logger.error("the task loop stopped on an error",
                               exc_info=loop_task.exception())

    async def stop(self, timeout: float | None = 30.0) -> None:
        """Stop the loop and wait for it to end.

        No task starts after ``stop()``. The running task gets ``timeout``
        seconds (``None`` for no limit), then the loop is cancelled. A sync
        task's thread cannot be interrupted and keeps running, so a restarted
        runner may run that task alongside it. Called from one of the
        runner's own tasks, ``stop()`` returns at once.
        """
        if self._stopping is not None:
            self._stopping.set()
        loop_task = self._loop_task
        if loop_task is None:
            return
        if loop_task is asyncio.current_task():
            return  # a task of this loop is stopping it, so waiting would deadlock
        done, _ = await asyncio.wait({loop_task}, timeout=timeout)
        if not done:
            loop_task.cancel()
            await asyncio.wait({loop_task})
        if self._loop_task is loop_task:
            self._loop_task = None

    async def _wait(self, stopping: asyncio.Event, seconds: float) -> bool:
        """Sleep ``seconds`` or until ``stop()``. False if stopping."""
        if self._sleep is not None:
            await self._sleep(seconds)
        else:
            try:
                await asyncio.wait_for(stopping.wait(), timeout=seconds)
            except TimeoutError:
                pass
        return not stopping.is_set()


def to_thread_sync(fn: Callable[[], Any]) -> Callable[[], Awaitable[None]]:
    """Wrap a sync task so it runs in a worker thread, off the event loop.

    The wrapper keeps ``fn``'s name, and awaits on the loop any awaitable
    ``fn`` returns.
    """
    if _is_async(fn):
        raise TypeError(f"{fn!r} is already async; to_thread_sync wraps a sync function")

    @functools.wraps(fn)
    async def run_in_thread() -> None:
        result = await asyncio.to_thread(fn)
        if inspect.isawaitable(result):
            await result

    return run_in_thread
