"""Tests for metastasis.tasks."""

import asyncio
import logging
import threading
from collections.abc import Callable

import pytest

from metastasis import Container, task
from metastasis.tasks import IntervalRunner, TaskRunner, to_thread_sync


async def until(condition: Callable[[], object], timeout: float = 2.0) -> None:
    """Wait for ``condition()`` to be true, failing after ``timeout`` seconds."""
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(poll(), timeout)


class FakeTime:
    """A clock, and a sleep that advances it. The sleep stops the runner after
    ``passes`` passes. The first sleep is the startup delay."""

    def __init__(self, passes: int, runner_box: list[IntervalRunner]) -> None:
        self.now = 1000.0
        self.slept: list[float] = []
        self.passes = passes
        self.box = runner_box

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        if len(self.slept) > self.passes:
            assert self.box[0]._stopping is not None
            self.box[0]._stopping.set()


def make_runner(passes: int, *, delay: float = 15, tick: float = 10) -> tuple[IntervalRunner, FakeTime]:
    box: list[IntervalRunner] = []
    fake = FakeTime(passes, box)
    runner = IntervalRunner(startup_delay=delay, tick=tick, clock=fake.clock,
                            wall_clock=fake.clock, sleep=fake.sleep)
    box.append(runner)
    return runner, fake


def live(**tasks: Callable[[], object]) -> IntervalRunner:
    """A runner on real time with no startup delay, running each task every second."""
    runner = IntervalRunner(startup_delay=0, tick=0.01)
    for name, fn in tasks.items():
        runner.add(name, 1, fn)
    return runner


def test_add_validates() -> None:
    runner: TaskRunner = IntervalRunner()
    runner.add("a", 1, lambda: None)
    with pytest.raises(ValueError, match="already added"):
        runner.add("a", 1, lambda: None)
    for every in (0, -5, 1.5, True):
        with pytest.raises(ValueError):
            runner.add("b", every, lambda: None)  # type: ignore[arg-type]


def test_startup_delay_comes_first() -> None:
    runner, fake = make_runner(passes=0, delay=15)
    ran: list[float] = []
    runner.add("a", 1, lambda: ran.append(fake.now))
    asyncio.run(runner.run())
    assert fake.slept == [15] and ran == []


def test_tasks_run_on_their_interval() -> None:
    runner, fake = make_runner(passes=7, delay=0, tick=10)
    ran: list[float] = []
    runner.add("every-20", 20, lambda: ran.append(fake.now))
    asyncio.run(runner.run())
    assert ran == [1000, 1020, 1040, 1060]  # passes every 10s from 1000 to 1060


def test_tasks_run_one_at_a_time_in_order() -> None:
    runner, _ = make_runner(passes=1, delay=0)
    log: list[str] = []

    async def slow() -> None:
        log.append("slow start")
        await asyncio.sleep(0.01)
        log.append("slow end")

    runner.add("first", 1, slow)
    runner.add("second", 1, lambda: log.append("second"))
    asyncio.run(runner.run())
    assert log[:3] == ["slow start", "slow end", "second"]


def test_failing_task_is_logged_and_loop_goes_on(caplog: pytest.LogCaptureFixture) -> None:
    runner, _ = make_runner(passes=2, delay=0, tick=10)
    ran: list[str] = []

    def boom() -> None:
        raise RuntimeError("no network")

    runner.add("boom", 10, boom)
    runner.add("after", 10, lambda: ran.append("after"))
    with caplog.at_level(logging.ERROR, logger="metastasis.tasks"):
        asyncio.run(runner.run())
    assert ran == ["after", "after"]
    info = {t.name: t for t in runner.list_tasks()}
    assert info["boom"].last_status == "error" and info["boom"].last_error == "no network"
    assert info["boom"].run_count == 2
    assert info["after"].last_status == "ok" and info["after"].last_error is None
    assert caplog.records and caplog.records[0].getMessage() == "scheduled task boom failed"


def test_list_tasks() -> None:
    runner, fake = make_runner(passes=0, delay=0)
    runner.add("a", 5, lambda: None)
    assert [(t.name, t.every, t.last_run, t.last_status, t.run_count)
            for t in runner.list_tasks()] == [("a", 5, None, "pending", 0)]
    asyncio.run(runner.run_due())
    (info,) = runner.list_tasks()
    assert info.last_run == fake.now and info.last_status == "ok" and info.run_count == 1


def test_intervals_use_scheduling_clock() -> None:
    ticks = iter([100.0, 101.0, 130.0])
    walls = iter([5000.0, 4000.0])  # the wall clock steps back between runs
    runner = IntervalRunner(clock=lambda: next(ticks), wall_clock=lambda: next(walls))
    ran: list[int] = []
    runner.add("a", 20, lambda: ran.append(1))
    asyncio.run(runner.run_due())  # 100: first run
    asyncio.run(runner.run_due())  # 101: not due
    asyncio.run(runner.run_due())  # 130: due
    assert len(ran) == 2
    assert runner.list_tasks()[0].last_run == 4000.0


def test_runner_works_under_a_second_event_loop() -> None:
    ticks = iter(range(0, 1000, 10))
    runner = IntervalRunner(clock=lambda: next(ticks))
    runner.add("a", 1, lambda: None)

    async def contended() -> None:
        await asyncio.gather(runner.run_due(), runner.run_due())

    asyncio.run(contended())
    asyncio.run(contended())
    assert runner.list_tasks()[0].run_count >= 2


def test_bind_hooks_adds_task_methods() -> None:
    class Sweeper:
        def __init__(self) -> None:
            self.swept = 0

        @task("sweep", every=30)
        def sweep(self) -> None:
            self.swept += 1

    c = Container()
    c.register(Sweeper)
    c.validate()
    runner, _ = make_runner(passes=0, delay=0)
    c.bind_hooks(tasks=runner)
    asyncio.run(runner.run_due())
    assert [t.name for t in runner.list_tasks()] == ["sweep"]
    assert c.resolve(Sweeper).swept == 1


# -- sync and async tasks ----------------------------------------------------------

def test_to_thread_sync_runs_in_a_thread() -> None:
    seen: list[int] = []

    def job() -> None:
        seen.append(threading.get_ident())

    wrapped = to_thread_sync(job)
    assert wrapped.__name__ == "job"

    async def scenario() -> int:
        await wrapped()
        return threading.get_ident()

    loop_thread = asyncio.run(scenario())
    assert seen and seen[0] != loop_thread


class AsyncJob:
    def __init__(self) -> None:
        self.ran: list[int] = []

    async def __call__(self) -> None:
        self.ran.append(threading.get_ident())


async def async_function() -> None:
    pass


@pytest.mark.parametrize("fn", [async_function, AsyncJob()])
def test_to_thread_sync_refuses_async(fn: Callable[[], object]) -> None:
    with pytest.raises(TypeError):
        to_thread_sync(fn)


def test_sync_task_runs_in_a_thread() -> None:
    seen: list[int] = []

    async def scenario() -> int:
        runner = IntervalRunner()
        runner.add("sync", 1, lambda: seen.append(threading.get_ident()))
        await runner.run_due()
        return threading.get_ident()

    loop_thread = asyncio.run(scenario())
    assert seen and seen[0] != loop_thread


def test_async_callable_object_runs_on_the_loop() -> None:
    job = AsyncJob()

    async def scenario() -> int:
        runner = IntervalRunner()
        runner.add("job", 1, job)
        await runner.run_due()
        return threading.get_ident()

    assert job.ran == [asyncio.run(scenario())]


def test_sync_callable_returning_a_coroutine() -> None:
    ran: list[str] = []

    async def body() -> None:
        ran.append("async body")

    runner = IntervalRunner()
    runner.add("wrapped", 1, lambda: body())
    asyncio.run(runner.run_due())
    assert ran == ["async body"] and runner.list_tasks()[0].last_status == "ok"


def test_cancelled_await_inside_a_task_is_a_failure(caplog: pytest.LogCaptureFixture) -> None:
    async def scenario() -> None:
        ran: list[str] = []

        async def victim() -> None:
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(fut.cancel)
            await fut

        runner = live(victim=victim, after=lambda: ran.append("after"))
        runner.start()
        await until(lambda: ran)
        await asyncio.wait_for(runner.stop(), 2)

    with caplog.at_level(logging.ERROR, logger="metastasis.tasks"):
        asyncio.run(scenario())
    assert any(r.getMessage() == "scheduled task victim failed" for r in caplog.records)


def test_loop_error_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    async def broken_sleep(seconds: float) -> None:
        raise RuntimeError("sleep broke")

    async def scenario() -> None:
        runner = IntervalRunner(sleep=broken_sleep)
        loop_task = runner.start()
        await asyncio.wait({loop_task})
        await runner.stop()

    with caplog.at_level(logging.ERROR, logger="metastasis.tasks"):
        asyncio.run(scenario())
    assert any(r.getMessage() == "the task loop stopped on an error" for r in caplog.records)


# -- start and stop ----------------------------------------------------------------

def test_start_and_stop() -> None:
    async def scenario() -> list[str]:
        ran: list[str] = []
        runner = live(a=lambda: ran.append("a"))
        loop_task = runner.start()
        assert runner.start() is loop_task
        await until(lambda: ran)
        await runner.stop()
        assert loop_task.done()
        return ran

    assert asyncio.run(scenario()) == ["a"]


@pytest.mark.parametrize("via_run", [False, True])
def test_stop_before_the_loop_runs(via_run: bool) -> None:
    async def scenario() -> bool:
        runner = live(a=lambda: None)
        if via_run:
            running = asyncio.ensure_future(runner.run())
            await asyncio.sleep(0)  # run() has called start()
        else:
            running = runner.start()
        # Awaited directly so stop() runs before the loop task starts. Inside
        # wait_for it would be a task scheduled after the loop's, hiding the race.
        await runner.stop()
        if via_run:
            await asyncio.sleep(0)  # let run() return
        return running.done()

    assert asyncio.run(asyncio.wait_for(scenario(), 2))


@pytest.mark.parametrize("via_run", [False, True])
def test_stop_cancels_a_stuck_task(via_run: bool) -> None:
    async def scenario() -> bool:
        started = asyncio.Event()
        cancelled: list[bool] = []

        async def stuck() -> None:
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        runner = live(stuck=stuck)
        running = asyncio.ensure_future(runner.run()) if via_run else runner.start()
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.wait_for(runner.stop(timeout=0.05), 2)
        if via_run:
            await asyncio.wait_for(running, 2)  # run() returns without CancelledError
        return running.done() and bool(cancelled)

    assert asyncio.run(scenario())


def test_cancelling_run_cancels_the_loop() -> None:
    async def scenario() -> bool:
        runner = live(a=lambda: None)
        running = asyncio.ensure_future(runner.run())
        await until(lambda: runner.list_tasks()[0].run_count)
        loop_task = runner.start()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        return loop_task.cancelled()

    assert asyncio.run(scenario())


def test_stop_starts_no_further_task() -> None:
    async def scenario() -> list[str]:
        log: list[str] = []
        started = asyncio.Event()

        async def first() -> None:
            log.append("first")
            started.set()
            await asyncio.sleep(0.05)

        async def second() -> None:
            log.append("second")

        runner = live(first=first, second=second)
        runner.start()
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.wait_for(runner.stop(), 2)
        return log

    assert asyncio.run(scenario()) == ["first"]


def test_start_during_pending_stop_runs_one_loop() -> None:
    async def scenario() -> int:
        running = 0
        most = 0
        release = asyncio.Event()

        async def job() -> None:
            nonlocal running, most
            running += 1
            most = max(most, running)
            await release.wait()
            running -= 1

        runner = live(job=job)
        runner.start()
        await until(lambda: running)
        stopping = asyncio.ensure_future(runner.stop(timeout=None))
        await asyncio.sleep(0.01)
        runner.start()  # a new loop; the old one must still end
        release.set()
        await asyncio.wait_for(stopping, 2)
        await asyncio.wait_for(runner.stop(), 2)
        return most

    assert asyncio.run(scenario()) == 1


def test_run_due_waits_for_the_loops_pass() -> None:
    async def scenario() -> int:
        running = 0
        most = 0

        async def job() -> None:
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.02)
            running -= 1

        runner = live(job=job)
        runner.start()
        await until(lambda: running)
        await runner.run_due()
        await asyncio.wait_for(runner.stop(), 2)
        return most

    assert asyncio.run(scenario()) == 1


def test_two_stops_both_wait() -> None:
    async def scenario() -> tuple[bool, bool]:
        release = asyncio.Event()

        async def slow() -> None:
            await release.wait()

        runner = live(slow=slow)
        loop_task = runner.start()
        await until(lambda: runner.list_tasks()[0].run_count)
        first = asyncio.ensure_future(runner.stop())
        second = asyncio.ensure_future(runner.stop())
        await asyncio.sleep(0.02)
        early = second.done()
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), 2)
        return early, loop_task.done()

    assert asyncio.run(scenario()) == (False, True)


def test_task_stops_its_own_runner() -> None:
    async def scenario() -> tuple[str, bool]:
        runner = IntervalRunner(startup_delay=0, tick=0.01)

        async def last() -> None:
            await runner.stop()

        runner.add("last", 1, last)
        loop_task = runner.start()
        await asyncio.wait_for(asyncio.wait({loop_task}), 2)
        return runner.list_tasks()[0].last_status, loop_task.done()

    assert asyncio.run(scenario()) == ("ok", True)
