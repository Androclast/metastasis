"""bind_hooks(), and start() and stop() in dependency order."""

import asyncio
import threading
from abc import ABC
from collections.abc import Callable, Sequence

import pytest

from metastasis.container import Container, EventSink, TaskRunner
from metastasis.errors import HookShapeError, RegistrationError
from metastasis.markers import extension_point, handles, provides, task


class Placed:
    pass


class Shipped:
    pass


class Bus:
    def __init__(self) -> None:
        self.subscribed: list[tuple[type, Callable[..., object]]] = []

    def subscribe(self, event_type: type, fn: Callable[..., object]) -> None:
        self.subscribed.append((event_type, fn))


class Runner:
    def __init__(self) -> None:
        self.added: list[tuple[str, int, Callable[..., object]]] = []

    def add(self, name: str, every: int, fn: Callable[..., object]) -> None:
        self.added.append((name, every, fn))


class Listener:
    def __init__(self) -> None:
        self.seen: list[object] = []

    @handles(Placed, Shipped)
    def on_order(self, event: object) -> None:
        self.seen.append(event)

    @handles(Placed)
    async def on_placed_async(self, event: Placed) -> None:
        pass

    @task("sweep", every=30)
    def sweep(self) -> None:
        pass


def container(*classes: type) -> Container:
    c = Container()
    for cls in classes:
        c.register(cls)
    c.validate()
    return c


def bound(c: Container) -> Bus:
    bus = Bus()
    c.bind_hooks(events=bus, tasks=Runner())
    return bus


# -- bind_hooks ----------------------------------------------------------------

def test_binds_marked_methods_of_built_singletons() -> None:
    c = container(Listener)
    bus, runner = Bus(), Runner()
    events: EventSink = bus
    tasks: TaskRunner = runner
    c.bind_hooks(events=events, tasks=tasks)
    listener = c.resolve(Listener)
    assert sorted((e.__name__, f.__name__) for e, f in bus.subscribed) == [
        ("Placed", "on_order"), ("Placed", "on_placed_async"), ("Shipped", "on_order")]
    assert all(f.__self__ is listener for _, f in bus.subscribed)  # type: ignore[attr-defined]
    assert [(n, e) for n, e, _ in runner.added] == [("sweep", 30)]
    dict(bus.subscribed)[Shipped]("x")
    assert listener.seen == ["x"]


def test_binds_factory_built_singletons() -> None:
    c = Container()
    c.register_factory(Listener, Listener)
    c.validate()
    assert len(bound(c).subscribed) == 3


def test_binds_inherited_marks() -> None:
    class Child(Listener):
        pass

    assert len(bound(container(Child)).subscribed) == 3


def test_binds_an_instance_once_across_interfaces() -> None:
    class IA(ABC):
        pass

    class IB(ABC):
        pass

    @provides(IA, IB)
    class Both(IA, IB):
        @handles(Placed)
        def on_placed(self, event: Placed) -> None:
            pass

    c = container(Both)
    bus = Bus()
    c.bind_hooks(events=bus)
    assert len(bus.subscribed) == 1


def test_binds_extension_point_providers_once() -> None:
    @extension_point
    class IPlugin(ABC):
        pass

    @provides(IPlugin)
    class Plugin(IPlugin):
        @handles(Placed)
        def on_placed(self, event: Placed) -> None:
            pass

    class HostA:
        def __init__(self, plugins: Sequence[IPlugin]) -> None:
            self.plugins = plugins

    class HostB:
        def __init__(self, plugins: Sequence[IPlugin]) -> None:
            self.plugins = plugins

    c = container(Plugin, HostA, HostB)
    c.seal()
    assert c.resolve(HostA).plugins[0] is c.resolve(HostB).plugins[0]
    bus = Bus()
    c.bind_hooks(events=bus)
    c.bind_hooks(events=bus)
    assert len(bus.subscribed) == 1


def test_second_call_binds_only_new_singletons() -> None:
    class Late:
        @handles(Shipped)
        def on_shipped(self, event: Shipped) -> None:
            pass

    c = container(Listener)
    bus = Bus()
    c.bind_hooks(events=bus, tasks=Runner())
    c.register(Late)
    c.validate()
    c.bind_hooks(events=bus, tasks=Runner())
    names = [f.__name__ for _, f in bus.subscribed]
    assert names.count("on_order") == 2  # once for Placed, once for Shipped
    assert names.count("on_shipped") == 1


def test_skips_unbuilt_singletons() -> None:
    c = Container()
    c.register(Listener)
    assert bound(c).subscribed == []


def test_skips_register_instance_objects() -> None:
    c = Container()
    c.register_instance(Listener, Listener())
    c.validate()
    assert bound(c).subscribed == []


def test_duplicate_task_names_bind_nothing() -> None:
    class Other:
        @task("sweep", every=10)
        def again(self) -> None:
            pass

    c = container(Listener, Other)
    bus, runner = Bus(), Runner()
    with pytest.raises(RegistrationError, match="two tasks are named 'sweep'"):
        c.bind_hooks(events=bus, tasks=runner)
    assert bus.subscribed == [] and runner.added == []


def test_task_names_unique_across_calls() -> None:
    class Again:
        @task("sweep", every=10)
        def again(self) -> None:
            pass

    c = container(Listener)
    bound(c)
    c.register(Again)
    c.validate()
    with pytest.raises(RegistrationError):
        bound(c)


@pytest.mark.parametrize("shape", ["staticmethod", "callable object"])
def test_mark_on_non_function_refused(shape: str) -> None:
    if shape == "staticmethod":
        class Bad:
            @staticmethod
            @handles(Placed)
            def on_placed(event: Placed) -> None:
                pass
    else:
        class Handler:
            def __call__(self, event: Placed) -> None:
                pass

        class Bad:  # type: ignore[no-redef]
            on_placed = handles(Placed)(Handler())

    c = container(Bad)
    with pytest.raises(HookShapeError, match="plain or async function"):
        c.bind_hooks(events=Bus())


def test_missing_sink_refused() -> None:
    c = container(Listener)
    with pytest.raises(TypeError, match="pass bind_hooks"):
        c.bind_hooks(events=Bus())


def test_retry_after_failing_sink_binds_the_rest() -> None:
    class Flaky(Bus):
        def __init__(self) -> None:
            super().__init__()
            self.failed = False

        def subscribe(self, event_type: type, fn: Callable[..., object]) -> None:
            if event_type is Shipped and not self.failed:
                self.failed = True
                raise ConnectionError("bus down")
            super().subscribe(event_type, fn)

    class Two:
        @handles(Placed, Shipped)
        def on_order(self, event: object) -> None:
            pass

        @task("tick", every=5)
        def tick(self) -> None:
            pass

    c = container(Two)
    bus, runner = Flaky(), Runner()
    with pytest.raises(ConnectionError):
        c.bind_hooks(events=bus, tasks=runner)
    c.bind_hooks(events=bus, tasks=runner)
    assert [e.__name__ for e, _ in bus.subscribed] == ["Placed", "Shipped"]
    assert [n for n, _, _ in runner.added] == ["tick"]


# -- start and stop ------------------------------------------------------------

STARTED = ["start db", "start cache", "start web"]
STOPPED = ["stop web", "stop cache", "stop db"]


def make_lifecycle(log: list[str]) -> Container:
    class Db:
        def on_start(self) -> None:
            log.append("start db")

        def on_stop(self) -> None:
            log.append("stop db")

    class Cache:
        def __init__(self, db: Db) -> None:
            pass

        async def on_start(self) -> None:
            await asyncio.sleep(0)
            log.append("start cache")

        async def on_stop(self) -> None:
            log.append("stop cache")

    class Quiet:
        def __init__(self, cache: Cache) -> None:
            pass

    class Web:
        def __init__(self, quiet: Quiet) -> None:
            pass

        def on_start(self) -> None:
            log.append("start web")

        def on_stop(self) -> None:
            log.append("stop web")

    return container(Web, Quiet, Cache, Db)  # registration order is not start order


def make_failing_start(log: list[str], first_stop: Callable[[], None]) -> Container:
    """A then B, where B depends on A and B.on_start raises "start failed"."""
    class A:
        def on_start(self) -> None:
            log.append("start a")

        def on_stop(self) -> None:
            first_stop()

    class B:
        def __init__(self, a: A) -> None:
            pass

        def on_start(self) -> None:
            raise RuntimeError("start failed")

        def on_stop(self) -> None:
            log.append("stop b")

    return container(A, B)


def test_start_in_dependency_order_stop_in_reverse() -> None:
    log: list[str] = []
    c = make_lifecycle(log)
    asyncio.run(c.start())
    asyncio.run(c.stop())
    assert log == STARTED + STOPPED


def test_start_finds_on_start_on_factory_result() -> None:
    log: list[str] = []

    class Pool:
        def on_start(self) -> None:
            log.append("start pool")

    def make_pool() -> Pool:
        return Pool()

    class IPool(ABC):
        pass

    c = Container()
    c.register_factory(IPool, make_pool)
    c.validate()
    asyncio.run(c.start())
    assert log == ["start pool"]


def test_extension_point_providers_start_first() -> None:
    log: list[str] = []

    @extension_point
    class IPart(ABC):
        pass

    class Core:  # registered and built first, with a lazy view of its parts
        def __init__(self, parts: Sequence[IPart]) -> None:
            pass

        def on_start(self) -> None:
            log.append("start core")

        def on_stop(self) -> None:
            log.append("stop core")

    @provides(IPart)
    class Part(IPart):
        def on_start(self) -> None:
            log.append("start part")

        def on_stop(self) -> None:
            log.append("stop part")

    c = container(Core, Part)
    c.seal()
    asyncio.run(c.start())
    asyncio.run(c.stop())
    assert log == ["start part", "start core", "stop core", "stop part"]


def test_failed_start_stops_what_started() -> None:
    log: list[str] = []
    c = make_failing_start(log, lambda: log.append("stop a"))
    with pytest.raises(RuntimeError, match="start failed"):
        asyncio.run(c.start())
    assert log == ["start a", "stop a"]
    asyncio.run(c.stop())  # nothing is stopped twice
    assert log == ["start a", "stop a"]


def test_failed_start_keeps_its_error_when_rollback_fails() -> None:
    def fail() -> None:
        raise ValueError("stop failed")

    c = make_failing_start([], fail)
    with pytest.raises(RuntimeError, match="start failed") as caught:
        asyncio.run(c.start())
    assert any("stopping what had started also failed" in n
               for n in getattr(caught.value, "__notes__", []))


@pytest.mark.parametrize("fatal", [asyncio.CancelledError, KeyboardInterrupt])
def test_fatal_on_stop_during_rollback_propagates(fatal: type[BaseException]) -> None:
    def fail() -> None:
        raise fatal()

    c = make_failing_start([], fail)
    with pytest.raises(fatal) as caught:
        asyncio.run(c.start())
    assert isinstance(caught.value.__context__, RuntimeError)  # the start error


def test_stop_runs_every_on_stop_and_groups_failures() -> None:
    log: list[str] = []

    class A:
        def on_stop(self) -> None:
            raise RuntimeError("a failed")

    class B:
        def __init__(self, a: A) -> None:
            pass

        def on_stop(self) -> None:
            raise ValueError("b failed")

    class C:
        def __init__(self, b: B) -> None:
            pass

        def on_stop(self) -> None:
            log.append("stop c")

    c = container(A, B, C)
    asyncio.run(c.start())
    with pytest.raises(ExceptionGroup) as caught:
        asyncio.run(c.stop())
    assert log == ["stop c"]
    assert [type(e) for e in caught.value.exceptions] == [ValueError, RuntimeError]


def test_cancelled_on_stop_does_not_skip_the_rest() -> None:
    log: list[str] = []

    class A:
        def on_stop(self) -> None:
            log.append("stop a")

    class B:
        def __init__(self, a: A) -> None:
            pass

        async def on_stop(self) -> None:
            raise asyncio.CancelledError()

    c = container(A, B)
    asyncio.run(c.start())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(c.stop())
    assert log == ["stop a"]


def test_start_twice_refused_until_stopped() -> None:
    log: list[str] = []
    c = make_lifecycle(log)
    asyncio.run(c.start())
    with pytest.raises(RuntimeError, match="already started"):
        asyncio.run(c.start())
    assert log == STARTED
    asyncio.run(c.stop())
    asyncio.run(c.start())
    assert log.count("start db") == 2


def test_stop_without_start_does_nothing() -> None:
    log: list[str] = []
    asyncio.run(make_lifecycle(log).stop())
    assert log == []


def test_stop_skips_singletons_built_after_start() -> None:
    log: list[str] = []

    class Late:
        def on_stop(self) -> None:
            log.append("stop late")

    c = make_lifecycle(log)
    c.register(Late)
    asyncio.run(c.start())
    c.resolve(Late)
    asyncio.run(c.stop())
    asyncio.run(c.stop())  # nothing is left to stop
    assert log == STARTED + STOPPED


# -- stop() while start() runs ---------------------------------------------------

def make_suspending(log: list[str], entered: asyncio.Event, gate: asyncio.Event) -> Container:
    """Q1, Q2, Q3 in a chain. Q2.on_start sets ``entered`` and waits for ``gate``."""
    class Q1:
        def on_start(self) -> None:
            log.append("start1")

        def on_stop(self) -> None:
            log.append("stop1")

    class Q2:
        def __init__(self, q1: Q1) -> None:
            pass

        async def on_start(self) -> None:
            log.append("start2")
            entered.set()
            await gate.wait()

        def on_stop(self) -> None:
            log.append("stop2")

    class Q3:
        def __init__(self, q2: Q2) -> None:
            pass

        def on_start(self) -> None:
            log.append("start3")

        def on_stop(self) -> None:
            log.append("stop3")

    return container(Q1, Q2, Q3)


def test_stop_during_start_aborts_and_waits_for_rollback() -> None:
    log: list[str] = []

    async def scenario() -> None:
        entered, gate = asyncio.Event(), asyncio.Event()
        c = make_suspending(log, entered, gate)
        starting = asyncio.create_task(c.start())
        await entered.wait()
        stopping = asyncio.create_task(c.stop())
        await asyncio.sleep(0)
        assert not stopping.done()  # stop() waits for start() to settle
        gate.set()
        await stopping
        assert log == ["start1", "start2", "stop2", "stop1"]
        with pytest.raises(RuntimeError, match="was called while start"):
            await starting
        await c.stop()
        assert log == ["start1", "start2", "stop2", "stop1"]
        gate.clear()
        entered.clear()
        restart = asyncio.create_task(c.start())
        await entered.wait()
        gate.set()
        await restart
        await c.stop()

    asyncio.run(scenario())
    assert log[4:] == ["start1", "start2", "start3", "stop3", "stop2", "stop1"]


def test_start_during_start_refused() -> None:
    log: list[str] = []

    async def scenario() -> None:
        entered, gate = asyncio.Event(), asyncio.Event()
        c = make_suspending(log, entered, gate)
        starting = asyncio.create_task(c.start())
        await entered.wait()
        with pytest.raises(RuntimeError, match="already started"):
            await c.start()
        gate.set()
        await starting
        await c.stop()

    asyncio.run(scenario())
    assert log == ["start1", "start2", "start3", "stop3", "stop2", "stop1"]


@pytest.mark.parametrize("in_child_task", [False, True])
def test_stop_from_on_start_aborts_without_deadlock(in_child_task: bool) -> None:
    log: list[str] = []
    c = Container()

    class Quits:
        async def on_start(self) -> None:
            log.append("start quits")
            if in_child_task:  # the child task copies start()'s context
                await asyncio.gather(c.stop())
            else:
                await c.stop()

        def on_stop(self) -> None:
            log.append("stop quits")

    class After:
        def __init__(self, quits: Quits) -> None:
            pass

        def on_start(self) -> None:
            log.append("start after")

    c.register(Quits)
    c.register(After)
    c.validate()
    with pytest.raises(RuntimeError, match="was called while start"):
        asyncio.run(asyncio.wait_for(c.start(), timeout=5))
    assert log == ["start quits", "stop quits"]


def test_stop_on_another_loop_during_start_refused() -> None:
    entered, release = threading.Event(), threading.Event()
    outcome: list[str] = []

    class Slow:
        async def on_start(self) -> None:
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)

    c = container(Slow)

    def other_thread() -> None:
        entered.wait(5)
        try:
            asyncio.run(c.stop())
            outcome.append("stopped")
        except RuntimeError as exc:
            outcome.append(str(exc))
        finally:
            release.set()

    thread = threading.Thread(target=other_thread)
    thread.start()

    async def main() -> None:
        await c.start()
        await c.stop()  # on start()'s own loop this works

    asyncio.run(main())
    thread.join(5)
    assert len(outcome) == 1 and "must run on the event loop start() ran on" in outcome[0]
