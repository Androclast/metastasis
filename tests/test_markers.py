"""Markers set ``__metastasis__`` on what they decorate and register nothing."""

from abc import ABC
from typing import Optional

import pytest

from metastasis.markers import (
    extension_point, handles, internal, marks_of, provides, task)


class IThing(ABC):
    pass


class IOther(ABC):
    pass


class Event:
    pass


class OtherEvent:
    pass


def test_provides() -> None:
    @provides(IThing, IOther, priority=3)
    class Thing(IThing, IOther):
        pass

    marks = marks_of(Thing)
    assert marks is not None
    assert marks.provides == (IThing, IOther)
    assert marks.priority == 3


@pytest.mark.parametrize("inner, outer, priority, rank", [
    (5, None, 5, 5),
    (None, 5, 5, 5),
    (5, 5, 5, 5),
    (None, None, None, 0),
])
def test_stacked_provides(inner: Optional[int], outer: Optional[int],
                          priority: Optional[int], rank: int) -> None:
    @provides(IOther, priority=outer)
    @provides(IThing, priority=inner)
    class Thing(IThing, IOther):
        pass

    marks = marks_of(Thing)
    assert marks is not None and marks.provides == (IThing, IOther)
    assert marks.priority == priority and marks.rank == rank


def test_stacked_provides_with_two_priorities_refused() -> None:
    with pytest.raises(TypeError, match="priorities 5 and 1"):
        @provides(IOther, priority=1)
        @provides(IThing, priority=5)
        class Thing(IThing, IOther):
            pass


def test_marks_not_inherited() -> None:
    @provides(IThing)
    class Base(IThing):
        pass

    class Child(Base):
        pass

    assert marks_of(Child) is None


def test_unmarked_has_no_marks() -> None:
    class Plain:
        pass

    assert marks_of(Plain) is None
    assert marks_of(42) is None


def test_internal_on_class_and_function() -> None:
    @internal
    class Hidden:
        pass

    @internal
    def make() -> Hidden:
        return Hidden()

    assert marks_of(Hidden) is not None and marks_of(Hidden).internal  # type: ignore[union-attr]
    assert marks_of(make) is not None and marks_of(make).internal  # type: ignore[union-attr]


def test_internal_and_provides_combine() -> None:
    @internal
    @provides(IThing)
    class Thing(IThing):
        pass

    marks = marks_of(Thing)
    assert marks is not None and marks.internal and marks.provides == (IThing,)


def test_extension_point() -> None:
    @extension_point
    class IPlugin(ABC):
        pass

    marks = marks_of(IPlugin)
    assert marks is not None and marks.extension_point


def test_handles_sync_and_async() -> None:
    class Listener:
        @handles(Event, OtherEvent)
        def on_event(self, event: object) -> None:
            pass

        @handles(Event)
        async def on_async(self, event: object) -> None:
            pass

    sync_marks = marks_of(Listener.on_event)
    async_marks = marks_of(Listener.on_async)
    assert sync_marks is not None and sync_marks.handles == (Event, OtherEvent)
    assert async_marks is not None and async_marks.handles == (Event,)


def test_task() -> None:
    class Worker:
        @task("sweep", every=30)
        def sweep(self) -> None:
            pass

    marks = marks_of(Worker.sweep)
    assert marks is not None and marks.task == ("sweep", 30)


@pytest.mark.parametrize("every", [0, -1, 1.5, True, "30"])
def test_task_every_must_be_positive_int(every: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        task("x", every=every)  # type: ignore[arg-type]


def test_bad_arguments_refused() -> None:
    with pytest.raises(TypeError):
        task("", every=1)
    with pytest.raises(TypeError):
        provides("IThing")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        provides()
    with pytest.raises(TypeError):
        handles()
    with pytest.raises(TypeError):
        internal(42)


def test_decorators_return_the_same_object() -> None:
    class Thing(IThing):
        pass

    assert provides(IThing)(Thing) is Thing
    assert internal(Thing) is Thing
