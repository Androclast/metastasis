"""Event, CancellableEvent and check_event_names."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import ClassVar

import pytest

from metastasis import events
from metastasis.events import CancellableEvent, Event, check_event_names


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
    text: str = ""


def test_event_dataclass_shape() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        Ping(n=1).n = 2  # type: ignore[misc]
    with pytest.raises(TypeError):
        Ping(1)  # type: ignore[call-arg]
    assert [f.name for f in dataclasses.fields(Ping)] == ["n"]
    assert (Ping.name, Event.name) == ("test.ping", "")
    assert Ping(n=1) == Ping(n=1) != Ping(n=2)


def test_public_names_have_docstrings() -> None:
    for public in events.__all__:
        assert getattr(events, public).__doc__, public


def test_check_names_ok() -> None:
    assert check_event_names([Event, Ping, Pong, Ping]) == []


def test_check_names_duplicate() -> None:
    @dataclass(frozen=True, kw_only=True)
    class Other(Event):
        name: ClassVar[str] = "test.ping"

    [problem] = check_event_names([Ping, Other, Pong])
    assert "'test.ping'" in problem
    assert "Ping" in problem and "Other" in problem


def test_check_names_inherited_name_is_duplicate() -> None:
    @dataclass(frozen=True, kw_only=True)
    class Echo(Ping):
        pass

    assert len(check_event_names([Ping, Echo])) == 1


def test_check_names_empty() -> None:
    @dataclass(frozen=True, kw_only=True)
    class Nameless(Event):
        pass

    [problem] = check_event_names([Nameless])
    assert "empty event name" in problem and "Nameless" in problem


def test_check_names_nameless_base_is_skipped() -> None:
    @dataclass(frozen=True, kw_only=True)
    class JobEvent(Event):
        job_id: int = 0

    @dataclass(frozen=True, kw_only=True)
    class JobFailed(JobEvent):
        name: ClassVar[str] = "test.job_failed"

    assert check_event_names([JobEvent, JobFailed]) == []


def test_check_names_skips_cancellable_base(monkeypatch: pytest.MonkeyPatch) -> None:
    # Skipped even when no cancellable event has been defined.
    monkeypatch.setattr(CancellableEvent, "__subclasses__", lambda: [])
    assert check_event_names([Event, CancellableEvent, Ping]) == []


def test_check_names_refuses_non_event() -> None:
    with pytest.raises(TypeError):
        check_event_names([int])  # type: ignore[list-item]


def test_cancel_keeps_reasons_in_order() -> None:
    event = Ask(text="hi")
    assert not event.cancelled and event.reasons == ()
    event.cancel("wrong author")
    event.cancel("mass mention")
    assert event.cancelled
    assert event.reasons == ("wrong author", "mass mention")


@pytest.mark.parametrize("reason", ["", "   ", None, 3])
def test_cancel_needs_a_reason(reason: object) -> None:
    event = Ask()
    with pytest.raises(ValueError, match=r"^cancel\(\) needs a reason"):
        event.cancel(reason)  # type: ignore[arg-type]
    assert not event.cancelled


def test_cancel_state_is_not_a_field() -> None:
    assert [f.name for f in dataclasses.fields(Ask) if f.init] == ["text"]
    cancelled, fresh = Ask(text="hi"), Ask(text="hi")
    cancelled.cancel("refused")
    assert cancelled == fresh and hash(cancelled) == hash(fresh)
    assert "refused" not in repr(cancelled)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cancelled.text = "other"  # type: ignore[misc]
