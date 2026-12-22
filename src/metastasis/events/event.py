"""The ``Event`` and ``CancellableEvent`` base classes, and ``check_event_names``."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import ClassVar


@dataclass(frozen=True, kw_only=True)
class Event:
    """Base class of every typed event.

    Subclass it with ``@dataclass(frozen=True, kw_only=True)`` and give each
    concrete event its own ``name``. A subclass that keeps the empty ``name``
    and has subclasses of its own is treated as a shared base for their
    fields.
    """

    name: ClassVar[str] = ""


@dataclass(frozen=True, kw_only=True)
class CancellableEvent(Event):
    """An event that its handlers may cancel. Subclass it instead of ``Event``.

    Each handler checks the event and calls ``cancel(reason)`` if the action
    should not go ahead. After ``emit`` returns, every handler has run and
    the emitter reads ``cancelled``. A cancellation cannot be undone, so
    handler order does not affect the outcome. ``reasons`` keeps every reason
    in the order given.

    ``EventBus`` always dispatches such an event immediately, whatever the
    ``in_transaction_policy``, and ``defer_until_commit`` refuses it. A
    handler that raises, or returns an awaitable, cancels the event.

    The cancellation state is not a dataclass field. It is not a constructor
    argument, and it does not affect equality, hashing or ``repr``. The
    event's fields stay frozen.
    """

    _reasons: list[str] = field(default_factory=list, init=False, repr=False, compare=False)

    @property
    def cancelled(self) -> bool:
        """Whether any handler has cancelled the event."""
        return bool(self._reasons)

    @property
    def reasons(self) -> tuple[str, ...]:
        """Every reason given to ``cancel``, in order; empty when not cancelled."""
        return tuple(self._reasons)

    def cancel(self, reason: str) -> None:
        """Cancel the event with a reason.

        Raises ``ValueError`` if ``reason`` is not a string or is blank.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"cancel() needs a reason, not {reason!r}")
        self._reasons.append(reason)



def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def check_event_names(classes: Iterable[type[Event]]) -> list[str]:
    """Report duplicate or empty ``name`` values among concrete events.

    ``Event``, ``CancellableEvent`` and any nameless class with subclasses
    are skipped as bases. Every other class needs a non-empty name that no
    other class in ``classes`` uses. A subclass that inherits its parent's
    name counts as a duplicate.

    Returns one message per problem, sorted. An empty list means the names
    are fine. Nothing runs this at import time, so call it from your tests.

    If you collect classes by walking ``Event.__subclasses__()``, you also
    collect events defined in your tests. Give those a name as well, or
    filter them out.

    Raises ``TypeError`` for an item that is not an ``Event`` subclass.
    """
    by_name: dict[str, list[type[Event]]] = {}
    problems: list[str] = []
    for cls in dict.fromkeys(classes):
        if not (isinstance(cls, type) and issubclass(cls, Event)):
            raise TypeError(f"check_event_names takes Event classes, not {cls!r}")
        if cls is Event or cls is CancellableEvent:
            continue
        if not cls.name:
            if not cls.__subclasses__():
                problems.append(f"empty event name: {_qualified(cls)}")
            continue
        by_name.setdefault(cls.name, []).append(cls)
    for name in sorted(by_name):
        owners = by_name[name]
        if len(owners) > 1:
            listed = ", ".join(sorted(_qualified(cls) for cls in owners))
            problems.append(f"duplicate event name {name!r}: {listed}")
    return sorted(problems)
