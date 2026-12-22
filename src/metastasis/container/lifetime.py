"""``Lifetime``: how long a built instance lives."""

from __future__ import annotations

import enum


class Lifetime(enum.Enum):
    """How long a built instance lives.

    ``SINGLETON`` (the default) means one per container, ``TRANSIENT`` a new
    one on every resolve, and ``SCOPED`` one per ``Scope``, resolvable only
    from a scope.
    """

    SINGLETON = "singleton"
    TRANSIENT = "transient"
    SCOPED = "scoped"


def checked_lifetime(value: object) -> Lifetime:
    if not isinstance(value, Lifetime):
        raise TypeError(f"lifetime must be a Lifetime, not {value!r}")
    return value
