"""The errors metastasis raises, and ``Problem``, one issue found by ``validate()``."""

from __future__ import annotations

import dataclasses

__all__ = [
    "MetastasisError",
    "RegistrationError",
    "ResolutionError",
    "InternalAccessError",
    "ExtensionPointNotSealed",
    "HookShapeError",
    "ValidationError",
    "Problem",
]


class MetastasisError(Exception):
    """The base of every error metastasis raises."""


class RegistrationError(MetastasisError):
    """The container refused a registration, for example a duplicate or one
    made after ``seal()``."""


class ResolutionError(MetastasisError):
    """Nothing, or more than one thing, can be built for what was asked."""


class InternalAccessError(ResolutionError):
    """An ``@internal`` binding was requested from outside its package.

    ``resolve()`` never returns an internal binding, even inside its package,
    where it must be received by constructor injection instead. An autowired
    class or factory may depend on it only if its ``__module__`` shares the
    binding's ``<pkg>.<name>`` prefix.
    """


class ExtensionPointNotSealed(MetastasisError):
    """An extension point's providers were read before ``Container.seal()``.

    This usually means a constructor read an injected ``Sequence[I]`` while
    the container was still being built. Read it later, or call
    ``Container.extensions(I)`` at call time.
    """


class HookShapeError(MetastasisError):
    """A ``@handles`` or ``@task`` mark is on something other than a plain or
    async function, such as a staticmethod."""


@dataclasses.dataclass(frozen=True)
class Problem:
    """One problem in the container's graph, with where it was declared."""

    message: str
    location: str | None = None

    def __str__(self) -> str:
        return f"{self.location}: {self.message}" if self.location else self.message


class ValidationError(MetastasisError):
    """``validate()`` found problems, all of which are listed in ``problems``."""

    def __init__(self, problems: list[Problem]) -> None:
        self.problems = list(problems)
        count = len(self.problems)
        super().__init__(
            f"{count} problem{'s' if count != 1 else ''} in the container:\n"
            + "\n".join(f"  - {p}" for p in self.problems))
