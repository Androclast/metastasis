"""Names and source locations of classes and functions, for messages."""

from __future__ import annotations

import functools
import inspect


def qualified_name(obj: object) -> str:
    """``module.Qualname`` of a class or function. A partial gives its wrapped
    function's name, and any other object its type's."""
    while isinstance(obj, functools.partial):
        obj = obj.func
    if not (inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismethod(obj)):
        obj = type(obj)
    module = getattr(obj, "__module__", None) or "?"
    name = getattr(obj, "__qualname__", None) or repr(obj)
    return f"{module}.{name}"


def source_location(obj: object) -> str | None:
    """``file:line`` where a class or function is defined, or None if unknown."""
    try:
        target = inspect.unwrap(obj) if inspect.isfunction(obj) else obj
        file = inspect.getsourcefile(target)  # type: ignore[arg-type]
        _, line = inspect.getsourcelines(target)  # type: ignore[arg-type]
    except (TypeError, OSError):
        return None
    return f"{file}:{line}" if file else None


def package_of(module: str) -> str:
    """The ``<pkg>.<name>`` prefix that owns ``module``, or all of it if shorter."""
    return ".".join(module.split(".")[:2])


def unwrap_partial(fn: object) -> object:
    while isinstance(fn, functools.partial):
        fn = fn.func
    return fn


def caller_location(depth: int = 2) -> str | None:
    """``file:line`` of the code that called the method calling this."""
    frame = inspect.currentframe()
    for _ in range(depth):
        frame = frame.f_back if frame is not None else None
    return f"{frame.f_code.co_filename}:{frame.f_lineno}" if frame is not None else None
