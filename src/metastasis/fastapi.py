"""FastAPI support (the ``fastapi`` extra): ``Inject`` and ``WebModule``.

``Inject(IFoo)`` resolves ``IFoo`` from the container. Each request gets its
own scope, opened and closed by a yield dependency::

    @router.get("/orders")
    def orders(repo: IOrders = Inject(IOrders)) -> list[dict]:
        ...

FastAPI 0.106-0.117 closes the scope before a streamed body or a background
task runs. Other versions close it after the response is sent. Resolve what a
``StreamingResponse`` body or ``BackgroundTask`` needs in the endpoint and
pass them the objects, which keep working after the scope closes.
"""

from __future__ import annotations

import inspect
import threading
import weakref
from collections.abc import AsyncIterator, Callable
from typing import Any, ClassVar, Generic, TypeVar

try:
    from fastapi import Depends
    from fastapi.routing import APIRouter
    from starlette.requests import HTTPConnection
except ModuleNotFoundError as error:
    if error.name is None or error.name.partition(".")[0] not in ("fastapi", "starlette"):
        raise
    raise ModuleNotFoundError(
        'metastasis.fastapi needs FastAPI: pip install "metastasis[fastapi]"',
        name=error.name) from error

from .container import Container, Scope
from .container.names import qualified_name
from .markers import marks_of
from .modules import Module

__all__ = ["Inject", "WebModule", "request_scope", "default_locator", "Locator",
           "SCOPE_ATTRIBUTE"]

SCOPE_ATTRIBUTE = "metastasis_scope"
"""The ``request.state`` attribute holding the request's ``Scope``."""

_OPENED_ATTRIBUTE = "_metastasis_scope_opened"
"""The ``request.state`` attribute mapping ``id(container)`` to ``(container, scope)``."""

_DEPENDS_ATTRIBUTE = "__metastasis_depends__"
"""The attribute of an ``Inject`` resolver holding its ``Depends``."""

Locator = Callable[[HTTPConnection], Container]
"""Finds the container for a request or a WebSocket connection."""


def default_locator(connection: HTTPConnection) -> Container:
    """The container at ``app.state.metastasis``, for a request or a WebSocket."""
    container = getattr(connection.app.state, "metastasis", None)
    if not isinstance(container, Container):
        raise RuntimeError(
            "no container at app.state.metastasis; set it, or pass Inject(..., locator=)")
    return container


_F = TypeVar("_F", bound=Callable[..., Any])


class _Cache(Generic[_F]):
    """Dependency functions by ``(key, locator)``, held weakly so unused ones are freed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._weak: weakref.WeakValueDictionary[tuple[object, Locator], _F] = (
            weakref.WeakValueDictionary())
        self._strong: dict[tuple[object, int], _F] = {}

    def get(self, key: object, locator: Locator) -> _F | None:
        with self._lock:
            try:
                return self._weak.get((key, locator))
            except TypeError:  # unhashable locator
                return self._strong.get((key, id(locator)))

    def setdefault(self, key: object, locator: Locator, fn: _F) -> _F:
        with self._lock:
            try:
                return self._weak.setdefault((key, locator), fn)
            except TypeError:
                return self._strong.setdefault((key, id(locator)), fn)


_scope_dependencies: _Cache[Callable[..., AsyncIterator[Scope]]] = _Cache()
_injections: _Cache[Callable[..., Any]] = _Cache()


def request_scope(locator: Locator = default_locator) -> Callable[..., AsyncIterator[Scope]]:
    """Return the yield dependency that opens the request's scope.

    Every ``Inject`` with the same locator shares it. The first scope opened
    is also stored on ``request.state.metastasis_scope``. If the dependency
    runs twice in a request (``Security(..., scopes=)`` or ``use_cache=False``),
    the second run reuses the open scope of the same container, so each
    container gets one scope per request. It works for WebSocket routes too.
    """
    cached = _scope_dependencies.get(None, locator)
    if cached is not None:
        return cached

    async def open_scope(connection: HTTPConnection) -> AsyncIterator[Scope]:
        container = locator(connection)
        opened: dict[int, tuple[Container, Scope]] | None = getattr(
            connection.state, _OPENED_ATTRIBUTE, None)
        if opened is None:
            opened = {}
            setattr(connection.state, _OPENED_ATTRIBUTE, opened)
        found = opened.get(id(container))
        if found is not None and found[0] is container and not found[1].closed:
            yield found[1]
            return
        scope = container.scope()
        opened[id(container)] = (container, scope)
        if getattr(connection.state, SCOPE_ATTRIBUTE, None) is None:
            setattr(connection.state, SCOPE_ATTRIBUTE, scope)
        try:
            yield scope
        finally:
            scope.close()
            if opened.get(id(container), (None, None))[1] is scope:
                del opened[id(container)]

    return _scope_dependencies.setdefault(None, locator, open_scope)


def Inject(iface: Callable[..., object], locator: Locator = default_locator) -> Any:  # noqa: N802
    """Return a FastAPI dependency that resolves ``iface`` from the request's scope.

    ``iface`` must be a class and not an ``@extension_point``, and is checked
    immediately. The same ``(iface, locator)`` returns the same ``Depends``, so
    ``app.dependency_overrides[Inject(IFoo).dependency]`` works. Pass a
    module-level ``locator``, since a new lambda makes a new dependency.

    Resolving runs on the event loop under the container's lock, so
    constructors must do no blocking IO. See the module docstring for when
    the scope closes.
    """
    if not inspect.isclass(iface):
        raise TypeError(f"Inject() takes an interface class, not {iface!r}")
    marks = marks_of(iface)
    if marks is not None and marks.extension_point:
        raise TypeError(
            f"{qualified_name(iface)} is an extension point, and Inject() takes "
            f"one interface: inject extension points through a constructor's "
            f"Sequence[{iface.__qualname__}], or call "
            f"container.extensions({iface.__qualname__})")
    # Cache the resolver, which FastAPI's dependants keep, and hang its Depends on it.
    cached = _injections.get(iface, locator)
    if cached is not None:
        return getattr(cached, _DEPENDS_ATTRIBUTE)
    scope_dependency = request_scope(locator)

    async def resolve(scope: Scope = Depends(scope_dependency)) -> object:
        return scope.resolve(iface)

    resolve.__name__ = f"inject_{iface.__name__}"
    setattr(resolve, _DEPENDS_ATTRIBUTE, Depends(resolve))
    return getattr(_injections.setdefault(iface, locator, resolve), _DEPENDS_ATTRIBUTE)


class WebModule(Module):
    """A ``Module`` with ``routers`` for the app to mount."""

    routers: ClassVar[tuple[APIRouter, ...]] = ()
