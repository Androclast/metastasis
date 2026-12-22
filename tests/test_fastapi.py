"""Tests for metastasis.fastapi."""

import gc
import importlib
import sys
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import Annotated

import pytest
from fastapi import BackgroundTasks, Depends, FastAPI, Request, Security, WebSocket
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRouter
from fastapi.testclient import TestClient
from starlette.requests import HTTPConnection

from metastasis import Container, Lifetime, Module, Scope, extension_point, provides
from metastasis.errors import ResolutionError
from metastasis.fastapi import SCOPE_ATTRIBUTE, Inject, WebModule, request_scope


class IGreeter(ABC):
    @abstractmethod
    def greet(self) -> str: ...


@provides(IGreeter)
class Greeter(IGreeter):
    def greet(self) -> str:
        return "hello"


class FakeGreeter(IGreeter):
    def greet(self) -> str:
        return "fake"


class RequestState:
    """Scoped: one per request."""

    def __init__(self) -> None:
        self.ids: list[int] = []


class UsesState:
    """Transient, depending on the scoped state."""

    def __init__(self, state: RequestState) -> None:
        self.state = state


@extension_point
class ISection(ABC):
    pass


def make_greeter() -> IGreeter:
    return Greeter()


def make_app() -> tuple[FastAPI, Container]:
    c = Container()
    c.register(Greeter)
    c.register(RequestState, lifetime=Lifetime.SCOPED)
    c.register(UsesState, lifetime=Lifetime.TRANSIENT)
    c.validate()
    c.seal()
    app = FastAPI()
    app.state.metastasis = c
    return app, c


def assert_closed(scope: Scope) -> None:
    with pytest.raises(ResolutionError, match="closed"):
        scope.resolve(RequestState)


def test_sync_and_async_endpoints() -> None:
    app, _ = make_app()

    @app.get("/sync")
    def sync(greeter: IGreeter = Inject(IGreeter)) -> str:
        return greeter.greet()

    @app.get("/async")
    async def async_(greeter: Annotated[IGreeter, Inject(IGreeter)]) -> str:
        return greeter.greet()

    client = TestClient(app)
    assert client.get("/sync").json() == client.get("/async").json() == "hello"


def test_websocket_route() -> None:
    app, _ = make_app()

    @app.websocket("/ws")
    async def ws(websocket: WebSocket, greeter: IGreeter = Inject(IGreeter),
                 state: RequestState = Inject(RequestState)) -> None:
        await websocket.accept()
        await websocket.send_text(f"{greeter.greet()} {type(state).__name__}")
        await websocket.close()

    with TestClient(app).websocket_connect("/ws") as connection:
        assert connection.receive_text() == "hello RequestState"


def test_missing_container() -> None:
    app = FastAPI()

    @app.get("/hi")
    def hi(greeter: IGreeter = Inject(IGreeter)) -> str:
        return greeter.greet()

    with pytest.raises(RuntimeError, match="app.state.metastasis"):
        TestClient(app).get("/hi")


@pytest.mark.parametrize("iface, match", [
    (make_greeter, "interface class, not <function"),
    (ISection, r"extension point.*Sequence\[.*ISection\].*container\.extensions\(.*ISection\)"),
])
def test_inject_checks_iface_at_once(iface: Callable[..., object], match: str) -> None:
    with pytest.raises(TypeError, match=match):
        Inject(iface)


def test_import_without_fastapi_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastapi", None)  # as if not installed
    monkeypatch.delitem(sys.modules, "metastasis.fastapi")
    with pytest.raises(ModuleNotFoundError, match=r'pip install "metastasis\[fastapi\]"') as raised:
        importlib.import_module("metastasis.fastapi")
    assert raised.value.name == "fastapi"
    assert isinstance(raised.value.__cause__, ModuleNotFoundError)


def test_web_module() -> None:
    router = APIRouter()

    class Orders(WebModule):
        name = "orders"
        routers = (router,)

        def install(self, container: Container) -> None:
            container.register(Greeter)

    assert issubclass(WebModule, Module)
    assert WebModule.routers == ()
    c = Container()
    module = Orders()
    c.install(module)
    assert module.routers == (router,) and c.modules == ("orders",)


# -- the request scope -------------------------------------------------------------

def test_scoped_service_is_one_per_request() -> None:
    app, _ = make_app()
    seen: list[tuple[int, int, int]] = []

    def helper(state: RequestState = Inject(RequestState)) -> RequestState:
        return state

    @app.get("/state")
    def endpoint(a: RequestState = Inject(RequestState),
                 b: RequestState = Depends(helper),
                 user: UsesState = Inject(UsesState)) -> None:
        seen.append((id(a), id(b), id(user.state)))

    client = TestClient(app)
    client.get("/state")
    client.get("/state")
    (a1, b1, u1), (a2, _, _) = seen
    assert a1 == b1 == u1
    assert a1 != a2


def test_scope_is_on_request_state_and_closed_after() -> None:
    app, _ = make_app()
    scopes: list[Scope] = []

    @app.get("/scope")
    def endpoint(request: Request, state: RequestState = Inject(RequestState)) -> None:
        scopes.append(getattr(request.state, SCOPE_ATTRIBUTE))
        assert scopes[0].resolve(RequestState) is state

    TestClient(app).get("/scope")
    assert_closed(scopes[0])


def test_security_dependency_shares_the_scope() -> None:
    # FastAPI caches a dependency per (call, security scopes), so under
    # Security the scope dependency runs a second time and must reuse the scope.
    app, _ = make_app()
    seen: list[tuple[RequestState, RequestState, Scope]] = []

    def user(state: RequestState = Inject(RequestState)) -> RequestState:
        return state

    @app.get("/secure")
    def endpoint(request: Request,
                 secured: RequestState = Security(user, scopes=["orders"]),
                 state: RequestState = Inject(RequestState)) -> None:
        seen.append((secured, state, getattr(request.state, SCOPE_ATTRIBUTE)))

    TestClient(app).get("/secure")
    (secured, state, scope), = seen
    assert secured is state
    assert_closed(scope)


def test_uncached_scope_dependency_shares_the_scope() -> None:
    app, _ = make_app()
    seen: list[tuple[Scope, Scope]] = []

    @app.get("/uncached")
    def endpoint(state: RequestState = Inject(RequestState),
                 again: Scope = Depends(request_scope(), use_cache=False),
                 cached: Scope = Depends(request_scope())) -> None:
        assert again.resolve(RequestState) is state
        seen.append((again, cached))

    TestClient(app).get("/uncached")
    (again, cached), = seen
    assert again is cached
    assert_closed(again)


def _second_container(connection: HTTPConnection) -> Container:
    second: Container = connection.app.state.second
    return second


def test_two_containers_each_keep_one_scope() -> None:
    # Each container's scope is remembered, so a Security chain that runs
    # after another container's Inject still finds the first container's scope.
    app, _ = make_app()
    second = Container()
    second.register(RequestState, lifetime=Lifetime.SCOPED)
    second.validate()
    second.seal()
    app.state.second = second
    seen: list[tuple[RequestState, RequestState, RequestState, Scope]] = []

    def user(state: RequestState = Inject(RequestState)) -> RequestState:
        return state

    @app.get("/two")
    def endpoint(request: Request,
                 state: RequestState = Inject(RequestState),
                 other: RequestState = Inject(RequestState, locator=_second_container),
                 secured: RequestState = Security(user, scopes=["orders"])) -> None:
        seen.append((state, other, secured, getattr(request.state, SCOPE_ATTRIBUTE)))

    TestClient(app).get("/two")
    (state, other, secured, first_scope), = seen
    assert secured is state and other is not state
    assert_closed(first_scope)


def test_closed_scope_on_the_state_is_not_reused() -> None:
    app, _ = make_app()
    stale_scope = app.state.metastasis.scope()
    stale_scope.close()
    seen: list[Scope] = []

    @app.middleware("http")
    async def leave_stale(request: Request, call_next):  # type: ignore[no-untyped-def]
        setattr(request.state, "_metastasis_scope_opened",
                {id(app.state.metastasis): (app.state.metastasis, stale_scope)})
        return await call_next(request)

    @app.get("/fresh")
    def endpoint(scope: Scope = Depends(request_scope())) -> None:
        seen.append(scope)

    TestClient(app).get("/fresh")
    assert seen and seen[0] is not stale_scope


def test_resolved_objects_work_in_streamed_body_and_background_task() -> None:
    # On FastAPI 0.106-0.117 the scope is closed before these run, but the
    # objects the endpoint resolved keep working.
    app, _ = make_app()
    seen: list[tuple[bool, str]] = []

    @app.get("/later")
    def endpoint(tasks: BackgroundTasks,
                 state: RequestState = Inject(RequestState),
                 user: UsesState = Inject(UsesState),
                 greeter: IGreeter = Inject(IGreeter)) -> StreamingResponse:
        def use() -> str:
            state.ids.append(1)
            seen.append((user.state is state, greeter.greet()))
            return greeter.greet()

        def body() -> Iterator[bytes]:
            yield use().encode()

        tasks.add_task(use)
        return StreamingResponse(body())

    assert TestClient(app).get("/later").text == "hello"
    assert seen == [(True, "hello"), (True, "hello")]


# -- the Inject cache --------------------------------------------------------------

def test_inject_is_cached_per_iface_and_locator() -> None:
    def other_locator(request: HTTPConnection) -> Container:
        return request.app.state.metastasis  # type: ignore[no-any-return]

    assert Inject(IGreeter) is Inject(IGreeter)
    assert Inject(IGreeter) is not Inject(RequestState)
    assert Inject(IGreeter) is not Inject(IGreeter, locator=other_locator)
    assert request_scope() is request_scope()


def test_dropped_locator_is_released() -> None:
    def locate(connection: HTTPConnection) -> Container:
        return connection.app.state.metastasis  # type: ignore[no-any-return]

    dropped = weakref.ref(locate)
    depends = Inject(IGreeter, locator=locate)
    assert Inject(IGreeter, locator=locate) is depends
    assert request_scope(locate) is request_scope(locate)
    del locate, depends
    gc.collect()
    assert dropped() is None


def test_custom_locator_in_use_keeps_its_dependency() -> None:
    _, c = make_app()
    app = FastAPI()  # no app.state.metastasis: only the locator finds the container

    def locate(connection: HTTPConnection) -> Container:
        return c

    @app.get("/hi")
    def hi(greeter: IGreeter = Inject(IGreeter, locator=locate)) -> str:
        return greeter.greet()

    client = TestClient(app)
    assert client.get("/hi").json() == "hello"
    gc.collect()
    app.dependency_overrides[Inject(IGreeter, locator=locate).dependency] = FakeGreeter
    assert client.get("/hi").json() == "fake"


def test_unhashable_locator_is_cached_by_identity() -> None:
    app, c = make_app()

    class Locate:
        __hash__ = None  # type: ignore[assignment]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Locate)

        def __call__(self, connection: HTTPConnection) -> Container:
            return c

    locate = Locate()
    assert Inject(IGreeter, locator=locate) is Inject(IGreeter, locator=locate)
    assert Inject(IGreeter, locator=locate) is not Inject(IGreeter, locator=Locate())

    @app.get("/hi")
    def hi(greeter: IGreeter = Inject(IGreeter, locator=locate)) -> str:
        return greeter.greet()

    assert TestClient(app).get("/hi").json() == "hello"


def test_inject_with_other_depends_and_overrides() -> None:
    app, _ = make_app()

    def user_agent(request: Request) -> str:
        return request.headers.get("user-agent", "")

    @app.get("/both")
    def both(greeter: IGreeter = Inject(IGreeter), agent: str = Depends(user_agent)) -> str:
        return f"{greeter.greet()} {agent}"

    client = TestClient(app)
    assert client.get("/both", headers={"user-agent": "ua"}).json() == "hello ua"
    app.dependency_overrides[user_agent] = lambda: "overridden"
    assert client.get("/both").json() == "hello overridden"
    app.dependency_overrides[Inject(IGreeter).dependency] = FakeGreeter
    assert client.get("/both").json() == "fake overridden"
