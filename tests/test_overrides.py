"""Testing aids: override(), graph() and dump_graph()."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import pytest

from metastasis.container import Container
from metastasis.errors import ValidationError
from metastasis.markers import extension_point, internal, provides


class IClock(ABC):
    @abstractmethod
    def now(self) -> int: ...


@extension_point
class IPlugin(ABC):
    pass


class RealClock(IClock):
    def now(self) -> int:
        return 1


class FakeClock(IClock):
    def now(self) -> int:
        return 99


class UsesClock:
    def __init__(self, clock: IClock) -> None:
        self.clock = clock


def real_clock() -> Container:
    c = Container()
    c.register_factory(IClock, RealClock)
    return c


# -- override -------------------------------------------------------------------

def test_override_replaces_registration() -> None:
    c = real_clock()
    c.register(UsesClock)
    fake = FakeClock()
    c.override(IClock, fake)
    assert c.resolve(IClock) is fake
    assert c.resolve(UsesClock).clock is fake


def test_override_as_context_manager_nests() -> None:
    c = real_clock()
    outer, inner = FakeClock(), FakeClock()
    with c.override(IClock, outer) as entered:
        assert entered is outer
        with c.override(IClock, inner):
            assert c.resolve(IClock) is inner
        assert c.resolve(IClock) is outer
    assert isinstance(c.resolve(IClock), RealClock)


@pytest.mark.parametrize("first_undone_first", [True, False])
def test_undo_in_any_order(first_undone_first: bool) -> None:
    c = real_clock()
    first, second = FakeClock(), FakeClock()
    o1 = c.override(IClock, first)
    o2 = c.override(IClock, second)
    if first_undone_first:
        o1.undo()
        assert c.resolve(IClock) is second  # the latest one still in place wins
        o2.undo()
    else:
        o2.undo()
        assert c.resolve(IClock) is first
        o1.undo()
    assert isinstance(c.resolve(IClock), RealClock)


def test_undo_twice_removes_only_that_override() -> None:
    c = real_clock()
    first, second = FakeClock(), FakeClock()
    o1 = c.override(IClock, first)
    c.override(IClock, second)
    o1.undo()
    o1.undo()
    assert c.resolve(IClock) is second


def test_override_fills_a_gap_for_validate() -> None:
    c = Container()
    c.register(UsesClock)
    with pytest.raises(ValidationError):
        c.validate()
    c.override(IClock, FakeClock())
    c.validate()


def test_override_settles_ambiguity() -> None:
    @provides(IClock)
    class A(IClock):
        def now(self) -> int:
            return 1

    @provides(IClock)
    class B(IClock):
        def now(self) -> int:
            return 2

    c = Container()
    c.register(A)
    c.register(B)
    fake = FakeClock()
    c.override(IClock, fake)
    c.validate()
    assert c.resolve(IClock) is fake


def test_override_is_sole_extension_point_provider() -> None:
    @provides(IPlugin)
    class Real(IPlugin):
        pass

    class Host:
        def __init__(self, plugins: Sequence[IPlugin]) -> None:
            self.plugins = plugins

    c = Container()
    c.register(Real)
    c.register(Host)
    fake = IPlugin()
    c.override(IPlugin, fake)
    c.seal()
    assert list(c.resolve(Host).plugins) == [fake]
    assert c.extensions(IPlugin) == (fake,)


def test_override_of_internal_is_resolvable() -> None:
    @internal
    class Adapter:
        pass

    c = Container()
    c.register(Adapter)
    fake = Adapter()
    c.override(Adapter, fake)
    assert c.resolve(Adapter) is fake


def test_override_after_seal() -> None:
    c = real_clock()
    c.seal()
    with c.override(IClock, FakeClock()) as fake:
        assert c.resolve(IClock) is fake


# -- graph and dump_graph ------------------------------------------------------

def test_graph_lists_providers_and_their_needs() -> None:
    assert Container().graph() == {}

    class Host:
        def __init__(self, clock: IClock, plugins: Sequence[IPlugin]) -> None:
            pass

    c = real_clock()
    c.register(Host)
    graph = c.graph()
    assert graph[f"{__name__}.RealClock"] == ()
    host = next(k for k in graph if k.endswith(".Host"))
    assert graph[host] == (f"{__name__}.IClock", f"Sequence[{__name__}.IPlugin]")


def test_graph_numbers_repeated_names() -> None:
    class IConfig(ABC):
        pass

    class IFlags(ABC):
        pass

    c = Container()
    c.register_instance(IConfig, {})
    c.register_factory(IClock, RealClock)  # a different name does not shift the numbers
    c.register_instance(IFlags, {})
    c.register_instance(IPlugin, {})
    assert list(c.graph()) == [
        "builtins.dict", f"{__name__}.RealClock", "builtins.dict#1", "builtins.dict#2"]


def test_dump_graph_shows_lifetimes_providers_and_gaps() -> None:
    class Host:
        def __init__(self, clock: IClock, plugins: Sequence[IPlugin]) -> None:
            pass

    c = Container()
    c.register(Host)
    text = c.dump_graph()
    assert "Host [singleton] provides" in text
    assert "clock: " in text and "<- MISSING" in text
    assert "<- 0 providers" in text
    c.register_factory(IClock, RealClock)
    assert f"<- {__name__}.RealClock" in c.dump_graph()
