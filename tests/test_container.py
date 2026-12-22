"""Registration, autowiring, lifetimes, scopes and extension points.

This module does not use ``from __future__ import annotations``. Autowiring
reads ``__init__`` hints, and the classes defined inside tests could not be
found from string annotations.
"""

import functools
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Optional, cast

import pytest

from metastasis.container import Container, Lifetime
from metastasis.errors import (
    ExtensionPointNotSealed, RegistrationError, ResolutionError, ValidationError)
from metastasis.markers import extension_point, provides


class IClock(ABC):
    @abstractmethod
    def now(self) -> int: ...


class IRepo(ABC):
    pass


@extension_point
class IPlugin(ABC):
    @abstractmethod
    def label(self) -> str: ...


class FixedClock(IClock):
    def now(self) -> int:
        return 42


class Host:
    def __init__(self, plugins: Sequence[IPlugin]) -> None:
        self.plugins = plugins


class CycleA:
    def __init__(self, b: "CycleB") -> None:
        pass


class CycleB:
    def __init__(self, a: CycleA) -> None:
        pass


def plugin(name: str, priority: int = 0) -> type:
    @provides(IPlugin, priority=priority)
    class Plugin(IPlugin):
        def label(self) -> str:
            return name

    Plugin.__qualname__ = f"Plugin{name}"
    return Plugin


def labels(plugins: Sequence[IPlugin]) -> list[str]:
    return [p.label() for p in plugins]


# -- registration and autowiring ---------------------------------------------

def test_unmarked_class_binds_to_itself() -> None:
    c = Container()
    c.register(FixedClock)
    assert c.resolve(FixedClock).now() == 42


def test_provides_binds_only_its_interfaces() -> None:
    @provides(IClock)
    class Clock(IClock):
        def now(self) -> int:
            return 1

    c = Container()
    c.register(Clock)
    assert isinstance(c.resolve(IClock), Clock)
    with pytest.raises(ResolutionError, match="nothing provides"):
        c.resolve(Clock)


def test_autowires_by_type() -> None:
    @provides(IClock)
    class Clock(IClock):
        def now(self) -> int:
            return 7

    @provides(IRepo)
    class Repo(IRepo):
        def __init__(self, whatever_name: IClock) -> None:
            self.clock = whatever_name

    c = Container()
    c.register(Repo)
    c.register(Clock)
    repo = c.resolve(IRepo)
    assert isinstance(repo, Repo) and repo.clock.now() == 7


def test_autowires_positional_only() -> None:
    class NeedsClock:
        def __init__(self, clock: IClock, /) -> None:
            self.clock = clock

    c = Container()
    c.register_instance(IClock, FixedClock())
    c.register(NeedsClock)
    assert c.resolve(NeedsClock).clock.now() == 42


def test_register_instance() -> None:
    clock = FixedClock()
    c = Container()
    c.register_instance(IClock, clock)
    assert c.resolve(IClock) is clock


def test_register_twice_refused() -> None:
    c = Container()
    c.register(FixedClock)
    with pytest.raises(RegistrationError, match="already registered"):
        c.register(FixedClock)


def test_register_after_seal_refused() -> None:
    c = Container()
    c.seal()
    with pytest.raises(RegistrationError, match="sealed"):
        c.register(FixedClock)


def test_non_class_arguments_refused() -> None:
    c = Container()
    with pytest.raises(TypeError):
        c.register(FixedClock())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        c.register(FixedClock, lifetime="singleton")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        c.register_instance("IClock", FixedClock())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        c.resolve("IClock")  # type: ignore[arg-type]


# -- factories ---------------------------------------------------------------

def test_factory_for_several_interfaces_builds_once() -> None:
    class Both(IClock, IRepo):
        def now(self) -> int:
            return 3

    calls = []

    def make() -> Both:
        calls.append(1)
        return Both()

    c = Container()
    c.register_factory((IClock, IRepo), make)
    assert c.resolve(IClock) is cast(object, c.resolve(IRepo))
    assert calls == [1]


def test_factory_autowired_and_keeps_defaults() -> None:
    def make(clock: IClock, offset: int = 5) -> IRepo:
        repo = IRepo()
        repo.value = clock.now() + offset  # type: ignore[attr-defined]
        return repo

    c = Container()
    c.register_instance(IClock, FixedClock())
    c.register_factory(IRepo, make)
    assert c.resolve(IRepo).value == 47  # type: ignore[attr-defined]


def test_class_factory_autowires_its_init() -> None:
    class Repo(IRepo):
        label: str  # a class-level annotation, not a parameter

        def __init__(self, clock: IClock, label: str = "main") -> None:
            self.clock = clock
            self.label = label

    c = Container()
    c.register_instance(IClock, FixedClock())
    c.register_factory(IRepo, Repo)
    repo = c.resolve(IRepo)
    assert isinstance(repo, Repo) and repo.clock.now() == 42 and repo.label == "main"


def test_partial_and_callable_object_factories() -> None:
    def make(clock: IClock, label: str) -> IRepo:
        repo = IRepo()
        repo.label = f"{label}@{clock.now()}"  # type: ignore[attr-defined]
        return repo

    class Maker:
        def __call__(self, clock: IClock) -> FixedClock:
            return FixedClock()

    c = Container()
    c.register_instance(IClock, FixedClock())
    c.register_factory(IRepo, functools.partial(make, label="main"))
    c.register_factory(FixedClock, Maker())
    c.validate()
    assert c.resolve(IRepo).label == "main@42"  # type: ignore[attr-defined]
    assert isinstance(c.resolve(FixedClock), FixedClock)
    assert any(k.endswith(".make") for k in c.graph())


def test_instance_registration_has_a_location() -> None:
    c = Container()
    c.register_factory(IClock, FixedClock)
    c.register_instance(IClock, FixedClock())
    with pytest.raises(ValidationError) as caught:
        c.validate()
    (problem,) = caught.value.problems
    assert problem.location is not None and "test_container.py:" in problem.location


# -- lifetimes and scopes ----------------------------------------------------

def test_singleton_is_default() -> None:
    c = Container()
    c.register(FixedClock)
    assert c.resolve(FixedClock) is c.resolve(FixedClock)


def test_transient() -> None:
    c = Container()
    c.register(FixedClock, lifetime=Lifetime.TRANSIENT)
    c.register_factory(IClock, FixedClock, lifetime=Lifetime.TRANSIENT)
    assert c.resolve(FixedClock) is not c.resolve(FixedClock)
    assert c.resolve(IClock) is not c.resolve(IClock)


def test_scoped_is_one_per_scope() -> None:
    c = Container()
    c.register(FixedClock, lifetime=Lifetime.SCOPED)
    with c.scope() as first, c.scope() as second:
        assert first.resolve(FixedClock) is first.resolve(FixedClock)
        assert first.resolve(FixedClock) is not second.resolve(FixedClock)
    with pytest.raises(ResolutionError, match="scoped"):
        c.resolve(FixedClock)


def test_closed_scope_refuses_resolve() -> None:
    c = Container()
    c.register(FixedClock, lifetime=Lifetime.SCOPED)
    scope = c.scope()
    scope.close()
    with pytest.raises(ResolutionError, match="closed"):
        scope.resolve(FixedClock)


def test_scope_shares_singletons() -> None:
    c = Container()
    c.register(FixedClock)
    with c.scope() as scope:
        assert scope.resolve(FixedClock) is c.resolve(FixedClock)


def test_singleton_built_once_across_threads() -> None:
    built = []
    gate = threading.Barrier(8)

    class Slow:
        def __init__(self) -> None:
            built.append(self)

    c = Container()
    c.register(Slow)
    seen = []

    def worker() -> None:
        gate.wait()
        seen.append(c.resolve(Slow))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1 and all(s is built[0] for s in seen)


# -- resolution errors -------------------------------------------------------

def test_missing_dependency_names_its_consumer() -> None:
    class NeedsClock:
        def __init__(self, clock: IClock) -> None:
            pass

    c = Container()
    c.register(NeedsClock)
    with pytest.raises(ResolutionError, match=r"nothing provides .*IClock \(needed by .*NeedsClock\)"):
        c.resolve(NeedsClock)


def test_two_providers_are_ambiguous() -> None:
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
    with pytest.raises(ResolutionError, match="ambiguous"):
        c.resolve(IClock)


def test_cycle_is_named() -> None:
    c = Container()
    c.register(CycleA)
    c.register(CycleB)
    with pytest.raises(ResolutionError, match=r"cycle: .*CycleA -> .*CycleB -> .*CycleA"):
        c.resolve(CycleA)


@pytest.mark.parametrize("why", ["default", "optional", "unhinted", "varargs"])
def test_unautowirable_parameter_refused(why: str) -> None:
    if why == "default":
        class Bad:
            def __init__(self, clock: IClock = FixedClock()) -> None:
                pass
    elif why == "optional":
        class Bad:  # type: ignore[no-redef]
            def __init__(self, clock: Optional[IClock]) -> None:
                pass
    elif why == "unhinted":
        class Bad:  # type: ignore[no-redef]
            def __init__(self, clock) -> None:  # type: ignore[no-untyped-def]
                pass
    else:
        class Bad:  # type: ignore[no-redef]
            def __init__(self, *clocks: IClock) -> None:
                pass

    c = Container()
    c.register_instance(IClock, FixedClock())
    c.register(Bad)
    with pytest.raises(ResolutionError):
        c.resolve(Bad)


# -- extension points ---------------------------------------------------------

def test_extension_point_without_providers_is_empty() -> None:
    c = Container()
    c.register(Host)
    host = c.resolve(Host)
    c.seal()
    assert list(host.plugins) == []


def test_providers_ordered_by_priority_then_name() -> None:
    c = Container()
    for name, priority in [("c", 0), ("a", 5), ("b", 0)]:
        c.register(plugin(name, priority))
    c.register(Host)
    host = c.resolve(Host)
    c.seal()
    assert labels(host.plugins) == ["b", "c", "a"]
    assert len(host.plugins) == 3 and host.plugins[0].label() == "b"


def test_equal_providers_keep_registration_order() -> None:
    class Labelled(IPlugin):
        def __init__(self, text: str) -> None:
            self.text = text

        def label(self) -> str:
            return self.text

    c = Container()
    for text in ("first", "second", "third"):
        c.register_instance(IPlugin, Labelled(text))
    c.seal()
    assert labels(c.extensions(IPlugin)) == ["first", "second", "third"]


def test_extensions_refuses_a_plain_interface() -> None:
    c = Container()
    c.register_factory(IClock, FixedClock)
    with pytest.raises(ResolutionError, match="IClock is not an @extension_point"):
        c.extensions(IClock)
    c.seal()
    with pytest.raises(ResolutionError, match="it instead"):
        c.extensions(IClock)


def test_extensions_empty_before_seal() -> None:
    c = Container()
    c.register(plugin("a"))
    assert c.extensions(IPlugin) == ()
    c.seal()
    assert labels(c.extensions(IPlugin)) == ["a"]


def test_reading_view_before_seal_raises() -> None:
    c = Container()
    c.register(plugin("a"))
    c.register(Host)
    host = c.resolve(Host)
    with pytest.raises(ExtensionPointNotSealed):
        list(host.plugins)


def test_view_sees_providers_registered_later() -> None:
    c = Container()
    c.register(plugin("a"))
    c.register(Host)
    host = c.resolve(Host)
    c.register(plugin("b"))
    c.seal()
    assert labels(host.plugins) == ["a", "b"]
    assert labels(host.plugins) == ["a", "b"]


def test_providers_are_singletons() -> None:
    c = Container()
    c.register(plugin("a"))
    c.register(Host)
    c.register(type("Host2", (Host,), {}))
    c.seal()
    assert c.resolve(Host).plugins[0] is c.extensions(IPlugin)[0]


def test_bare_extension_point_cannot_be_resolved_or_injected() -> None:
    class Bare:
        def __init__(self, plugin: IPlugin) -> None:
            pass

    c = Container()
    c.register(plugin("a"))
    c.register(Bare)
    with pytest.raises(ResolutionError, match="extension point"):
        c.resolve(IPlugin)
    with pytest.raises(ResolutionError, match="extension point"):
        c.resolve(Bare)
