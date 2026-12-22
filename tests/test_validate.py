"""validate() reports every problem at once, each with its file:line."""

from abc import ABC
from collections.abc import Sequence
from typing import Optional, Protocol

import pytest

from metastasis.container import Container, Lifetime, source_location
from metastasis.errors import Problem, ValidationError
from metastasis.markers import extension_point, handles, provides, task


class IClock(ABC):
    pass


class IMissing(ABC):
    pass


@extension_point
class IPlugin(ABC):
    pass


class Event:
    pass


class Greets(Protocol):
    def greet(self) -> str: ...


class CycleA:
    def __init__(self, b: "CycleB") -> None:
        pass


class CycleB:
    def __init__(self, a: CycleA) -> None:
        pass


@provides(IPlugin)
class ReentrantPlugin(IPlugin):
    def __init__(self, host: "EagerHost") -> None:
        pass


class EagerHost:
    def __init__(self, plugins: Sequence[IPlugin]) -> None:
        self.first = list(plugins)  # builds ReentrantPlugin, which needs EagerHost


SHARED = RuntimeError("shared")


def container(*classes: type) -> Container:
    c = Container()
    for cls in classes:
        c.register(cls)
    return c


def problems_of(c: Container) -> list[str]:
    with pytest.raises(ValidationError) as caught:
        c.validate()
    return [str(p) for p in caught.value.problems]


def problem_set(c: Container) -> set[Problem]:
    with pytest.raises(ValidationError) as caught:
        c.validate()
    return set(caught.value.problems)


def raised(cls: type, error: str) -> Problem:
    return Problem(f"building {name(cls)} raised RuntimeError: {error}", source_location(cls))


def failed(cls: type, dependency: type) -> Problem:
    return Problem(f"{name(cls)} depends on {name(dependency)}, which failed",
                   source_location(cls))


def name(cls: type) -> str:
    return f"{__name__}.{cls.__qualname__}"


# -- what validate() builds ------------------------------------------------------

def test_builds_every_singleton() -> None:
    built = []

    class Clock(IClock):
        def __init__(self) -> None:
            built.append("clock")

    class Repo:
        def __init__(self, clock: IClock) -> None:
            built.append("repo")

    c = Container()
    c.register_factory(IClock, Clock)
    c.register(Repo)
    c.validate()
    assert built == ["clock", "repo"]


def test_builds_the_rest_in_a_throwaway_scope() -> None:
    built = []

    class PerRequest:
        def __init__(self) -> None:
            built.append(self)

    c = container()
    c.register(PerRequest, lifetime=Lifetime.SCOPED)
    c.validate()
    assert len(built) == 1
    with c.scope() as scope:
        assert scope.resolve(PerRequest) is not built[0]


def test_skips_what_static_problems_break() -> None:
    built: list[object] = []

    class Fine:
        def __init__(self) -> None:
            built.append(self)

    class Raises:
        def __init__(self) -> None:
            raise RuntimeError("unrelated")

    class Broken:
        def __init__(self, missing: IMissing) -> None:
            pass

    class NeedsBroken:
        def __init__(self, broken: Broken) -> None:
            built.append(self)

    problems = problems_of(container(Fine, Raises, Broken, NeedsBroken))
    assert len(problems) == 2, problems
    assert any("nothing provides" in p for p in problems)
    assert any("RuntimeError: unrelated" in p for p in problems)
    assert [type(b).__name__ for b in built] == ["Fine"]


# -- reporting --------------------------------------------------------------------

def test_reports_every_problem_with_location() -> None:
    @provides(IClock)
    class ClockA(IClock):
        pass

    @provides(IClock)
    class ClockB(IClock):
        pass

    class NeedsMissing:
        def __init__(self, missing: IMissing) -> None:
            pass

    class Defaulted:
        def __init__(self, clock: Optional[IClock] = None) -> None:
            pass

    problems = problems_of(container(ClockA, ClockB, NeedsMissing, Defaulted))
    assert len(problems) == 3, problems
    assert any("IClock is ambiguous" in p and "ClockA" in p and "ClockB" in p for p in problems)
    assert any("nothing provides" in p and "IMissing" in p for p in problems)
    assert any("has a default" in p for p in problems)
    assert all("test_validate.py:" in p for p in problems), problems


def test_error_message_lists_every_problem() -> None:
    class A:
        def __init__(self, missing: IMissing) -> None:
            pass

    class B:
        def __init__(self, n: int = 1) -> None:
            pass

    with pytest.raises(ValidationError) as caught:
        container(A, B).validate()
    text = str(caught.value)
    assert text.startswith("2 problems in the container:")
    assert "IMissing" in text and "has a default" in text


# -- parameters and cycles ---------------------------------------------------------

@pytest.mark.parametrize("why, expected", [
    ("optional", "is Optional"),
    ("default", "has a default"),
    ("unhinted", "no type hint"),
])
def test_unautowirable_parameter(why: str, expected: str) -> None:
    if why == "optional":
        class Bad:
            def __init__(self, clock: Optional[IClock]) -> None:
                pass
    elif why == "default":
        class Bad:  # type: ignore[no-redef]
            def __init__(self, n: int = 3) -> None:
                pass
    else:
        class Bad:  # type: ignore[no-redef]
            def __init__(self, clock) -> None:  # type: ignore[no-untyped-def]
                pass

    assert any(expected in p for p in problems_of(container(Bad)))


def test_factory_default_parameter_allowed() -> None:
    def make(n: int = 3) -> IClock:
        return IClock()

    c = Container()
    c.register_factory(IClock, make)
    c.validate()


def test_cycle_reported_as_path() -> None:
    problems = problems_of(container(CycleA, CycleB))
    assert len(problems) == 1
    assert "dependency cycle:" in problems[0]
    assert ".CycleA -> " in problems[0] and ".CycleB -> " in problems[0]


def test_cycle_through_extension_point_read_in_init() -> None:
    c = container(ReentrantPlugin, EagerHost)
    c.seal()
    with pytest.raises(Exception) as caught:
        c.resolve(EagerHost)
    assert "dependency cycle through an extension point" in str(caught.value)
    assert not isinstance(caught.value, RecursionError)


def test_protocol_subclass_without_init() -> None:
    # typing gives Protocol subclasses an __init__(*args, **kwargs) of their own.
    @provides(Greets)
    class Impl(Greets):
        def greet(self) -> str:
            return "hi"

    c = container(Impl)
    c.validate()
    assert c.resolve(Greets).greet() == "hi"


def test_protocol_subclass_uses_inherited_init() -> None:
    class Base:
        def __init__(self, clock: IClock) -> None:
            self.clock = clock

    class Impl(Greets, Base):
        def greet(self) -> str:
            return "hi"

    @provides(IClock)
    class Clock(IClock):
        pass

    c = container(Clock, Impl)
    c.validate()
    assert c.graph()[name(Impl)] == (f"{__name__}.IClock",)
    assert isinstance(c.resolve(Impl).clock, Clock)


# -- lifetimes -----------------------------------------------------------------------

def test_captive_dependency() -> None:
    class PerRequest:
        pass

    class Middle:
        def __init__(self, request: PerRequest) -> None:
            pass

    class Root:
        def __init__(self, middle: Middle) -> None:
            pass

    c = container(Root)
    c.register(PerRequest, lifetime=Lifetime.SCOPED)
    c.register(Middle, lifetime=Lifetime.TRANSIENT)
    problems = problems_of(c)
    assert len(problems) == 1
    assert "captive dependency" in problems[0]
    assert "Root (singleton) -> " in problems[0]
    assert "Middle (transient) -> " in problems[0]
    assert "PerRequest (scoped)" in problems[0]


def test_scoped_may_depend_on_scoped() -> None:
    class A:
        pass

    class B:
        def __init__(self, a: A) -> None:
            pass

    c = Container()
    c.register(A, lifetime=Lifetime.SCOPED)
    c.register(B, lifetime=Lifetime.SCOPED)
    c.validate()


def test_hooks_on_non_singletons_reported() -> None:
    class Listener:
        @handles(Event)
        def on_event(self, event: Event) -> None:
            pass

    class Ticker:
        @task("tick", every=5)
        def tick(self) -> None:
            pass

    class Built:
        @handles(Event)
        def on_event(self, event: Event) -> None:
            pass

    c = Container()
    c.register(Listener, lifetime=Lifetime.TRANSIENT)
    c.register(Ticker, lifetime=Lifetime.SCOPED)
    c.register_factory(Built, Built, lifetime=Lifetime.TRANSIENT)
    problems = problems_of(c)
    assert len(problems) == 3
    assert all("hooks are bound on singletons only" in p for p in problems)


# -- failing constructors ------------------------------------------------------------

@pytest.mark.parametrize("dependent_first", [False, True])
def test_failed_init_blames_each_dependent_at_its_place(dependent_first: bool) -> None:
    class Boom:
        def __init__(self) -> None:
            raise RuntimeError("no config")

    class Uses:
        def __init__(self, boom: Boom) -> None:
            pass

    class Request:  # transient, so validate() builds it in the throwaway scope
        def __init__(self, uses: Uses) -> None:
            pass

    c = container(*((Uses, Boom) if dependent_first else (Boom, Uses)))
    c.register(Request, Lifetime.TRANSIENT)
    assert problem_set(c) == {
        raised(Boom, "no config"), failed(Uses, Boom), failed(Request, Boom)}


def test_shared_exception_blamed_on_each_raiser() -> None:
    class First:
        def __init__(self) -> None:
            raise SHARED

    class Uses:
        def __init__(self, first: First) -> None:
            pass

    class Second:  # depends on nothing, so the raise is its own
        def __init__(self) -> None:
            raise SHARED

    assert problem_set(container(First, Uses, Second)) == {
        raised(First, "shared"), failed(Uses, First), raised(Second, "shared")}


# -- extension points ------------------------------------------------------------------

def test_init_reading_extension_point_reported() -> None:
    @provides(IPlugin)
    class Plugin(IPlugin):
        pass

    class Eager:
        def __init__(self, plugins: Sequence[IPlugin]) -> None:
            self.first = list(plugins)

    problems = problems_of(container(Plugin, Eager))
    assert len(problems) == 1 and "ExtensionPointNotSealed" in problems[0]


def test_wrong_extension_point_injection_reported() -> None:
    class Bare:
        def __init__(self, plugin: IPlugin) -> None:
            pass

    class NotAPoint:
        def __init__(self, clocks: Sequence[IClock]) -> None:
            pass

    problems = problems_of(container(Bare, NotAPoint))
    assert len(problems) == 2
    assert any("injects the extension point" in p for p in problems)
    assert any("needs an @extension_point interface" in p for p in problems)


def test_extension_point_allows_many_providers() -> None:
    @provides(IPlugin)
    class A(IPlugin):
        pass

    @provides(IPlugin)
    class B(IPlugin):
        pass

    container(A, B).validate()


def test_extension_point_provider_must_be_singleton() -> None:
    @provides(IPlugin)
    class A(IPlugin):
        pass

    c = Container()
    c.register(A, lifetime=Lifetime.TRANSIENT)
    problems = problems_of(c)
    assert len(problems) == 1 and "extension-point providers are singletons" in problems[0]


def test_provider_must_subclass_its_interface() -> None:
    @provides(IClock)
    class NotAClock:
        pass

    problems = problems_of(container(NotAClock))
    assert len(problems) == 1 and "does not subclass" in problems[0]
