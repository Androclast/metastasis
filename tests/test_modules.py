"""Modules: install(), discover(), and install_guarded() with its rollback."""

import asyncio
import importlib
import sys
import threading
from abc import ABC
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from metastasis.container import Container, Lifetime, Override
from metastasis.errors import Problem, RegistrationError, ResolutionError
from metastasis.markers import extension_point, provides
from metastasis.modules import Module, discover

FIXTURES = Path(__file__).resolve().parent / "fixtures"

Install = Callable[[Container], object]


@pytest.fixture
def fixtures_on_path(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.syspath_prepend(str(FIXTURES))
    yield
    for name in [m for m in sys.modules if m.startswith(("mst_plugins", "mst_dupes"))]:
        del sys.modules[name]


class IClock(ABC):
    pass


class IMissing(ABC):
    pass


@extension_point
class IPlugin(ABC):
    pass


class Clock(IClock):
    pass


class Shared:
    pass


class NeedsMissing:
    def __init__(self, missing: IMissing) -> None:
        pass


def module(name: str, install: Install = lambda c: None) -> Module:
    cls = type(f"{name.title()}Module", (Module,), {
        "name": name, "install": lambda self, c: install(c)})
    instance: Module = cls()
    return instance


def clock_module(name: str = "clock") -> Module:
    return module(name, lambda c: c.register_factory(IClock, Clock))


def assert_untouched(c: Container) -> None:
    assert c.graph() == {} and c.modules == ()
    with pytest.raises(ResolutionError):
        c.resolve(IClock)


# -- install ----------------------------------------------------------------

def test_install() -> None:
    c = Container()
    c.install(clock_module())
    assert isinstance(c.resolve(IClock), Clock)
    assert c.modules == ("clock",)


def test_install_duplicate_name_refused() -> None:
    c = Container()
    c.install(module("clock"))
    with pytest.raises(RegistrationError, match="already installed"):
        c.install(module("clock"))


def test_raising_install_leaves_nothing() -> None:
    def install(c: Container) -> None:
        c.register_factory(IClock, Clock)
        raise RuntimeError("half-way")

    c = Container()
    with pytest.raises(RuntimeError):
        c.install(module("clock", install))
    assert_untouched(c)


def test_install_after_seal_refused() -> None:
    c = Container()
    c.seal()
    with pytest.raises(RegistrationError, match="sealed"):
        c.install(module("late"))
    problems = c.install_guarded(module("late"))
    assert len(problems) == 1 and "sealed" in str(problems[0])


# -- discover -----------------------------------------------------------------

@pytest.mark.usefixtures("fixtures_on_path")
def test_discover_lists_subpackages() -> None:
    found = discover("mst_plugins")
    assert [(d.name, d.wired) for d in found] == [
        ("alpha", True), ("beta", False), ("delta", False), ("gamma", False)]
    alpha = found[0]
    assert alpha.package == "mst_plugins.alpha"
    assert alpha.module is not None and alpha.module.name == "alpha"
    c = Container()
    c.install(alpha.module())
    services = importlib.import_module("mst_plugins.alpha.services")
    assert isinstance(c.resolve(services.IGreeter), services.Greeter)


@pytest.mark.usefixtures("fixtures_on_path")
def test_importing_marked_classes_registers_nothing() -> None:
    importlib.import_module("mst_plugins.alpha.services")
    discover("mst_plugins")
    assert Container().graph() == {}


@pytest.mark.usefixtures("fixtures_on_path")
def test_discover_duplicate_names_refused() -> None:
    with pytest.raises(RegistrationError, match="two modules are named 'same'"):
        discover("mst_dupes")


def test_discover_needs_a_package() -> None:
    with pytest.raises(TypeError, match="takes a package"):
        discover("metastasis.errors")


@pytest.fixture
def broken_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "mst_broken"
    files = {
        "__init__.py": "",
        "good/__init__.py": "",
        "good/module.py": (
            "from metastasis import Module\n"
            "class GoodModule(Module):\n"
            "    name = 'good'\n"
            "    def install(self, container): pass\n"),
        "missing/__init__.py": "",
        "missing/module.py": "import mst_no_such_thing\n",
        "raising/__init__.py": "",
        "raising/module.py": "x = 1\nraise RuntimeError('no config')\n",
        "syntax/__init__.py": "",
        "syntax/module.py": "def broken(:\n",
        "toplevel/__init__.py": "raise ValueError('bad package')\n",
        "toplevel/module.py": "",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield root
    for name in [m for m in sys.modules if m.startswith("mst_broken")]:
        del sys.modules[name]


def test_discover_reports_import_failures(broken_plugins: Path) -> None:
    found = discover("mst_broken")
    assert [d.name for d in found] == ["good", "missing", "raising", "syntax", "toplevel"]
    good, *bad = found
    assert good.wired and good.error is None
    for d in bad:
        assert not d.wired and d.module is None and d.error is not None
    missing, raising, syntax, toplevel = (d.error for d in bad)
    assert missing is not None and raising is not None
    assert syntax is not None and toplevel is not None
    assert "ModuleNotFoundError" in missing.message
    assert "mst_broken.missing.module failed to import" in missing.message
    assert "RuntimeError: no config" in raising.message
    assert "SyntaxError" in syntax.message
    assert "ValueError: bad package" in toplevel.message
    assert missing.location == f"{broken_plugins / 'missing' / 'module.py'}:1"
    assert raising.location == f"{broken_plugins / 'raising' / 'module.py'}:2"
    assert syntax.location == f"{broken_plugins / 'syntax' / 'module.py'}:1"
    assert toplevel.location == f"{broken_plugins / 'toplevel' / '__init__.py'}:1"


# -- install_guarded ----------------------------------------------------------

def test_guarded_installs_and_builds_singletons() -> None:
    built = []

    class Tracked(IClock):
        def __init__(self) -> None:
            built.append(self)

    c = Container()
    c.validate()
    assert c.install_guarded(module("clock", lambda c: c.register_factory(IClock, Tracked))) == []
    assert len(built) == 1 and c.resolve(IClock) is built[0]
    assert c.modules == ("clock",)


class Boom(IClock):
    def __init__(self) -> None:
        raise RuntimeError("no key")


def _register_then_need_missing(c: Container) -> None:
    c.register_factory(IClock, Clock)
    c.register(NeedsMissing)


def _register_then_raise(c: Container) -> None:
    c.register_factory(IClock, Clock)
    raise ValueError("bad manifest")


@pytest.mark.parametrize("install, expected", [
    (_register_then_need_missing, "nothing provides"),
    (lambda c: c.register_factory(IClock, Boom), "RuntimeError: no key"),
    (_register_then_raise, "install() raised ValueError: bad manifest"),
], ids=["missing", "init raises", "install raises"])
def test_guarded_rolls_back_a_broken_module(install: Install, expected: str) -> None:
    c = Container()
    problems = c.install_guarded(module("broken", install))
    assert len(problems) == 1 and expected in str(problems[0])
    assert_untouched(c)
    assert c.install_guarded(clock_module()) == []
    assert isinstance(c.resolve(IClock), Clock) and c.modules == ("clock",)


def test_guarded_duplicate_name_is_a_problem() -> None:
    c = Container()
    c.install(module("clock"))
    problems = c.install_guarded(module("clock"))
    assert len(problems) == 1 and "already installed" in str(problems[0])


def _interrupt(c: Container) -> None:
    c.register_factory(IClock, Clock)
    raise KeyboardInterrupt


class Cancelled(IClock):
    def __init__(self, shared: Shared) -> None:
        raise asyncio.CancelledError()


@pytest.mark.parametrize("install, fatal", [
    (_interrupt, KeyboardInterrupt),
    (lambda c: c.register_factory(IClock, Cancelled), asyncio.CancelledError),
], ids=["interrupt in install", "cancelled in init"])
def test_guarded_rolls_back_and_reraises_fatal(install: Install,
                                               fatal: type[BaseException]) -> None:
    c = Container()
    c.register(Shared)
    before = c.graph()
    with pytest.raises(fatal):
        c.install_guarded(module("fatal", install))
    assert c.graph() == before and c.modules == ()
    with pytest.raises(ResolutionError):
        c.resolve(IClock)
    assert c.install_guarded(clock_module()) == []
    assert isinstance(c.resolve(IClock), Clock)


def test_rollback_drops_singletons_the_module_built() -> None:
    built = []

    class Lazy:
        def __init__(self) -> None:
            built.append(self)

    class Needs:
        def __init__(self, lazy: Lazy) -> None:
            raise RuntimeError("after building Lazy")

    c = Container()
    c.register(Lazy)
    assert c.install_guarded(module("needs", lambda c: c.register(Needs)))
    # Lazy had not been built before the install, so the rollback discards it.
    first = c.resolve(Lazy)
    assert built[-1] is first and len(built) == 2


def test_guarded_module_reaches_earlier_views_after_seal() -> None:
    class Host:
        def __init__(self, plugins: Sequence[IPlugin]) -> None:
            self.plugins = plugins

    @provides(IPlugin)
    class Plugin(IPlugin):
        pass

    c = Container()
    c.register(Host)
    c.validate()
    host = c.resolve(Host)
    assert c.install_guarded(module("plugin", lambda c: c.register(Plugin))) == []
    c.seal()
    assert [type(p) for p in host.plugins] == [Plugin]


def test_rollback_includes_nested_install() -> None:
    inner = clock_module("inner")

    def outer_install(c: Container) -> None:
        c.install(inner)
        raise RuntimeError("outer failed")

    c = Container()
    assert c.install_guarded(module("outer", outer_install))
    assert c.modules == () and c.graph() == {}
    assert c.install_guarded(inner) == []  # not "already installed"


def test_checks_registrations_after_nested_install() -> None:
    class Broken:
        def __init__(self) -> None:
            raise RuntimeError("ctor raises")

    def outer_install(c: Container) -> None:
        c.install(module("inner"))
        c.register(Broken)

    c = Container()
    problems = c.install_guarded(module("outer", outer_install))
    assert len(problems) == 1 and "ctor raises" in str(problems[0])
    assert c.graph() == {} and c.modules == ()


def test_rollback_undoes_seal_and_override() -> None:
    def install(c: Container) -> None:
        c.register_factory(IClock, Clock)
        c.override(IMissing, "fake")
        c.seal()
        raise RuntimeError("after seal")

    c = Container()
    assert c.install_guarded(module("sealer", install))
    assert not c.sealed
    with pytest.raises(ResolutionError):
        c.resolve(IMissing)


# -- install_guarded(verify=...) ---------------------------------------------------

class IStore(ABC):
    pass


class IReader(ABC):
    pass


class Store(IStore, IReader):
    pass


class Recorder:
    """A verify callback that records what it was given and returns ``problems``."""

    def __init__(self, *problems: Problem) -> None:
        self.calls: list[Sequence[object]] = []
        self.problems = list(problems)

    def __call__(self, built: Sequence[object]) -> list[Problem]:
        self.calls.append(built)
        return self.problems


def test_verify_gets_new_singletons_in_build_order() -> None:
    class Earlier:
        pass

    class Transient:
        pass

    class Config:
        pass

    class Uses:
        def __init__(self, store: IStore, earlier: Earlier) -> None:
            self.store = store

    def install(c: Container) -> None:
        c.register(Uses)  # registered first, built second because it needs the store
        c.register_factory((IStore, IReader), Store)  # one instance, two interfaces
        c.register(Transient, lifetime=Lifetime.TRANSIENT)
        c.register_instance(Config, Config())

    verify = Recorder()
    c = Container()
    c.install(module("earlier", lambda c: c.register(Earlier)))
    c.validate()
    assert c.install_guarded(module("plugin", install), verify=verify) == []
    (seen,) = verify.calls
    uses, store = c.resolve(Uses), c.resolve(IStore)
    assert [type(o) for o in seen] == [Uses, Store]
    assert seen[0] is uses and seen[1] is store and uses.store is store


def test_verify_skips_objects_that_existed_before() -> None:
    class Earlier:
        pass

    config = Shared()
    c = Container()
    c.register(Earlier)
    c.register_instance(Shared, config)
    c.validate()
    earlier = c.resolve(Earlier)

    def install(c: Container) -> None:
        c.register_factory(IClock, lambda: earlier)  # an existing singleton
        c.register_factory(IMissing, lambda: config)  # a register_instance object
        c.register_factory(IPlugin, lambda: Clock())  # the only new object

    verify = Recorder()
    assert c.install_guarded(module("reuse", install), verify=verify) == []
    assert [type(o) for o in verify.calls[0]] == [Clock]


def test_verify_sees_what_a_factory_returned() -> None:
    class Concrete(IClock):
        def on_ping(self) -> None:
            pass

    def make_clock() -> IClock:  # the annotation does not show the concrete type
        return Concrete()

    seen: list[object] = []

    def verify(built: Sequence[object]) -> list[Problem]:
        seen.extend(built)
        return [Problem(f"{type(o).__name__} has on_ping") for o in built
                if hasattr(o, "on_ping")]

    c = Container()
    problems = c.install_guarded(
        module("clock", lambda c: c.register_factory(IClock, make_clock)), verify=verify)
    assert [type(o) for o in seen] == [Concrete]
    assert problems == [Problem("Concrete has on_ping")] and c.graph() == {}


def test_verify_problem_rolls_back() -> None:
    class Earlier:
        pass

    class Plugin:
        def __init__(self, earlier: Earlier) -> None:
            pass

    c = Container()
    c.install(module("earlier", lambda c: c.register(Earlier)))
    c.validate()
    earlier = c.resolve(Earlier)
    graph, modules = c.graph(), c.modules
    problem = Problem("Plugin.on_ping takes no event", "plugin.py:3")

    problems = c.install_guarded(module("plugin", lambda c: c.register(Plugin)),
                                 verify=Recorder(problem))
    assert problems == [problem]
    assert c.graph() == graph and c.modules == modules and modules == ("earlier",)
    assert not c.sealed and c.resolve(Earlier) is earlier
    with pytest.raises(ResolutionError):
        c.resolve(Plugin)
    assert c.install_guarded(module("plugin", lambda c: c.register(Plugin))) == []
    assert c.modules == ("earlier", "plugin")


def test_verify_raising_is_a_problem() -> None:
    def verify(built: Sequence[object]) -> list[Problem]:
        raise ValueError("unknown hook shape")

    c = Container()
    problems = c.install_guarded(clock_module(), verify=verify)
    assert len(problems) == 1
    assert "module 'clock': verify raised ValueError: unknown hook shape" in str(problems[0])
    assert c.graph() == {} and c.modules == ()


def test_verify_base_exception_rolls_back_and_propagates() -> None:
    def verify(built: Sequence[object]) -> list[Problem]:
        raise KeyboardInterrupt

    c = Container()
    with pytest.raises(KeyboardInterrupt):
        c.install_guarded(clock_module(), verify=verify)
    assert c.graph() == {} and c.modules == ()


def test_verify_returning_non_problem_refused() -> None:
    def verify(built: Sequence[object]) -> list[Problem]:
        return [Problem("fine"), "not a problem"]  # type: ignore[list-item]

    c = Container()
    problems = c.install_guarded(clock_module(), verify=verify)
    assert problems[0] == Problem("fine")
    assert "module 'clock': verify returned 'not a problem', not a Problem" in str(problems[1])
    assert c.graph() == {} and c.modules == ()


def test_verify_not_called_after_failure() -> None:
    verify = Recorder()
    c = Container()
    assert c.install_guarded(module("broken", lambda c: c.register(NeedsMissing)),
                             verify=verify)
    assert verify.calls == []


def test_verify_none() -> None:
    c = Container()
    assert c.install_guarded(clock_module(), verify=None) == []
    assert isinstance(c.resolve(IClock), Clock) and c.modules == ("clock",)


def test_verify_typing() -> None:
    # mypy --strict checks these calls. verify takes a Sequence[object] and may
    # return any iterable of Problem. A narrower parameter type is an error.
    def as_tuple(built: Sequence[object]) -> tuple[Problem, ...]:
        return ()

    def too_narrow(built: list[Clock]) -> list[Problem]:
        return []

    c = Container()
    assert c.install_guarded(module("a"), verify=as_tuple) == []
    assert c.install_guarded(module("b"), verify=lambda built: []) == []
    assert c.install_guarded(module("c"), verify=too_narrow) == []  # type: ignore[arg-type]


# -- verify may only read -------------------------------------------------------------

class Sink:
    def __init__(self) -> None:
        self.subscribed: list[object] = []

    def subscribe(self, event_type: type, fn: Callable[..., object]) -> None:
        self.subscribed.append(fn)


OVERRIDES: list[Override[object]] = []

MUTATORS: list[tuple[str, Install]] = [
    ("register", lambda c: c.register(Shared)),
    ("register_instance", lambda c: c.register_instance(IMissing, object())),
    ("register_factory", lambda c: c.register_factory(IMissing, Shared)),
    ("install", lambda c: c.install(module("sneaky"))),
    ("install_guarded", lambda c: c.install_guarded(module("sneaky"))),
    ("override", lambda c: c.override(IMissing, "fake")),
    ("Override.undo", lambda c: OVERRIDES[0].undo()),
    ("seal", lambda c: c.seal()),
    ("bind_hooks", lambda c: c.bind_hooks(events=Sink())),
    ("start", lambda c: asyncio.run(c.start())),
    ("stop", lambda c: asyncio.run(c.stop())),
]


@pytest.mark.parametrize("what, mutate", MUTATORS, ids=[m[0] for m in MUTATORS])
def test_verify_cannot_mutate(what: str, mutate: Install) -> None:
    c = Container()
    OVERRIDES[:] = [c.override(IMissing, "before")]
    c.validate()
    graph = c.graph()

    def verify(built: Sequence[object]) -> list[Problem]:
        mutate(c)
        return []

    problems = c.install_guarded(clock_module(), verify=verify)
    assert len(problems) == 1
    assert f"verify raised RuntimeError: {what}() was called while install_guarded()" in str(
        problems[0])
    assert "verify only reads" in str(problems[0])
    assert c.graph() == graph and c.modules == () and not c.sealed
    resolved: object = c.resolve(IMissing)
    assert resolved == "before"
    c.register(Shared)  # outside verify, mutating works again
    assert c.install_guarded(clock_module()) == []


def test_verify_may_read() -> None:
    @provides(IPlugin)
    class Plugin(IPlugin):
        pass

    def verify(built: Sequence[object]) -> list[Problem]:
        assert c.resolve(IClock) is built[0]
        assert any(key.endswith(".Clock") for key in c.graph())
        assert c.extensions(IPlugin) == () and c.dump_graph()
        return []

    def install(c: Container) -> None:
        c.register_factory(IClock, Clock)
        c.register(Plugin)

    c = Container()
    assert c.install_guarded(module("clock", install), verify=verify) == []


def test_other_thread_waits_for_verify_then_registers() -> None:
    started = threading.Event()
    errors: list[BaseException] = []

    def register_shared() -> None:
        started.set()
        try:
            c.register(Shared)
        except BaseException as exc:  # pragma: no cover - the assertion reports it
            errors.append(exc)

    other = threading.Thread(target=register_shared)

    def verify(built: Sequence[object]) -> list[Problem]:
        other.start()
        assert started.wait(5)
        other.join(0.2)
        assert other.is_alive()  # it waits for the lock and is not refused
        return []

    c = Container()
    assert c.install_guarded(clock_module(), verify=verify) == []
    other.join(5)
    assert not other.is_alive() and errors == []
    assert list(c.graph())[-1].endswith(".Shared") and isinstance(c.resolve(Shared), Shared)
