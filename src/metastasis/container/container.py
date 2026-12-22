"""``Container``, with ``Scope`` and ``Override``.

``Container`` holds all of the state and does registration and resolution
itself. Installing modules, binding hooks, starting and stopping, and
validation live in ``installing``, ``hooks``, ``lifecycle`` and
``validation``, and the public methods here call into them.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from ..errors import (
    InternalAccessError, Problem, RegistrationError, ResolutionError, ValidationError)
from ..markers import marks_of
from . import hooks, installing, lifecycle, validation
from .binding import Binding, dep_label, internal_refusal, is_extension_point
from .extensions import ExtensionView
from .hooks import EventSink, TaskRunner
from .lifetime import Lifetime, checked_lifetime
from .names import caller_location, qualified_name, source_location, unwrap_partial

if TYPE_CHECKING:
    from ..modules import Module
    from .lifecycle import Starting

_T = TypeVar("_T")


class Scope:
    """Holds one instance of each ``SCOPED`` binding.

    Create one with ``Container.scope()``. Used as a context manager, it is
    closed on exit. Singletons and transients resolve from a scope just as
    they do from the container.
    """

    def __init__(self, container: Container) -> None:
        self._container = container
        self._instances: dict[int, object] = {}
        self._closed = False

    def resolve(self, iface: Callable[..., _T]) -> _T:
        """Build or return the instance bound under ``iface``, in this scope."""
        if self._closed:
            raise ResolutionError("this scope is closed")
        return self._container._resolve(iface, self)

    def close(self) -> None:
        """Drop this scope's instances. Resolving from it afterwards raises
        ``ResolutionError``."""
        self._instances.clear()
        self._closed = True

    @property
    def closed(self) -> bool:
        """Whether ``close()`` has been called."""
        return self._closed

    def __enter__(self) -> Scope:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Container:
    """Holds registrations and the instances built from them.

    Register classes, instances and factories, call ``seal()`` once boot is
    done, then resolve. Dependencies are autowired by type from ``__init__``
    type hints, and all of them are required.

    Registration and resolution share one reentrant lock, and constructors run
    while it is held. A constructor must not do IO or wait on another thread:
    if that thread resolves from this container, it waits for the lock forever.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bindings: list[Binding] = []
        self._by_iface: dict[type, list[Binding]] = {}
        self._overrides: dict[type, list[Binding]] = {}  # per interface, the last one wins
        self._singletons: dict[int, object] = {}
        self._built: list[tuple[Binding, object]] = []  # singletons, deps first
        self._constructing: set[int] = set()  # bindings whose constructor is running
        self._sealed = False
        self._installing: str | None = None
        self._modules: dict[str, Module] = {}
        self._hooked: set[int] = set()  # instances whose hooks are all bound
        self._bound: set[tuple[int, str, object]] = set()  # (instance, attribute, event | "task")
        self._task_names: set[str] = set()
        self._running: list[object] | None = None
        self._starting: Starting | None = None  # while start() runs
        self._loop: asyncio.AbstractEventLoop | None = None  # start()'s, while started
        # Set while validating. Maps id(exc) to each constructor failure and
        # the innermost binding whose constructor raised it.
        self._failures: dict[int, tuple[BaseException, Binding]] | None = None
        self._verifying: int | None = None  # the thread running install_guarded's verify

    def _refuse_while_verifying(self, what: str) -> None:
        if self._verifying is not None and self._verifying == threading.get_ident():
            raise RuntimeError(
                f"{what}() was called while install_guarded() runs its verify; "
                "verify only reads the container")

    # -- registration -------------------------------------------------------

    def register(self, cls: type, lifetime: Lifetime = Lifetime.SINGLETON) -> None:
        """Register ``cls``, built by autowiring its ``__init__``.

        It is bound under the interfaces named by its ``@provides`` mark, or
        under the class itself if it has none.
        """
        self._refuse_while_verifying("register")
        if not inspect.isclass(cls):
            raise TypeError(f"register() takes a class, not {cls!r}")
        marks = marks_of(cls)
        with self._lock:
            if any(b.kind == "class" and b.target is cls for b in self._bindings):
                raise RegistrationError(f"{qualified_name(cls)} is already registered")
            self._add(Binding(
                kind="class", target=cls,
                ifaces=marks.provides if marks and marks.provides else (cls,),
                lifetime=checked_lifetime(lifetime),
                priority=marks.rank if marks else 0,
                internal=bool(marks and marks.internal),
                name=qualified_name(cls), location=source_location(cls)))

    def register_instance(self, iface: type, obj: object, *, priority: int = 0) -> None:
        """Bind an already-built ``obj`` under ``iface`` (a singleton)."""
        self._refuse_while_verifying("register_instance")
        if not inspect.isclass(iface):
            raise TypeError(f"register_instance() takes an interface class, not {iface!r}")
        with self._lock:
            self._add(Binding(
                kind="instance", target=obj, ifaces=(iface,), lifetime=Lifetime.SINGLETON,
                priority=priority, internal=False, name=qualified_name(obj),
                location=caller_location()))

    def register_factory(
        self, ifaces: type | tuple[type, ...], fn: Callable[..., object], *,
        lifetime: Lifetime = Lifetime.SINGLETON, priority: int = 0,
    ) -> None:
        """Bind the result of ``fn`` under ``ifaces``.

        The interfaces share one binding, so a singleton factory builds a
        single instance for all of them. Parameters of ``fn`` are autowired by
        type hint, except those with a default, which keep it. If ``fn``, or
        the function inside a partial, is marked ``@internal``, the binding is
        internal.
        """
        self._refuse_while_verifying("register_factory")
        listed = ifaces if isinstance(ifaces, tuple) else (ifaces,)
        if not listed or not all(inspect.isclass(i) for i in listed):
            raise TypeError(f"register_factory() takes interface classes, not {ifaces!r}")
        if not callable(fn):
            raise TypeError(f"register_factory() takes a callable, not {fn!r}")
        marks = marks_of(unwrap_partial(fn))
        with self._lock:
            self._add(Binding(
                kind="factory", target=fn, ifaces=listed, lifetime=checked_lifetime(lifetime),
                priority=priority, internal=bool(marks and marks.internal),
                name=qualified_name(fn),
                location=source_location(unwrap_partial(fn)) or caller_location()))

    def _add(self, binding: Binding) -> None:
        if self._sealed:
            raise RegistrationError(
                f"the container is sealed; {binding.name} was registered too late")
        binding.module = self._installing
        self._bindings.append(binding)
        for iface in binding.ifaces:
            self._by_iface.setdefault(iface, []).append(binding)

    # -- modules ------------------------------------------------------------

    def install(self, module: Module) -> None:
        """Install ``module`` by running its ``install()``.

        What it registers is tagged with the module's name. A second module
        with the same name raises ``RegistrationError``. If ``install()``
        raises, its registrations are removed and the error propagates.
        """
        installing.install(self, module)

    def install_guarded(
        self, module: Module, *,
        verify: Callable[[Sequence[object]], Iterable[Problem]] | None = None,
    ) -> list[Problem]:
        """Install an optional ``module`` into a validated container, or leave
        the container unchanged.

        The module is installed, the graph it adds is validated, and its
        singletons are built (its other bindings are resolved once in a
        throwaway scope). If anything fails, everything the module registered
        or built is rolled back and the problems are returned. An empty list
        means the module is in, and only then should the caller apply its
        other contributions. A ``BaseException`` that is not an ``Exception``,
        such as ``KeyboardInterrupt``, rolls back the same way and propagates.

        ``verify`` applies the caller's own rules. It receives the singletons
        this install built, once each and in registration order. Objects that
        existed before, such as earlier singletons, ``register_instance``
        objects and overrides, are left out. Returning any problem or anything
        that is not a ``Problem``, or raising an ``Exception``, refuses the
        module.

        ``verify`` runs under the container's lock, so it must not wait on
        another thread that uses the container. It must only read: from its
        thread, ``register*()``, ``install*()``, ``override()`` and undoing
        one, ``seal()``, ``bind_hooks()``, ``start()`` and ``stop()`` raise
        ``RuntimeError``, which refuses the module.
        """
        return installing.install_guarded(self, module, verify=verify)

    @property
    def modules(self) -> tuple[str, ...]:
        """The names of the installed modules, in install order."""
        return tuple(self._modules)

    # -- hooks and lifecycle ------------------------------------------------

    def bind_hooks(self, *, events: EventSink | None = None,
                   tasks: TaskRunner | None = None) -> None:
        """Subscribe ``@handles`` and schedule ``@task`` methods of every
        singleton built so far.

        Each instance is bound once, so a later call binds only singletons
        built since. ``register_instance`` objects are skipped. Every mark is
        checked before anything is bound, so ``HookShapeError`` (a mark on
        something other than a plain or async function), ``RegistrationError``
        (a duplicate task name) and ``TypeError`` (a missing sink) leave
        nothing bound. If a sink raises part-way, what it accepted stays bound
        and the next call binds the rest.

        Do not call it inside a module's ``install()``. Rolling that install
        back does not undo the bindings.
        """
        hooks.bind_hooks(self, events=events, tasks=tasks)

    async def start(self) -> None:
        """Call ``on_start()`` (sync or async) on each built singleton that
        has one, dependencies first.

        Providers of an injected extension point count as dependencies.
        ``on_start`` and ``on_stop`` are found by name and need no mark.
        Calling ``start()`` again before ``stop()`` raises ``RuntimeError``.
        If an ``on_start`` raises, what had started gets ``on_stop()`` in
        reverse order, and the error propagates with a note if stopping failed
        too. A ``stop()`` during ``start()`` lets the current ``on_start``
        finish, stops what had started, and makes ``start()`` raise
        ``RuntimeError``. ``stop()`` must then run on this same event loop.
        """
        await lifecycle.start(self)

    async def stop(self) -> None:
        """Call ``on_stop()`` (sync or async) on what ``start()`` started, in
        reverse order.

        It does nothing if the container is not running, and singletons built
        after ``start()`` are not stopped. Every ``on_stop`` runs even if one
        raises. The failures are then raised as an ``ExceptionGroup``, or a
        ``BaseException`` such as ``CancelledError`` is re-raised on its own.

        Called during ``start()``, it aborts the start and waits until
        ``start()`` has stopped what it started. That includes waiting for the
        current ``on_start``, so bound a shutdown with ``asyncio.timeout()``.
        Called from inside an ``on_start`` or a task it created, it requests
        the abort without waiting.

        While the loop ``start()`` ran on is open, calling ``stop()`` from
        another loop or with no running loop raises ``RuntimeError``. Once
        that loop is closed, any loop may call it.
        """
        await lifecycle.stop(self)

    # -- sealing ------------------------------------------------------------

    def seal(self) -> None:
        """End registration. Injected extension points become readable and
        are fixed to the providers registered by now."""
        self._refuse_while_verifying("seal")
        with self._lock:
            self._sealed = True

    @property
    def sealed(self) -> bool:
        """Whether ``seal()`` has been called."""
        return self._sealed

    # -- validation ---------------------------------------------------------

    def validate(self) -> None:
        """Check the whole graph and build it, then report every problem.

        The checks cover missing and ambiguous interfaces, parameters that
        cannot be autowired, misused extension points, cycles, captive
        dependencies (a singleton depending on a scoped service), and
        ``@handles``/``@task`` marks on classes that are not singletons.
        Everything those problems leave untouched is then built, with
        non-singletons resolved once in a throwaway scope. A constructor that
        raises is reported once, at its own class, and each class depending
        on it is reported as depending on a failure. Raises
        ``ValidationError`` listing every problem with its file and line.
        """
        with self._lock:
            problems = validation.graph_problems(self)
            if problems:
                raise ValidationError(problems)

    # -- test aids ----------------------------------------------------------

    def override(self, iface: Callable[..., _T], obj: object) -> Override[_T]:
        """Make ``obj`` the only provider of ``iface`` for every lookup.

        This is a test aid. It replaces the registrations for ``resolve()``,
        injection, extension points and ``validate()``, and ignores
        ``@internal`` restrictions. ``obj`` is not checked against ``iface``,
        so a fake or a mock works. Instances already built keep what they were
        given, so override before resolving. The override is permanent unless
        used as a context manager::

            with container.override(IClock, FrozenClock()):
                ...

        Overrides of one interface stack. The latest one still in place wins,
        and undoing one removes only that one, in any order.
        """
        self._refuse_while_verifying("override")
        if not inspect.isclass(iface):
            raise TypeError(f"override() takes an interface class, not {iface!r}")
        with self._lock:
            binding = Binding(
                kind="instance", target=obj, ifaces=(iface,), lifetime=Lifetime.SINGLETON,
                priority=0, internal=False, name=qualified_name(obj),
                location=caller_location())
            self._overrides.setdefault(iface, []).append(binding)
            return Override[_T](self, iface, obj, binding)

    def _remove_override(self, iface: type, binding: Binding) -> None:
        self._refuse_while_verifying("Override.undo")
        with self._lock:
            stack = self._overrides.get(iface, [])
            if binding in stack:
                stack.remove(binding)
            if not stack:
                self._overrides.pop(iface, None)

    def graph(self) -> dict[str, tuple[str, ...]]:
        """Map each registration to the interfaces its parameters ask for.

        Keys are the qualified names of the registered classes, factories and
        instances, in registration order. An extension point dependency is
        shown as ``Sequence[...]``. When registrations share a name, the first
        keeps it and later ones become ``name#1``, ``name#2`` and so on.
        """
        with self._lock:
            out: dict[str, tuple[str, ...]] = {}
            seen: dict[str, int] = {}
            for binding in self._bindings:
                count = seen.get(binding.name, 0)
                seen[binding.name] = count + 1
                key = f"{binding.name}#{count}" if count else binding.name
                out[key] = tuple(dep_label(d) for d in binding.deps())
            return out

    def dump_graph(self) -> str:
        """The graph as readable text, one block per registration, for logs
        and test failures."""
        lines: list[str] = []
        with self._lock:
            for binding in self._bindings:
                ifaces = ", ".join(qualified_name(i) for i in binding.ifaces)
                flags = binding.lifetime.value + (", internal" if binding.internal else "")
                lines.append(f"{binding.name} [{flags}] provides {ifaces}")
                for dep in binding.deps():
                    if dep.iface is None or dep.problem:
                        lines.append(f"    ! {dep.problem}")
                        continue
                    found = self._providers(dep.iface)
                    if dep.many:
                        target = f"{len(found)} provider{'s' if len(found) != 1 else ''}"
                    elif len(found) == 1:
                        target = found[0].name
                    else:
                        target = "MISSING" if not found else "AMBIGUOUS"
                    lines.append(f"    {dep.param}: {dep_label(dep)} <- {target}")
        return "\n".join(lines)

    # -- resolution ---------------------------------------------------------

    def resolve(self, iface: Callable[..., _T]) -> _T:
        """Build or return the instance bound under ``iface``.

        A ``SCOPED`` binding can only be resolved from a ``Scope``. Read an
        extension point with ``extensions()`` instead.
        """
        return self._resolve(iface, None)

    def scope(self) -> Scope:
        """A new scope for ``SCOPED`` instances."""
        return Scope(self)

    def extensions(self, iface: Callable[..., _T]) -> tuple[_T, ...]:
        """The providers of the extension point ``iface``, for fanning out at
        runtime.

        They are ordered by priority, then qualified name, then registration
        order. The result is empty before ``seal()``. If ``iface`` is not an
        ``@extension_point``, this raises ``ResolutionError``. ``@internal``
        providers are included, as they are when injected.
        """
        if not inspect.isclass(iface):
            raise TypeError(f"extensions() takes an interface class, not {iface!r}")
        if not is_extension_point(iface):
            raise ResolutionError(
                f"{qualified_name(iface)} is not an @extension_point: extensions() reads "
                "only extension points; resolve() it instead")
        if not self._sealed:
            return ()
        return cast(tuple[_T, ...], self._contributions(iface))

    def _resolve(self, iface: Callable[..., _T], scope: Scope | None) -> _T:
        if not inspect.isclass(iface):
            raise TypeError(f"resolve() takes an interface class, not {iface!r}")
        with self._lock:
            binding = self._single(iface, None)
            return cast(_T, self._build(binding, scope, ()))

    def _providers(self, iface: type) -> list[Binding]:
        """The bindings providing ``iface``. An override replaces them all."""
        if iface in self._overrides:
            return [self._overrides[iface][-1]]
        return self._by_iface.get(iface, [])

    def _single(self, iface: type, requester: Binding | None) -> Binding:
        needed = f" (needed by {requester.name})" if requester else ""
        if is_extension_point(iface):
            raise ResolutionError(
                f"{qualified_name(iface)} is an extension point: inject "
                f"Sequence[{iface.__qualname__}], or call extensions(){needed}")
        found = self._providers(iface)
        if not found:
            raise ResolutionError(f"nothing provides {qualified_name(iface)}{needed}")
        if len(found) > 1:
            raise ResolutionError(
                f"{qualified_name(iface)} is ambiguous{needed}: provided by "
                + ", ".join(b.name for b in found))
        refusal = internal_refusal(found[0], requester)
        if refusal:
            raise InternalAccessError(refusal)
        return found[0]

    def _contributions(self, iface: type) -> tuple[object, ...]:
        with self._lock:
            ordered = sorted(self._providers(iface),
                             key=lambda b: (b.priority, b.name, b.id))
            return tuple(self._build(b, None, ()) for b in ordered)

    def _build(self, binding: Binding, scope: Scope | None,
               chain: tuple[Binding, ...]) -> object:
        if binding.kind == "instance":
            return binding.target
        if binding.lifetime is Lifetime.SINGLETON and binding.id in self._singletons:
            return self._singletons[binding.id]
        if binding.lifetime is Lifetime.SCOPED:
            if scope is None:
                raise ResolutionError(
                    f"{binding.name} is scoped: resolve it from a scope"
                    + (f" (needed by {chain[-1].name})" if chain else ""))
            if binding.id in scope._instances:
                return scope._instances[binding.id]
        if binding in chain:
            cycle = chain[chain.index(binding):] + (binding,)
            raise ResolutionError("dependency cycle: " + " -> ".join(b.name for b in cycle))
        if binding.id in self._constructing:
            # Reached again while its constructor runs. This happens through an
            # extension point read inside a constructor, which the chain misses.
            raise ResolutionError(
                f"dependency cycle through an extension point: {binding.name} is needed "
                "while it is being built")

        self._constructing.add(binding.id)
        try:
            args: list[object] = []
            kwargs: dict[str, object] = {}
            inner_scope = None if binding.lifetime is Lifetime.SINGLETON else scope
            for dep in binding.deps():
                if dep.problem or dep.iface is None:
                    raise ResolutionError(f"{binding.name}: {dep.problem}")
                if dep.many:
                    value: object = ExtensionView(self, dep.iface)
                else:
                    value = self._build(self._single(dep.iface, binding), inner_scope,
                                        chain + (binding,))
                if dep.positional:
                    args.append(value)
                else:
                    kwargs[dep.param] = value
            try:
                obj = binding.target(*args, **kwargs)
            except Exception as exc:
                if self._failures is not None:
                    self._failures.setdefault(id(exc), (exc, binding))
                raise
        finally:
            self._constructing.discard(binding.id)
        if binding.lifetime is Lifetime.SINGLETON:
            self._singletons[binding.id] = obj
            self._built.append((binding, obj))
        elif binding.lifetime is Lifetime.SCOPED and scope is not None:
            scope._instances[binding.id] = obj
        return obj


class Override(Generic[_T]):
    """Returned by ``Container.override()``, already applied.

    It is undone by ``undo()`` or on leaving a ``with`` block.
    """

    def __init__(self, container: Container, iface: type, obj: object,
                 binding: Binding) -> None:
        self._container = container
        self._iface = iface
        self._obj = obj
        self._binding = binding

    def undo(self) -> None:
        """Remove this override.

        The interface's latest remaining override takes effect again, or its
        registrations if none is left. Undoing twice has no further effect.
        """
        self._container._remove_override(self._iface, self._binding)

    def __enter__(self) -> _T:
        return cast(_T, self._obj)

    def __exit__(self, *exc: object) -> None:
        self.undo()
