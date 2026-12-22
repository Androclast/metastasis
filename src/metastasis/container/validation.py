"""Finding every problem in the graph for ``validate()``, first without
building anything, then by building it to catch constructors that raise."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..errors import Problem
from .binding import internal_refusal, is_extension_point, is_protocol
from .hooks import hook_marked
from .lifetime import Lifetime
from .names import qualified_name

if TYPE_CHECKING:
    from .binding import Binding
    from .container import Container, Scope


def graph_problems(container: Container,
                   only: Sequence[Binding] | None = None) -> list[Problem]:
    """Every problem in the graph. With ``only``, just those bindings are
    built, but the whole graph is still checked. Bindings affected by a static
    problem are not built, since they would only fail again."""
    problems, tainted = _static_problems(container)
    candidates = container._bindings if only is None else only
    problems.extend(_build_problems(
        container, [b for b in candidates if b.id not in tainted]))
    return problems


def _static_problems(container: Container) -> tuple[list[Problem], set[int]]:
    """The problems found without building, and the ids of the bindings they
    make unbuildable, directly or through a dependency."""
    problems: list[Problem] = []
    seen: set[str] = set()
    tainted: set[int] = set()

    def add(message: str, location: str | None, *culprits: Binding) -> None:
        tainted.update(b.id for b in culprits)
        if message not in seen:
            seen.add(message)
            problems.append(Problem(message, location))

    for iface, found in container._by_iface.items():
        if len(found) > 1 and not is_extension_point(iface) and iface not in container._overrides:
            add(f"{qualified_name(iface)} is ambiguous: provided by "
                + ", ".join(b.name for b in found), found[1].location)

    for binding in container._bindings:
        where = binding.location
        if binding.kind == "class":
            for iface in binding.ifaces:
                if (iface is not binding.target and not is_protocol(iface)
                        and not issubclass(binding.target, iface)):
                    add(f"{binding.name} is bound under {qualified_name(iface)} "
                        "but does not subclass it", where, binding)
            if binding.lifetime is not Lifetime.SINGLETON and hook_marked(binding.target):
                add(f"{binding.name} has @handles/@task marks but is "
                    f"{binding.lifetime.value}; hooks are bound on singletons only", where)
        if (binding.lifetime is not Lifetime.SINGLETON
                and any(is_extension_point(i) for i in binding.ifaces)):
            add(f"{binding.name} provides an extension point but is "
                f"{binding.lifetime.value}; extension-point providers are singletons", where)
        for dep in binding.deps():
            if dep.problem or dep.iface is None:
                add(f"{binding.name}: {dep.problem}", where, binding)
                continue
            if dep.many:
                continue
            providers = container._providers(dep.iface)
            if is_extension_point(dep.iface):
                add(f"{binding.name}: parameter {dep.param!r} injects the extension point "
                    f"{qualified_name(dep.iface)} bare; inject "
                    f"Sequence[{dep.iface.__qualname__}]", where, binding)
            elif not providers:
                add(f"{binding.name}: nothing provides {qualified_name(dep.iface)} "
                    f"(parameter {dep.param!r})", where, binding)
            elif len(providers) > 1:
                tainted.add(binding.id)  # the ambiguity was already reported above
            else:
                refusal = internal_refusal(providers[0], binding)
                if refusal:
                    add(refusal, where, binding)

    for cycle in _cycles(container):
        add("dependency cycle: " + " -> ".join(b.name for b in cycle),
            cycle[0].location, *cycle)
    for path in _captives(container):
        add("captive dependency: " + " -> ".join(
            f"{b.name} ({b.lifetime.value})" for b in path), path[0].location, path[0])

    # Whatever depends on a tainted binding cannot be built either.
    changed = True
    while changed:
        changed = False
        for binding in container._bindings:
            if binding.id not in tainted and any(
                    d.id in tainted for d in _single_deps(container, binding)):
                tainted.add(binding.id)
                changed = True
    return problems, tainted


def _single_deps(container: Container, binding: Binding) -> list[Binding]:
    """The bindings ``binding`` would be built from, where that is unambiguous."""
    out = []
    for dep in binding.deps():
        if dep.iface is None or dep.many or dep.problem:
            continue
        found = container._providers(dep.iface)
        if len(found) == 1 and not is_extension_point(dep.iface):
            out.append(found[0])
    return out


def _cycles(container: Container) -> list[tuple[Binding, ...]]:
    cycles: list[tuple[Binding, ...]] = []
    done: set[int] = set()
    reported: set[frozenset[int]] = set()

    def visit(binding: Binding, path: list[Binding]) -> None:
        if binding in path:
            cycle = tuple(path[path.index(binding):]) + (binding,)
            key = frozenset(b.id for b in cycle)
            if key not in reported:
                reported.add(key)
                cycles.append(cycle)
            return
        if binding.id in done:
            return
        path.append(binding)
        for dep in _single_deps(container, binding):
            visit(dep, path)
        path.pop()
        done.add(binding.id)

    for binding in container._bindings:
        visit(binding, [])
    return cycles


def _captives(container: Container) -> list[tuple[Binding, ...]]:
    """Paths from a singleton, through transients, to a scoped binding."""
    captives: list[tuple[Binding, ...]] = []

    def walk(path: tuple[Binding, ...]) -> None:
        for dep in _single_deps(container, path[-1]):
            if dep in path:
                continue  # a cycle, which is reported separately
            if dep.lifetime is Lifetime.SCOPED:
                captives.append(path + (dep,))
            elif dep.lifetime is Lifetime.TRANSIENT:
                walk(path + (dep,))

    for binding in container._bindings:
        if binding.kind != "instance" and binding.lifetime is Lifetime.SINGLETON:
            walk((binding,))
    return captives


def _build_problems(container: Container, bindings: Sequence[Binding]) -> list[Problem]:
    """Build ``bindings``, reporting a constructor that raises at its own
    class and each class that depends on it as depending on a failure."""
    problems: list[Problem] = []
    failed: set[int] = set()
    failures: dict[int, tuple[BaseException, Binding]] = {}

    def attempt(binding: Binding, scope: Scope | None) -> None:
        if binding.id in failed:
            return
        failures.clear()  # another class may raise the same exception object again
        try:
            obj = container._build(binding, scope, ())
        except Exception as exc:
            culprit = failures.get(id(exc), (exc, binding))[1]
            if culprit is not binding and culprit.id not in _dependencies(container, binding):
                culprit = binding  # not one of its dependencies, so it raised it itself
            if culprit.id not in failed:
                failed.add(culprit.id)
                problems.append(Problem(
                    f"building {culprit.name} raised {type(exc).__name__}: {exc}",
                    culprit.location))
            if culprit is not binding:
                failed.add(binding.id)
                problems.append(Problem(
                    f"{binding.name} depends on {culprit.name}, which failed",
                    binding.location))
            return
        if (binding.kind == "factory" and binding.lifetime is not Lifetime.SINGLETON
                and hook_marked(type(obj))):
            problems.append(Problem(
                f"{binding.name} builds {qualified_name(obj)}, which has @handles/@task "
                f"marks, but is {binding.lifetime.value}; hooks are bound on singletons "
                "only", binding.location))

    outer, container._failures = container._failures, failures
    try:
        for binding in bindings:
            if binding.kind != "instance" and binding.lifetime is Lifetime.SINGLETON:
                attempt(binding, None)
        with container.scope() as throwaway:
            for binding in bindings:
                if binding.lifetime is not Lifetime.SINGLETON:
                    attempt(binding, throwaway)
    finally:
        container._failures = outer
    return problems


def _dependencies(container: Container, binding: Binding) -> set[int]:
    """The ids of everything ``binding`` is built from, transitively, through
    unambiguous single dependencies and extension point providers."""
    seen: set[int] = set()
    stack = [binding]
    while stack:
        for dep in stack.pop().deps():
            if dep.iface is None or dep.problem:
                continue
            providers = container._providers(dep.iface)
            if not dep.many and len(providers) != 1:
                continue
            for provider in providers:
                if provider.id not in seen:
                    seen.add(provider.id)
                    stack.append(provider)
    return seen
