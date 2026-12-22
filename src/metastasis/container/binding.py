"""``Binding``, one registration, and ``Dep``, one dependency read from a
class's ``__init__`` or a factory's signature."""

from __future__ import annotations

import collections.abc
import dataclasses
import functools
import inspect
import itertools
import types
import typing
from typing import Any

from ..markers import marks_of
from .lifetime import Lifetime
from .names import package_of, qualified_name, unwrap_partial


def is_extension_point(iface: object) -> bool:
    marks = marks_of(iface)
    return bool(marks and marks.extension_point)


def internal_refusal(binding: Binding, requester: Binding | None) -> str | None:
    """Why ``requester`` may not have ``binding``, or None if it may. A None
    ``requester`` stands for a ``resolve()`` call."""
    if not binding.internal:
        return None
    owner = package_of(binding.defining_module)
    if requester is None:
        return (f"{binding.name} is @internal to {owner}: resolve() never returns an "
                f"internal class; inject it into a class of {owner} instead")
    if package_of(requester.defining_module) != owner:
        return (f"{requester.name} cannot depend on {binding.name}: it is @internal "
                f"to {owner}")
    return None


def is_protocol(iface: type) -> bool:
    return bool(getattr(iface, "_is_protocol", False))


def _is_optional(annotation: object) -> bool:
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        return type(None) in typing.get_args(annotation)
    return False


@dataclasses.dataclass(frozen=True)
class Dep:
    """One parameter of a class's ``__init__`` or of a factory."""

    param: str
    iface: type | None
    many: bool
    positional: bool
    problem: str | None = None


_ids = itertools.count(1)


@dataclasses.dataclass(eq=False)
class Binding:
    """One registration, with what builds it and the interfaces it is bound
    under."""

    kind: str  # "class" | "factory" | "instance"
    target: Any
    ifaces: tuple[type, ...]
    lifetime: Lifetime
    priority: int
    internal: bool
    name: str
    location: str | None
    module: str | None = None  # the Module that installed it
    id: int = dataclasses.field(default_factory=lambda: next(_ids))
    _deps: list[Dep] | None = None

    @property
    def defining_module(self) -> str:
        """The ``__module__`` that ``@internal`` checks, taken from the class,
        the factory (a partial's wrapped function), or an instance's type."""
        if self.kind == "instance":
            return type(self.target).__module__
        return str(getattr(unwrap_partial(self.target), "__module__", "") or "")

    def deps(self) -> list[Dep]:
        if self._deps is None:
            self._deps = [] if self.kind == "instance" else _analyse(
                self.target, factory=self.kind == "factory")
        return self._deps


def _hinted(target: Any) -> Any:
    """The function holding ``target``'s parameter hints, such as a class's
    ``__init__``, a partial's function or a callable object's ``__call__``."""
    while isinstance(target, functools.partial):
        target = target.func
    if inspect.isclass(target):
        return _own_init(target)
    if inspect.isfunction(target) or inspect.ismethod(target):
        return target
    return type(target).__call__


def _own_init(cls: type) -> Any:
    """The first ``__init__`` in ``cls``'s MRO not supplied by ``typing`` (as
    ``Protocol`` supplies one to its subclasses), else ``object.__init__``."""
    for klass in cls.__mro__:
        init = vars(klass).get("__init__")
        if init is not None and getattr(init, "__module__", None) != "typing":
            return init
    return object.__init__


def _analyse(target: Any, *, factory: bool) -> list[Dep]:
    """The parameters to autowire, each with the interface it asks for or why
    it cannot be autowired."""
    hinted = _hinted(target)
    if hinted is object.__init__:
        return []
    try:
        hints = typing.get_type_hints(hinted)
        if inspect.isclass(target) and hinted is not target.__init__:
            # __init__ is a typing stand-in, so read the real one, minus self.
            params = list(inspect.signature(hinted).parameters.values())[1:]
            signature = inspect.Signature(params)
        else:
            signature = inspect.signature(target)
    except Exception as exc:  # for example NameError on a bad forward reference
        return [Dep("?", None, False, False, f"cannot read its type hints ({exc})")]
    deps: list[Dep] = []
    for param in signature.parameters.values():
        positional = param.kind is inspect.Parameter.POSITIONAL_ONLY

        def refuse(reason: str) -> None:
            deps.append(Dep(param.name, None, False, positional, reason))

        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            refuse(f"parameter {param.name!r}: *args and **kwargs cannot be autowired")
            continue
        if param.default is not inspect.Parameter.empty:
            if factory:
                continue  # a factory's defaulted parameter keeps its default
            refuse(f"parameter {param.name!r} has a default; every dependency is required")
            continue
        annotation = hints.get(param.name)
        if annotation is None:
            refuse(f"parameter {param.name!r} has no type hint")
        elif _is_optional(annotation):
            refuse(f"parameter {param.name!r} is Optional; every dependency is required")
        elif typing.get_origin(annotation) is collections.abc.Sequence:
            args = typing.get_args(annotation)
            if len(args) == 1 and inspect.isclass(args[0]):
                if is_extension_point(args[0]):
                    deps.append(Dep(param.name, args[0], True, positional))
                else:
                    refuse(f"parameter {param.name!r}: Sequence[{args[0].__qualname__}] "
                           "needs an @extension_point interface")
            else:
                refuse(f"parameter {param.name!r}: Sequence needs one interface, not {annotation!r}")
        elif inspect.isclass(annotation):
            deps.append(Dep(param.name, annotation, False, positional))
        else:
            refuse(f"parameter {param.name!r}: cannot inject {annotation!r}")
    return deps


def dep_label(dep: Dep) -> str:
    if dep.iface is None:
        return "?"
    name = qualified_name(dep.iface)
    return f"Sequence[{name}]" if dep.many else name
