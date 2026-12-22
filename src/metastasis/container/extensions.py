"""``ExtensionView``: the lazy ``Sequence[I]`` an extension point is injected as."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, TypeVar, cast, overload

from ..errors import ExtensionPointNotSealed
from .names import qualified_name

if TYPE_CHECKING:
    from .container import Container

_T = TypeVar("_T")


class ExtensionView(Sequence[_T]):
    """The injected ``Sequence[I]``, a lazy view of the providers of ``I``
    that is fixed the first time it is read after ``seal()``."""

    def __init__(self, container: Container, iface: type) -> None:
        self._container = container
        self._iface = iface
        self._items: tuple[_T, ...] | None = None

    def _get(self) -> tuple[_T, ...]:
        if self._items is None:
            if not self._container.sealed:
                raise ExtensionPointNotSealed(
                    f"Sequence[{qualified_name(self._iface)}] was read before "
                    "Container.seal(); read it at call time, or use "
                    "container.extensions() in a runtime fan-out")
            self._items = cast(tuple[_T, ...], self._container._contributions(self._iface))
        return self._items

    @overload
    def __getitem__(self, index: int) -> _T: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[_T]: ...

    def __getitem__(self, index: int | slice) -> _T | Sequence[_T]:
        return self._get()[index]

    def __len__(self) -> int:
        return len(self._get())

    def __iter__(self) -> Iterator[_T]:
        return iter(self._get())

    def __repr__(self) -> str:
        state = "unsealed" if self._items is None else f"{len(self._items)} providers"
        return f"<Sequence[{qualified_name(self._iface)}] {state}>"
