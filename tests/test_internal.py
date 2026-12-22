"""@internal: injected only within its package, never returned by resolve().

A package here is the first two components of the module name.
"""

import functools
from abc import ABC
from collections.abc import Sequence

import pytest

from metastasis.container import Container
from metastasis.errors import InternalAccessError, ResolutionError, ValidationError
from metastasis.markers import extension_point, internal, provides


class IShippingPolicy(ABC):
    pass


@extension_point
class IOrderDetail(ABC):
    pass


def in_package(module: str, cls: type) -> type:
    cls.__module__ = module
    return cls


def make_adapter() -> type:
    @internal
    class Adapter:
        pass

    return in_package("shop.shipping.novaposhta", Adapter)


def test_injected_within_its_package() -> None:
    Adapter = make_adapter()

    @provides(IShippingPolicy)
    class Policy(IShippingPolicy):
        def __init__(self, adapter: Adapter) -> None:  # type: ignore[valid-type]
            self.adapter = adapter

    in_package("shop.shipping.policy", Policy)
    c = Container()
    c.register(Adapter)
    c.register(Policy)
    c.validate()
    policy = c.resolve(IShippingPolicy)
    assert isinstance(policy.adapter, Adapter)  # type: ignore[attr-defined]


def test_resolve_refuses_it() -> None:
    Adapter = make_adapter()
    c = Container()
    c.register(Adapter)
    with pytest.raises(InternalAccessError) as caught:
        c.resolve(Adapter)
    assert "Adapter is @internal to shop.shipping" in str(caught.value)
    assert "resolve() never returns" in str(caught.value)
    # resolve() has no caller to check, so a scope refuses it as well.
    with c.scope() as scope, pytest.raises(InternalAccessError):
        scope.resolve(Adapter)


@pytest.mark.parametrize("module", ["addons.printing.labels", "shop.orders.repo"])
def test_other_package_cannot_depend_on_it(module: str) -> None:
    Adapter = make_adapter()

    class Printer:
        def __init__(self, adapter: Adapter) -> None:  # type: ignore[valid-type]
            pass

    in_package(module, Printer)
    c = Container()
    c.register(Adapter)
    c.register(Printer)
    with pytest.raises(InternalAccessError) as caught:
        c.resolve(Printer)
    message = str(caught.value)
    assert "Printer cannot depend on" in message and "Adapter" in message
    with pytest.raises(ValidationError) as validated:
        c.validate()
    assert any("cannot depend on" in str(p) for p in validated.value.problems)


@pytest.mark.parametrize("partial", [False, True])
def test_internal_factory_makes_binding_internal(partial: bool) -> None:
    @internal
    def make_policy(label: str = "") -> IShippingPolicy:
        return IShippingPolicy()

    make_policy.__module__ = "shop.shipping.wiring"
    c = Container()
    c.register_factory(
        IShippingPolicy, functools.partial(make_policy, label="np") if partial else make_policy)
    with pytest.raises(InternalAccessError):
        c.resolve(IShippingPolicy)


def test_partial_belongs_to_its_functions_package() -> None:
    Adapter = make_adapter()

    def make_policy(adapter: Adapter, label: str) -> IShippingPolicy:  # type: ignore[valid-type]
        return IShippingPolicy()

    make_policy.__module__ = "shop.shipping.wiring"
    c = Container()
    c.register(Adapter)
    c.register_factory(IShippingPolicy, functools.partial(make_policy, label="np"))
    c.validate()
    assert isinstance(c.resolve(IShippingPolicy), IShippingPolicy)


def test_extension_point_contributions_exempt() -> None:
    @internal
    @provides(IOrderDetail)
    class ShippingDetail(IOrderDetail):
        pass

    class Dock:
        def __init__(self, details: Sequence[IOrderDetail]) -> None:
            self.details = details

    in_package("shop.shipping.detail", ShippingDetail)
    in_package("core.dock", Dock)
    c = Container()
    c.register(ShippingDetail)
    c.register(Dock)
    c.validate()
    c.seal()
    assert [type(d) for d in c.resolve(Dock).details] == [ShippingDetail]
    assert [type(d) for d in c.extensions(IOrderDetail)] == [ShippingDetail]


def test_extensions_does_not_expose_it() -> None:
    Adapter = make_adapter()
    c = Container()
    c.register(Adapter)
    c.seal()
    with pytest.raises(ResolutionError, match="is not an @extension_point"):
        c.extensions(Adapter)
    with pytest.raises(InternalAccessError):
        c.resolve(Adapter)


def test_public_class_unaffected() -> None:
    class Public:
        pass

    in_package("shop.shipping.public", Public)
    c = Container()
    c.register(Public)
    assert isinstance(c.resolve(Public), Public)
