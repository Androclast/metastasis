Typed dependency injection container for Python 3.11+.

## Installation

figure it out lol

## Usage

I'll probably longpost about individual things at a later time but you have:

Classes that require things that are not picky of a specific thing.

```python
from abc import ABC, abstractmethod

from metastasis import Container, provides

class Ammo(ABC):
    """Abstract thing"""
    @abstractmethod
    def fire(self) -> str: ...

class Gun:
    def __init__(self, ammo: Ammo) -> None:
        self.ammo = ammo

    def shoot(self) -> str:
        return self.ammo.fire()
```

Providers for said thing.

```python
@provides(Ammo)
class Bullets(Ammo):
    def fire(self) -> str:
        return "bang"
```

Registration and validation for said thing.

```python
container = Container()
container.register(Bullets)   # Things
container.register(Gun)
container.validate()          # Check if nothing blows up
container.seal()              # lock

gun = container.resolve(Gun)  # load
assert gun.shoot() == "bang"
```

Lifetimes for things.

```python
from metastasis import Lifetime


class Safe:
    pass


class Casing:
    pass


class Target:
    pass


container = Container()
container.register(Safe)
container.register(Casing, lifetime=Lifetime.TRANSIENT)
container.register(Target, lifetime=Lifetime.SCOPED)

assert container.resolve(Safe) is container.resolve(Safe)
assert container.resolve(Casing) is not container.resolve(Casing)

with container.scope() as lane_1, container.scope() as lane_2:
    assert lane_1.resolve(Target) is lane_1.resolve(Target)
    assert lane_1.resolve(Target) is not lane_2.resolve(Target)
```

Extension points for things.
```python
from metastasis import extension_point
from collections.abc import Sequence

@extension_point
class Attachment(ABC):
    @abstractmethod
    def name(self) -> str: ...


@provides(Attachment, priority=1)
class Laser(Attachment):
    def name(self) -> str:
        return "laser"


@provides(Attachment, priority=2)
class Flashlight(Attachment):
    def name(self) -> str:
        return "flashlight"


class Rail:
    def __init__(self, attachments: Sequence[Attachment]) -> None:
        self.attachments = attachments

    def list(self) -> list[str]:
        return [a.name() for a in self.attachments]


container = Container()
for part in (Flashlight, Laser, Rail):
    container.register(part)
container.seal()
assert container.resolve(Rail).list() == ["laser", "flashlight"]
```

Internals for things that are not your problem.
```python
from metastasis import internal

@internal
class FiringPin: ...
```

Events for things.
```python
from dataclasses import dataclass
from typing import ClassVar

from metastasis import handles
from metastasis.events import Event, EventBus


@dataclass(frozen=True, kw_only=True)
class ShotFired(Event):
    name: ClassVar[str] = "shot.fired"
    sound: str


class ShotCounter:
    def __init__(self) -> None:
        self.shots = 0

    @handles(ShotFired)
    def count(self, event: ShotFired) -> None:
        self.shots += 1


bus = EventBus()
container = Container()
container.register(ShotCounter)
container.validate()
container.bind_hooks(events=bus)

bus.emit(ShotFired(sound="bang"))
assert container.resolve(ShotCounter).shots == 1
```

They're also cancellable!
```python
from metastasis.events import CancellableEvent


@dataclass(frozen=True, kw_only=True)
class TriggerPulled(CancellableEvent):
    name: ClassVar[str] = "trigger.pulled"


def safety(event: TriggerPulled) -> None:
    event.cancel("the safety is on")


bus.subscribe(TriggerPulled, safety)   # plain functions are fine too

pull = TriggerPulled()
bus.emit(pull)
if pull.cancelled:
    print(pull.reasons)   # "the safety is on"
else:
    gun.shoot()
```

Lifecycles for things.
```python
from metastasis import task

class Armory:
    def on_start(self) -> None:
        print("unlocked")

    @task("clean", every=3600)
    def clean(self) -> None:
        print("cleaning")

    def on_stop(self) -> None:
        print("locked")
```

Tests for things
```python
class Blanks(Ammo):
    def fire(self) -> str:
        return "click"


container = Container()
container.register(Bullets)
container.register(Gun)
with container.override(Ammo, Blanks()):
    assert container.resolve(Gun).shoot() == "click"
```

Modules for things, also comes with its own validators and refusal to load if its actually faulty

```python
from metastasis import Module


class AmmoModule(Module):
    name = "ammo"

    def install(self, container: Container) -> None:
        container.register(Bullets)


class GunModule(Module):
    name = "gun"

    def install(self, container: Container) -> None:
        container.register(Gun)


container = Container()
container.install(AmmoModule())
container.install(GunModule())
container.validate()
assert container.resolve(Gun).shoot() == "bang" # Ammo coming from somewhere else is perfectly fine!
```

Modules for things that have bad things, or things you dont trust in there get alerted about:
```python
class Grip:
    pass


class Bayonet:
    def __init__(self, grip: Grip) -> None:
        self.grip = grip


class BayonetModule(Module):
    name = "bayonet"

    def install(self, container: Container) -> None:
        container.register(Bayonet)


problems = container.install_guarded(BayonetModule()) # if we don't like or unsure of something we use install_guarded
for problem in problems:
    print("skipped:", problem)   # Bayonet has no Grip

assert container.resolve(Gun).shoot() == "bang"   # gun is fine
```


