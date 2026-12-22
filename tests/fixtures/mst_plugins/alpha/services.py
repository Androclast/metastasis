from abc import ABC

from metastasis.markers import handles, provides


class IGreeter(ABC):
    pass


class Hello:
    pass


@provides(IGreeter)
class Greeter(IGreeter):
    @handles(Hello)
    def on_hello(self, event: Hello) -> None:
        pass
