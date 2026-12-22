from metastasis.container import Container
from metastasis.modules import Module

from .services import Greeter


class AlphaModule(Module):
    name = "alpha"

    def install(self, container: Container) -> None:
        container.register(Greeter)
