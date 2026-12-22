from metastasis.container import Container
from metastasis.modules import Module


class SameName(Module):
    name = "same"

    def install(self, container: Container) -> None:
        pass
