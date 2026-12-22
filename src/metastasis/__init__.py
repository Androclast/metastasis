"""A dependency-injection container with extension points, modules and events.

The public API is the names in ``__all__``. Every other name is internal,
whether or not it starts with ``_``.
"""

from .container import Container, EventSink, Lifetime, Override, Scope, TaskRunner
from .errors import (
    ExtensionPointNotSealed,
    HookShapeError,
    InternalAccessError,
    MetastasisError,
    Problem,
    RegistrationError,
    ResolutionError,
    ValidationError,
)
from .markers import extension_point, handles, internal, provides, task
from .modules import Discovered, Module, discover

__version__ = "1.0.0"

__all__ = [
    "Container",
    "Discovered",
    "EventSink",
    "ExtensionPointNotSealed",
    "HookShapeError",
    "InternalAccessError",
    "Lifetime",
    "MetastasisError",
    "Module",
    "Override",
    "Problem",
    "RegistrationError",
    "ResolutionError",
    "Scope",
    "TaskRunner",
    "ValidationError",
    "discover",
    "extension_point",
    "handles",
    "internal",
    "provides",
    "task",
]
