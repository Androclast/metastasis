"""The dependency-injection container.

``Container`` in ``container.py`` holds all of the state and does
registration and resolution. ``installing``, ``hooks``, ``lifecycle`` and
``validation`` each handle one other concern. These modules are internal, so
import from ``metastasis`` instead.
"""

from .container import Container, Override, Scope
from .hooks import EventSink, TaskRunner
from .lifetime import Lifetime
from .names import qualified_name as qualified_name
from .names import source_location as source_location

__all__ = ["Container", "Lifetime", "Scope", "Override", "EventSink", "TaskRunner"]
