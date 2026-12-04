"""Types the UiPath runtime stores in LangGraph checkpoints.

A checkpoint holds more than the graph state: the value a tool suspends on and
the value it is resumed with are saved in it too. LangGraph reads them back each
time it loads the checkpoint, including right after a suspend, when the runtime
turns the suspend value into a resume trigger.

LangGraph rebuilds a saved object only when its type is allowed. A type outside
its built-in list is rebuilt today with an "unregistered type" warning. With
``LANGGRAPH_STRICT_MSGPACK=true``, which LangGraph announces as the default of a
future version, the object comes back as plain data instead. The resume-trigger
handler does not recognise a plain dict as ``InvokeProcess`` or ``CreateTask``
and waits on an API trigger: the process or task is never started and the run
never resumes.

``allow_checkpoint_types`` registers the types this runtime stores, so they are
rebuilt in both modes and no longer warn.
"""

import dataclasses
import inspect
import logging
from enum import Enum
from functools import cache
from typing import Any, TypeVar, cast, get_args, get_origin, get_type_hints

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph, StateGraph
from pydantic import BaseModel
from typing_extensions import is_typeddict
from uipath.platform.action_center import Task
from uipath.platform.common import interrupt_models
from uipath.platform.context_grounding import ContextGroundingIndex, DeepRagResponse
from uipath.platform.orchestrator import Job

SaverT = TypeVar("SaverT", bound=BaseCheckpointSaver[Any])

TypeKey = tuple[str, str]
"""A type as LangGraph names it in a checkpoint: ``(module, class name)``."""

# The models ``UiPathResumeTriggerReader.read_trigger`` hands back to a tool.
_RESUME_VALUES: tuple[type, ...] = (Task, Job, DeepRagResponse, ContextGroundingIndex)

_UNREGISTERED_TYPE_WARNING = "Deserializing unregistered type"
_SERIALIZER_LOGGER = "langgraph.checkpoint.serde.jsonplus"


def _field_annotations(cls: type) -> list[Any]:
    if issubclass(cls, BaseModel):
        return [field.annotation for field in cls.model_fields.values()]
    try:
        return list(get_type_hints(cls, include_extras=True).values())
    except Exception:
        # An annotation that cannot be resolved here declares nothing we can read.
        return []


def _collect_declared_types(annotation: Any, found: set[type]) -> None:
    """Add the classes that ``annotation`` declares to ``found``.

    Follows containers, unions and the fields of every model, dataclass and
    TypedDict found, so a nested enum is collected along with the model that holds
    it. Each class is walked once, which ends the walk of a schema that refers to
    itself.
    """
    if get_origin(annotation) is not None:
        for arg in get_args(annotation):
            _collect_declared_types(arg, found)
        return
    if isinstance(annotation, Enum):
        # A member listed in a Literal, as in TaskRecipient.type.
        annotation = type(annotation)
    if not isinstance(annotation, type) or annotation in found:
        return
    if issubclass(annotation, Enum):
        found.add(annotation)
        return
    if not (
        issubclass(annotation, BaseModel)
        or dataclasses.is_dataclass(annotation)
        or is_typeddict(annotation)
    ):
        return
    found.add(annotation)
    for field_annotation in _field_annotations(annotation):
        _collect_declared_types(field_annotation, found)


def _type_keys(roots: list[Any]) -> frozenset[TypeKey]:
    found: set[type] = set()
    for root in roots:
        _collect_declared_types(root, found)
    # A TypedDict is saved as a plain dict: it is walked for its fields, not registered.
    return frozenset(
        (cls.__module__, cls.__name__) for cls in found if not is_typeddict(cls)
    )


@cache
def _platform_types() -> frozenset[TypeKey]:
    """Types of the resume-trigger protocol: what a tool suspends on and resumes with."""
    suspend_values = [
        cls
        for _, cls in inspect.getmembers(interrupt_models, inspect.isclass)
        if cls.__module__ == interrupt_models.__name__
    ]
    return _type_keys([*suspend_values, *_RESUME_VALUES])


def _schemas(graph: StateGraph[Any, Any, Any, Any]) -> list[Any]:
    """Schemas of ``graph`` and of the subgraphs added to it as nodes."""
    schemas = [*graph.schemas, graph.context_schema]
    for node in graph.nodes.values():
        if isinstance(node.runnable, CompiledStateGraph):
            schemas += _schemas(node.runnable.builder)
    return schemas


class _KnownTypeFilter(logging.Filter):
    """Drops LangGraph's "unregistered type" warning for the types registered here.

    While LangGraph allows every type its serializer ignores an allowlist, so it
    warns that a registered type will be blocked although it will not be.
    """

    def __init__(self) -> None:
        super().__init__()
        self.known: set[TypeKey] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not (
            isinstance(args, tuple)
            and len(args) >= 2
            and str(record.msg).startswith(_UNREGISTERED_TYPE_WARNING)
        ):
            return True
        module, name = args[0], args[1]
        return not (
            isinstance(module, str)
            and isinstance(name, str)
            and (module, name) in self.known
        )


_known_type_filter = _KnownTypeFilter()


def allow_checkpoint_types(
    saver: SaverT, graph: StateGraph[Any, Any, Any, Any] | None = None
) -> SaverT:
    """Let ``saver`` rebuild the types the UiPath runtime stores in checkpoints.

    Args:
        saver: The checkpoint saver the runtime created.
        graph: The graph about to be compiled with ``saver``. The types its
            schemas declare, which is what its channels can hold, are registered
            along with the resume-trigger protocol types.

    Returns:
        The saver to use. It is ``saver`` itself while LangGraph allows every
        type, and a copy sharing its storage once LangGraph blocks them.
    """
    types = _platform_types()
    if graph is not None:
        types |= _type_keys(_schemas(graph))

    _known_type_filter.known |= types
    logging.getLogger(_SERIALIZER_LOGGER).addFilter(_known_type_filter)

    # with_allowlist copies the saver, so the copy has the saver's own class.
    return cast(SaverT, saver.with_allowlist(types))
