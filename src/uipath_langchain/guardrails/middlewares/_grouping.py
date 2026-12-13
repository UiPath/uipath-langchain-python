"""Group a stage's guardrail checks into one container span.

Agent checks run as their own LangGraph nodes, so the checks of one stage
(e.g. agent input) are spread over several nodes, and their container goes
next to those nodes. LLM and tool checks run inside the model and ``tools``
nodes, so theirs goes inside them. An LLM input check whose action may pause
the run is the exception: it runs in a node before the model, so its container
starts beside that node and moves inside the model span when the model starts.
The first check of a stage starts the container; later checks reuse it.
``GuardrailStageCloser`` ends it when something else starts beside it or its
parent ends, and ``is_exported`` hides the now-empty guardrail node spans.
"""

import logging
import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, NamedTuple, TypeGuard

from langgraph.errors import GraphBubbleUp
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.trace import (
    NonRecordingSpan,
    Span,
    SpanContext,
    SpanKind,
    StatusCode,
    TraceFlags,
)
from uipath.core.guardrails import GuardrailScope
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.guardrails.decorators import GuardrailExecutionStage

from ._enforcement import container_attributes
from ._span_name import SpanName, SpanType
from ._spans import error_text, new_span

logger = logging.getLogger(__name__)


class _Stage(NamedTuple):
    name: str
    span_type: str
    # uipath_governance.* version and the hook the stage guards.
    attributes: dict[str, str]


_PRE = GuardrailExecutionStage.PRE
_POST = GuardrailExecutionStage.POST

# LangChain's names for the agent's model node and for a middleware's node before it.
_MODEL_NODE = "model"
_BEFORE_MODEL_NODE_SUFFIX = ".before_model"

_STAGES: dict[tuple[GuardrailScope, GuardrailExecutionStage], _Stage] = {
    (GuardrailScope.AGENT, _PRE): _Stage(
        SpanName.AGENT_PRE_GUARDRAILS,
        SpanType.AGENT_PRE_GUARDRAILS,
        container_attributes(GuardrailScope.AGENT, _PRE),
    ),
    (GuardrailScope.AGENT, _POST): _Stage(
        SpanName.AGENT_POST_GUARDRAILS,
        SpanType.AGENT_POST_GUARDRAILS,
        container_attributes(GuardrailScope.AGENT, _POST),
    ),
    (GuardrailScope.LLM, _PRE): _Stage(
        SpanName.LLM_PRE_GUARDRAILS,
        SpanType.LLM_PRE_GUARDRAILS,
        container_attributes(GuardrailScope.LLM, _PRE),
    ),
    (GuardrailScope.LLM, _POST): _Stage(
        SpanName.LLM_POST_GUARDRAILS,
        SpanType.LLM_POST_GUARDRAILS,
        container_attributes(GuardrailScope.LLM, _POST),
    ),
    (GuardrailScope.TOOL, _PRE): _Stage(
        SpanName.TOOL_PRE_GUARDRAILS,
        SpanType.TOOL_PRE_GUARDRAILS,
        container_attributes(GuardrailScope.TOOL, _PRE),
    ),
    (GuardrailScope.TOOL, _POST): _Stage(
        SpanName.TOOL_POST_GUARDRAILS,
        SpanType.TOOL_POST_GUARDRAILS,
        container_attributes(GuardrailScope.TOOL, _POST),
    ),
}


@dataclass
class _Container:
    span: Span
    span_type: str
    # Started beside a node before the model, to move inside the model span.
    awaits_model: bool = False
    last_check_end: int = 0  # ns
    ended: bool = False
    error_written: bool = False

    def end(self, end_time: int | None) -> None:
        if self.ended:
            return
        self.ended = True
        status = getattr(self.span, "status", None)
        if status is None or status.status_code is StatusCode.UNSET:
            self.span.set_status(StatusCode.OK)
        # Never before its last check: coarse clocks (Windows before Python
        # 3.13) can stamp the next sibling's start a tick earlier.
        self.span.end(end_time=max(end_time, self.last_check_end) if end_time else None)


class _GroupingState:
    """Process-wide state. Grouping is on while a closer is attached."""

    def __init__(self) -> None:
        self.in_use = False  # a guardrail middleware was built
        self.trace_manager: Any = None  # offered by the runtime factory
        self.closer: GuardrailStageCloser | None = None
        self.guardrail_nodes: dict[str, str] = {}  # node name -> stage span type
        # Nodes of a host's own graph that run a stage's checks and actions.
        self.stage_nodes: dict[str, str] = {}
        # Parent span id -> its open container. One at a time: starting a
        # stage's container ends the other stage's one under the same parent.
        self.containers: dict[int, _Container] = {}
        # Containers under an ended span, by that span's parent id.
        self.deferred: dict[int, list[_Container]] = {}
        # Re-entrant: starting a container runs the closer's on_start, which
        # takes it again on the same thread.
        self.lock = threading.RLock()

    @property
    def enabled(self) -> bool:
        return self.closer is not None


_state = _GroupingState()

GuardrailParentResolver = Callable[
    [GuardrailScope | None, GuardrailExecutionStage | None, str | None, str | None],
    Span | None,
]
"""(scope, stage, tool name, tool call id) -> parent span, or ``None``."""

_parent_resolver: GuardrailParentResolver | None = None


def register_guardrail_parent_resolver(
    resolver: GuardrailParentResolver | None,
) -> None:
    """Let the runtime choose where a check's container goes."""
    global _parent_resolver
    _parent_resolver = resolver


def close_deferred_guardrail_containers(parent: Span) -> None:
    """End the containers waiting under ``parent``'s ended calls."""
    _end_deferred(parent.get_span_context().span_id)


def _end_deferred(parent_span_id: int) -> None:
    with _state.lock:
        waiting = _state.deferred.pop(parent_span_id, [])
        for container in waiting:
            call = getattr(container.span, "parent", None)
            if call is not None and _state.containers.get(call.span_id) is container:
                del _state.containers[call.span_id]
    for container in waiting:
        container.end(container.last_check_end or None)


def continue_guardrail_container(
    parent: Span,
    container: SpanContext,
    scope: GuardrailScope,
    stage: GuardrailExecutionStage,
) -> None:
    """Let the checks of ``stage`` under ``parent`` join a container from before a pause.

    A runtime that restores a paused review's container calls this after the
    resume: the later checks of the same stage under the same parent join it
    instead of starting their own. It is not recorded in this process; the
    runtime writes its end. Nothing happens when grouping is off, the stage is
    unknown, ``container`` can't be grouped under, or a container is already
    open under ``parent``.
    """
    stage_spans = _STAGES.get((scope, stage))
    if not _state.enabled or stage_spans is None or not _can_group_under(container):
        return
    parent_id = parent.get_span_context().span_id
    with _state.lock:
        if parent_id in _state.containers:
            return
        _state.containers[parent_id] = _Container(
            NonRecordingSpan(container), stage_spans.span_type
        )


def close_guardrail_container_under(span: Span) -> None:
    """End the open container under ``span`` now."""
    with _state.lock:
        container = _state.containers.pop(span.get_span_context().span_id, None)
    if container is not None:
        container.end(time.time_ns())


def last_guardrail_check_end_under(span: Span) -> int | None:
    """When the last check of the open container under ``span`` ended, in ns."""
    with _state.lock:
        container = _state.containers.get(span.get_span_context().span_id)
    return (container.last_check_end or None) if container is not None else None


_current_container: ContextVar[Span | None] = ContextVar(
    "uipath_guardrail_container", default=None
)

# The container an action's check ran in, while the action runs in a later node.
_checked_container: ContextVar[Span | None] = ContextVar(
    "uipath_guardrail_checked_container", default=None
)


def checking_container() -> dict[str, str] | None:
    """Where the running check's container is, to save with its verdict.

    An action that runs in a later node, after a pause, puts its span there,
    next to the check it acts on.
    """
    span = _current_container.get()
    if span is None:
        return None
    context = span.get_span_context()
    if not _can_group_under(context):
        return None
    return {
        "trace_id": format(context.trace_id, "032x"),
        "span_id": format(context.span_id, "016x"),
    }


@contextmanager
def in_checked_container(saved: Mapping[str, Any] | None) -> Generator[None]:
    """Run an action's checks in the container ``saved``, where its check ran.

    They open no container of their own: it would hold only the action's span,
    away from the check.
    """
    token = _checked_container.set(_saved_container(saved))
    try:
        yield
    finally:
        _checked_container.reset(token)


def checked_container_context() -> otel_context.Context | None:
    """The context of the container the running action's check ran in, if saved.

    Given explicitly to the action's span: a current span deeper than the saved
    container, such as a runtime root under a restored span, would otherwise win.
    """
    checked = _checked_container.get()
    return trace.set_span_in_context(checked) if checked is not None else None


def _saved_container(saved: Mapping[str, Any] | None) -> Span | None:
    if not isinstance(saved, Mapping):
        return None
    try:
        context = SpanContext(
            trace_id=int(saved["trace_id"], 16),
            span_id=int(saved["span_id"], 16),
            is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
    except (KeyError, TypeError, ValueError):
        return None
    return NonRecordingSpan(context) if context.is_valid else None


# Set while a span starts whose upload ``is_exported`` holds back until it ends:
# a container that waits for the model, whose parent is final only then, and a
# span that ends as soon as it starts, whose upload at its start could land
# after the one at its end.
_held_until_end: ContextVar[bool] = ContextVar(
    "uipath_guardrail_held_until_end", default=False
)


@contextmanager
def held_until_end() -> Generator[None]:
    """Upload the spans started inside only when they end."""
    token = _held_until_end.set(True)
    try:
        yield
    finally:
        _held_until_end.reset(token)


def enable_guardrail_grouping(
    trace_manager: Any, current_span_provider: Callable[[], Span | None]
) -> None:
    """Register the span provider and offer the trace manager for grouping.

    Grouping turns on once a guardrail middleware is also in use.
    """
    UiPathSpanUtils.register_current_span_provider(
        guardrail_aware(current_span_provider)
    )
    _state.trace_manager = trace_manager
    _activate()


def guardrails_in_use() -> None:
    """Called by guardrail middlewares when built; grouping needs one in use."""
    _state.in_use = True
    _activate()


def register_guardrail_node(
    node_name: str, scope: GuardrailScope, stage: GuardrailExecutionStage
) -> None:
    """Record which stage a guardrail hook's LangGraph node belongs to."""
    _state.guardrail_nodes[node_name] = _STAGES[(scope, stage)].span_type
    guardrails_in_use()


def register_stage_node(
    node_name: str, scope: GuardrailScope, stage: GuardrailExecutionStage
) -> None:
    """Let a host's own node share its stage's container with the next one.

    Unlike a guardrail hook's node it stays an ordinary node of the host: its
    span is exported and its update is treated as any node's.
    """
    _state.stage_nodes[node_name] = _STAGES[(scope, stage)].span_type
    guardrails_in_use()


def is_guardrail_node(node_name: str) -> bool:
    """Whether ``node_name`` is the node of a guardrail hook."""
    return node_name in _state.guardrail_nodes


#: The private state key where guardrails keep their verdicts and the tool results
#: held for review; content no reviewer approved, so a host doesn't show it.
GUARDRAIL_STATE_KEY = "uipath_guardrail_output_actions"


def _activate() -> None:
    """Attach a closer to the offered trace manager if guardrails are in use."""
    with _state.lock:
        manager = _state.trace_manager
        if manager is None or not _state.in_use:
            return
        if _state.closer is None or _state.closer.trace_manager is not manager:
            _state.closer = GuardrailStageCloser(manager)
            manager.add_span_processor(_state.closer)


@contextmanager
def guardrail_stage(
    scope: GuardrailScope | None,
    stage: GuardrailExecutionStage | None,
    *,
    beside_node: bool = False,
    component: str | None = None,
    call_id: str | None = None,
    execution_id: bool = True,
) -> Generator[None]:
    """Run one check inside its stage's shared container.

    ``beside_node`` puts an LLM check's container beside its node, as an agent
    check's: the nodes around the model, where an input is checked and an
    output's action runs, are hidden. An input's container then moves inside
    the model span when the model starts.

    An action acting on a check saved before a pause uses the check's container.
    ``execution_id`` copies the node's ``execution.id`` onto a new container.
    """
    checked = _checked_container.get()
    if checked is not None:
        token = _current_container.set(checked)
        try:
            yield
        finally:
            _current_container.reset(token)
        return
    try:
        container = _shared_container(
            scope, stage, beside_node, component, call_id, execution_id
        )
    except Exception:
        logger.warning("Could not group a guardrail check", exc_info=True)
        container = None
    if container is None:
        yield
        return
    token = _current_container.set(container.span)
    try:
        yield
    except GraphBubbleUp:
        raise
    except Exception as exc:
        if not container.error_written:
            container.span.set_status(StatusCode.ERROR, error_text(exc))
        raise
    finally:
        _current_container.reset(token)
        container.last_check_end = time.time_ns()


def guardrail_aware(
    provider: Callable[[], Span | None],
) -> Callable[[], Span | None]:
    """Report the running check's container as the current span."""

    def current_span() -> Span | None:
        return _current_container.get() or provider()

    return current_span


def _shared_container(
    scope: GuardrailScope | None,
    stage: GuardrailExecutionStage | None,
    beside_node: bool = False,
    component: str | None = None,
    call_id: str | None = None,
    execution_id: bool = True,
) -> _Container | None:
    """Get the stage's open container, or start one. ``None`` if not grouped."""
    stage_spans = _STAGES.get((scope, stage))  # type: ignore[arg-type]
    if not _state.enabled or stage_spans is None:
        return None
    resolved = _resolved_place(scope, stage, component, call_id)
    place = resolved or _container_place(scope, beside_node)
    if place is None:
        return None
    node, parent = place
    awaits_model = (
        resolved is None
        and beside_node
        and (scope, stage) == (GuardrailScope.LLM, _PRE)
    )
    container = _open_container(
        stage_spans,
        parent,
        node,
        awaits_model=awaits_model,
        execution_id=execution_id,
    )
    grandparent = getattr(node, "parent", None)
    if resolved is not None and not node.is_recording() and grandparent is not None:
        with _state.lock:
            waiting = _state.deferred.setdefault(grandparent.span_id, [])
            if container not in waiting:
                waiting.append(container)
    return container


def _resolved_place(
    scope: GuardrailScope | None,
    stage: GuardrailExecutionStage | None,
    component: str | None,
    call_id: str | None,
) -> tuple[Span, SpanContext] | None:
    """The runtime's choice of parent, if any."""
    if _parent_resolver is None:
        return None
    span = _parent_resolver(scope, stage, component, call_id)
    if span is None:
        return None
    parent = span.get_span_context()
    return (span, parent) if _can_group_under(parent) else None


def _container_place(
    scope: GuardrailScope | None, beside_node: bool = False
) -> tuple[Span, SpanContext] | None:
    """The check's node and the container's parent, if a container there would close.

    Tool and LLM checks run inside the ``tools`` and model nodes, so their
    containers go inside them; agent checks beside their own node.
    """
    node = UiPathSpanUtils.get_external_current_span()
    if node is None or not node.is_recording():
        return None  # a sampled-out node never reports its end
    if scope in (GuardrailScope.TOOL, GuardrailScope.LLM) and not beside_node:
        parent: SpanContext | None = node.get_span_context()
    else:
        parent = getattr(node, "parent", None)
    if not _can_group_under(parent):
        return None
    return node, parent


def _open_container(
    stage: _Stage,
    parent: SpanContext,
    node: Span,
    *,
    awaits_model: bool = False,
    execution_id: bool = True,
) -> _Container:
    """Reuse ``stage``'s open container under ``parent``, or start it there.

    Starting it ends the other stage's container under the same parent, even if
    no sibling started in between (a middleware that answers a tool call itself).
    """
    with _state.lock:
        previous = _state.containers.get(parent.span_id)
        if previous is not None and previous.span_type == stage.span_type:
            return previous
        # Out while the new one starts, so the closer doesn't end it under the
        # lock; back in if the start fails.
        _state.containers.pop(parent.span_id, None)
        token = _held_until_end.set(awaits_model)
        try:
            container = _start_container(stage, parent, node, execution_id)
            container.awaits_model = awaits_model
        except Exception:
            if previous is not None:
                _state.containers[parent.span_id] = previous
            raise
        finally:
            _held_until_end.reset(token)
        _state.containers[parent.span_id] = container
    if previous is not None:
        previous.end(getattr(container.span, "start_time", None))
    return container


def _can_group_under(parent: SpanContext | None) -> TypeGuard[SpanContext]:
    """Whether a container under ``parent`` would ever be closed."""
    return parent is not None and parent.is_valid and parent.trace_flags.sampled


def _start_container(
    stage: _Stage, parent: SpanContext, node: Span, execution_id: bool = True
) -> _Container:
    """Start ``stage``'s container under ``parent``."""
    copied = (
        # Its parent is non-recording, so this isn't inherited.
        {"execution.id": (getattr(node, "attributes", None) or {}).get("execution.id")}
        if execution_id
        else {}
    )
    span = new_span(
        stage.name,
        stage.span_type,
        context=trace.set_span_in_context(NonRecordingSpan(parent)),
        **stage.attributes,
        **copied,
    )
    return _Container(span, stage.span_type)


def fail_running_container(error: str) -> bool:
    """End the running check's container as failed with ``error``, when it ends.

    Writes ``error`` and an ERROR status on the container the running check or
    action is in, also when an action in a later node acts on a check saved
    there, as long as this process still holds it open. ``False`` when it
    doesn't, or when the container is one continued from before a pause (see
    ``continue_guardrail_container``), which this process doesn't record: the
    runtime that continued it writes its error.
    """
    running = _current_container.get()
    if running is None:
        return False
    span_id = running.get_span_context().span_id
    with _state.lock:
        candidates = [
            *_state.containers.values(),
            *(c for waiting in _state.deferred.values() for c in waiting),
        ]
        container = next(
            (
                c
                for c in candidates
                if c.span.get_span_context().span_id == span_id and not c.ended
            ),
            None,
        )
    if container is None or not container.span.is_recording():
        return False
    container.span.set_attribute("error", error)
    container.span.set_status(StatusCode.ERROR, error)
    container.error_written = True
    return True


def _move_inside(container: _Container, model: ReadableSpan) -> bool:
    """Make ``model`` the open container's parent. ``False`` if it can't be moved.

    The parent is read when a span is exported. The container was not uploaded
    when it started (see ``is_exported``), so it only ever shows in its place.
    """
    span = container.span
    if not isinstance(span, ReadableSpan) or model.context is None:
        return False
    span._parent = model.context
    container.awaits_model = False
    return True


class GuardrailStageCloser(SpanProcessor):
    """End a container when a non-guardrail sibling starts or its parent ends.

    A container that waits for the model moves inside the model span instead.
    """

    def __init__(self, trace_manager: Any = None) -> None:
        self.trace_manager = trace_manager

    def on_start(
        self, span: ReadableSpan, parent_context: otel_context.Context | None = None
    ) -> None:
        if not _state.containers or span.parent is None:
            return
        if span.kind is SpanKind.CLIENT:
            return
        with _state.lock:
            container = _state.containers.get(span.parent.span_id)
            # A guardrail node of the same stage joins the container; anything
            # else starting beside it ends the stage.
            if container is None or container.span_type in (
                _state.guardrail_nodes.get(span.name),
                _state.stage_nodes.get(span.name),
            ):
                return
            if container.awaits_model:
                if span.name.endswith(_BEFORE_MODEL_NODE_SUFFIX):
                    return  # another middleware's node before the same model call
                if span.name == _MODEL_NODE and _move_inside(container, span):
                    # Open until the model runs: checks inside the node join it.
                    del _state.containers[span.parent.span_id]
                    _state.containers[span.context.span_id] = container
                    return
            del _state.containers[span.parent.span_id]
        container.end(span.start_time)

    def on_end(self, span: ReadableSpan) -> None:
        if span.context is not None and _state.deferred:
            _end_deferred(span.context.span_id)
        if not _state.containers or span.context is None:
            return
        with _state.lock:
            container = _state.containers.pop(span.context.span_id, None)
        if container is not None:
            container.end(span.end_time)

    def shutdown(self) -> None:
        """Called when its trace manager shuts down: detach, end what's open."""
        with _state.lock:
            if self is not _state.closer:
                return
            _state.closer = None
            if _state.trace_manager is self.trace_manager:
                _state.trace_manager = None
            still_open = list(_state.containers.values())
            still_open += [
                c
                for waiting in _state.deferred.values()
                for c in waiting
                if c not in still_open
            ]
            _state.containers.clear()
            _state.deferred.clear()
        for container in still_open:
            container.end(None)


def is_exported(span: ReadableSpan) -> bool:
    """Hide guardrail node spans. Decided by name: a span uploads when it starts.

    A span started ``held_until_end`` is held back at its start only.
    """
    if _held_until_end.get():
        return False
    if not _state.enabled or span.name not in _state.guardrail_nodes:
        return True
    if not _can_group_under(span.parent):
        return True  # its checks stay under it, ungrouped
    scope = getattr(span, "instrumentation_scope", None)
    return "openinference" not in (getattr(scope, "name", "") or "")
