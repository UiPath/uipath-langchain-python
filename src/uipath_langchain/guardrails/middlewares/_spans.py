"""Spans for one guardrail check: the rule evaluation and the action taken on a
violation. ``_grouping`` puts them in their stage's container."""

import copy
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from langgraph.errors import GraphBubbleUp
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import Tracer
from opentelemetry.sdk.trace.id_generator import IdGenerator
from opentelemetry.trace import Span, StatusCode
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.guardrails.decorators import (
    LoggingSeverityLevel,
)
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException
from uipath.tracing import VerbosityLevel

from .._configured_reason import ConfiguredReason
from ._enforcement import EnforcementContext, action_type
from ._span_name import SpanType

VERBOSITY_LEVEL = "verbosityLevel"

_VERBOSITY_RANK: dict[str, int] = {
    VerbosityLevel.TRACE: 1,
    VerbosityLevel.WARNING: 2,
    VerbosityLevel.ERROR: 3,
}


def check_verbosity(result: GuardrailValidationResult) -> VerbosityLevel:
    """The level a check with ``result`` is listed at: a pass only at Trace."""
    if result.result == GuardrailValidationResultType.PASSED:
        return VerbosityLevel.TRACE
    failed = result.result == GuardrailValidationResultType.VALIDATION_FAILED
    if failed and not result.error_type:
        return VerbosityLevel.WARNING
    return VerbosityLevel.ERROR


def raise_verbosity(span: Span, level: VerbosityLevel) -> None:
    """List ``span`` at ``level``, unless it is already listed at a higher one."""
    if not span.is_recording():
        return
    current = (getattr(span, "attributes", None) or {}).get(VERBOSITY_LEVEL)
    if _VERBOSITY_RANK.get(str(current), 0) < _VERBOSITY_RANK[level]:
        span.set_attribute(VERBOSITY_LEVEL, level.value)


def new_span(
    name: str,
    span_type: str,
    context: otel_context.Context | None = None,
    **attributes: Any,
) -> Span:
    """Start a span under the deepest active span, as ``@traced`` does."""
    return _start_span(name, span_type, attributes, context)


def _start_span(
    name: str,
    span_type: str,
    attributes: dict[str, Any],
    context: otel_context.Context | None = None,
    start_time: int | None = None,
    span_id: int | None = None,
) -> Span:
    tracer = trace.get_tracer(__name__)
    if span_id is not None:
        tracer = _giving_span_id(tracer, span_id)
    return tracer.start_span(
        name,
        context=context or UiPathSpanUtils.get_parent_context(),
        start_time=start_time,
        attributes={
            "type": span_type,
            "span_type": span_type,
            "uipath.custom_instrumentation": True,
            **{key: value for key, value in attributes.items() if value is not None},
        },
    )


class _SpanId(IdGenerator):
    """Gives every span ``span_id``; trace ids come from ``ids``."""

    def __init__(self, span_id: int, ids: IdGenerator) -> None:
        self._span_id = span_id
        self._ids = ids

    def generate_span_id(self) -> int:
        return self._span_id

    def generate_trace_id(self) -> int:
        return self._ids.generate_trace_id()


def _giving_span_id(tracer: trace.Tracer, span_id: int) -> trace.Tracer:
    """``tracer``, starting its spans with ``span_id``: SDK tracers only.

    Spans and processors go on as usual, so a span written by two processes,
    one when the run pauses and one when it resumes, is one span.
    """
    if not isinstance(tracer, Tracer):
        return tracer
    fixed = copy.copy(tracer)
    fixed.id_generator = _SpanId(span_id, tracer.id_generator)
    return fixed


@contextmanager
def _active(span: Span) -> Generator[Span]:
    """Make ``span`` current and end it: OK, or ERROR on a failure (not interrupts)."""
    with trace.use_span(
        span, end_on_exit=True, record_exception=False, set_status_on_exception=False
    ):
        try:
            yield span
        except GraphBubbleUp:
            span.set_status(StatusCode.OK)
            raise
        except Exception as exc:
            span.set_status(StatusCode.ERROR, error_text(exc))
            raise
        span.set_status(StatusCode.OK)


def error_text(exc: BaseException) -> str:
    if isinstance(exc, GuardrailBlockException):
        return f"Guardrail violation: {exc.detail}"
    return str(exc)


def span_guid(span: Span) -> str:
    """``span``'s id as a GUID, the form ``guardrailSpanId`` uses."""
    span_id = format(span.get_span_context().span_id, "016x")
    return f"00000000-0000-0000-{span_id[:4]}-{span_id[4:]}"


def _action_reason(action: Any, result: GuardrailValidationResult) -> str | None:
    if isinstance(action, ConfiguredReason):
        return action.configured_reason
    return result.reason or None


def action_name(action: Any) -> str:
    """``BlockAction`` -> ``Block``, also for a subclass of it."""
    known = action_type(action)
    if known is not None:
        return known
    name = type(action).__name__
    return name.removesuffix("Action") or name


def _action_span(
    guardrail_name: str,
    action: Any,
    result: GuardrailValidationResult,
    evaluation_span_id: str | None = None,
    enforcement: EnforcementContext | None = None,
    *,
    context: otel_context.Context | None = None,
    start_time: int | None = None,
    span_id: int | None = None,
) -> Span:
    severity = getattr(action, "severity_level", None)
    enforcement_attributes = enforcement.attributes(result) if enforcement else {}
    return _start_span(
        action_name(action),
        SpanType.GUARDRAIL_ACTION,
        {
            "guardrailName": guardrail_name,
            "action": action_name(action),
            "guardrailSpanId": evaluation_span_id or result.span_id,
            "reason": _action_reason(action, result),
            "severityLevel": (
                severity.name.title()
                if isinstance(severity, LoggingSeverityLevel)
                else None
            ),
            VERBOSITY_LEVEL: check_verbosity(result).value,
            **enforcement_attributes,
        },
        context=context,
        start_time=start_time,
        span_id=span_id,
    )


@contextmanager
def guardrail_action_span(
    guardrail_name: str,
    action: Any,
    result: GuardrailValidationResult,
    evaluation_span_id: str | None = None,
    enforcement: EnforcementContext | None = None,
) -> Generator[Span]:
    """Record the action taken on a failed ``result``."""
    span = _action_span(guardrail_name, action, result, evaluation_span_id, enforcement)
    with _active(span):
        yield span


def current_span_context() -> otel_context.Context:
    """The context a span started now would get its parent from."""
    return UiPathSpanUtils.get_parent_context()


def record_action_span(
    guardrail_name: str,
    action: Any,
    result: GuardrailValidationResult,
    enforcement: EnforcementContext | None,
    error: BaseException | None,
    *,
    context: otel_context.Context | None,
    start_time: int | None,
    span_id: int | None,
) -> None:
    """Record an action that decided in its own node without asking anyone."""
    span = _action_span(
        guardrail_name,
        action,
        result,
        enforcement=enforcement,
        context=context,
        start_time=start_time,
        span_id=span_id,
    )
    if error is None:
        span.set_status(StatusCode.OK)
    else:
        span.set_status(StatusCode.ERROR, error_text(error))
    span.end()


@contextmanager
def guardrail_evaluation_span(
    guardrail_name: str, description: str | None = None
) -> Generator[Span]:
    """Record a rule check that runs in the agent."""
    span = new_span(
        guardrail_name,
        SpanType.GUARDRAIL_EVALUATION,
        guardrailName=guardrail_name,
        guardrailDescription=description,
        guardrailType="custom",
        verbosityLevel=VerbosityLevel.TRACE.value,
    )
    with _active(span):
        try:
            yield span
        except GraphBubbleUp:
            raise
        except Exception:
            raise_verbosity(span, VerbosityLevel.ERROR)
            raise


def set_validation_result(
    span: Span,
    result: GuardrailValidationResult,
    enforcement: EnforcementContext | None = None,
) -> None:
    """Record ``result``'s outcome, and the check's decision, on its evaluation span."""
    span.set_attribute("validationResult", result.result.name)
    raise_verbosity(span, check_verbosity(result))
    if result.reason:
        span.set_attribute("details", [result.reason])
    if enforcement is not None:
        span.set_attributes(enforcement.attributes(result))
