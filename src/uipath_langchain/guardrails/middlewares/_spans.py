"""Spans for one guardrail check: the rule evaluation and the action taken on a
violation. ``_grouping`` puts them in their stage's container."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from langgraph.errors import GraphBubbleUp
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Span, StatusCode
from uipath.core.guardrails import GuardrailValidationResult
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.guardrails.decorators import (
    LoggingSeverityLevel,
)
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException

from ._enforcement import EnforcementContext
from ._span_name import SpanType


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
) -> Span:
    return trace.get_tracer(__name__).start_span(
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


def action_name(action: Any) -> str:
    """``BlockAction`` -> ``Block``."""
    name = type(action).__name__
    return name.removesuffix("Action") or name


def _action_span(
    guardrail_name: str,
    action: Any,
    result: GuardrailValidationResult,
    evaluation_span_id: str | None = None,
    enforcement: EnforcementContext | None = None,
    start_time: int | None = None,
    context: otel_context.Context | None = None,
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
            "reason": result.reason or None,
            "severityLevel": (
                severity.name.title()
                if isinstance(severity, LoggingSeverityLevel)
                else None
            ),
            **enforcement_attributes,
        },
        context=context,
        start_time=start_time,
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


def record_guardrail_action_span(
    guardrail_name: str,
    action: Any,
    result: GuardrailValidationResult,
    enforcement: EnforcementContext | None,
    start_time: int | None,
    error: BaseException | None = None,
    *,
    context: otel_context.Context | None = None,
    end_time: int | None = None,
) -> None:
    """Record an action that ran in its own node, once it has decided.

    ``context`` is where the span goes: the container its check ran in, when the
    check saved it. ``end_time`` is when the deciding node's pass ended, for a
    node that reviews several items.
    """
    span = _action_span(
        guardrail_name,
        action,
        result,
        enforcement=enforcement,
        start_time=start_time,
        context=context,
    )
    if error is None:
        span.set_status(StatusCode.OK)
    else:
        span.set_status(StatusCode.ERROR, error_text(error))
    span.end(end_time=end_time)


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
    )
    with _active(span):
        yield span


def set_validation_result(
    span: Span,
    result: GuardrailValidationResult,
    enforcement: EnforcementContext | None = None,
) -> None:
    """Record ``result``'s outcome, and the check's decision, on its evaluation span."""
    span.set_attribute("validationResult", result.result.name)
    if result.reason:
        span.set_attribute("details", [result.reason])
    if enforcement is not None:
        span.set_attributes(enforcement.attributes(result))
