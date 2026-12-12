"""Spans for one guardrail check: the rule evaluation and the action taken on a
violation. ``_grouping`` puts them in their stage's container."""

import ast
import copy
import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

from langgraph.errors import GraphBubbleUp
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import Tracer
from opentelemetry.sdk.trace.id_generator import IdGenerator
from opentelemetry.trace import Span, StatusCode
from uipath.core.guardrails import DeterministicGuardrail, GuardrailValidationResult
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.guardrails.decorators import (
    GuardrailExecutionStage,
    LoggingSeverityLevel,
)
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException
from uipath.runtime.errors import UiPathBaseRuntimeError

from .._configured_reason import ConfiguredReason
from ._enforcement import EnforcementContext, action_type
from ._span_name import SpanType
from ._utils import convert_block_exception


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
def _active(span: Span, formatted_error: bool = False) -> Generator[Span]:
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
            _set_error(span, exc, formatted_error)
            raise
        span.set_status(StatusCode.OK)


def _set_error(span: Span, exc: BaseException, formatted: bool) -> None:
    if formatted:
        text = runtime_error_text(exc)
        span.set_attribute("error", text)
        span.set_status(StatusCode.ERROR, text)
    else:
        span.set_status(StatusCode.ERROR, error_text(exc))


def error_text(exc: BaseException) -> str:
    if isinstance(exc, GuardrailBlockException):
        return f"Guardrail violation: {exc.detail}"
    return str(exc)


def runtime_error_text(exc: BaseException) -> str:
    """``exc`` as the run's error reads: title, details and code.

    A block reads as the runtime error it becomes. Any other exception that is
    not a runtime error keeps ``error_text``.
    """
    error = (
        convert_block_exception(exc)
        if isinstance(exc, GuardrailBlockException)
        else exc
    )
    if not isinstance(error, UiPathBaseRuntimeError):
        return error_text(exc)
    info = error.error_info
    return f"{info.title}\nDetails:\n{info.detail}\nCode: {info.code}\n"


def span_guid(span: Span) -> str:
    """``span``'s id as a GUID, the form ``guardrailSpanId`` uses."""
    span_id = format(span.get_span_context().span_id, "016x")
    return f"00000000-0000-0000-{span_id[:4]}-{span_id[4:]}"


def _action_reason(
    action: Any, result: GuardrailValidationResult, show_reason: bool = True
) -> str | None:
    if not show_reason and action_type(action) == "Filter":
        return None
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
    show_reason: bool = True,
    extra: Mapping[str, Any] | None = None,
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
            "reason": _action_reason(action, result, show_reason),
            "severityLevel": (
                severity.name.title()
                if isinstance(severity, LoggingSeverityLevel)
                else None
            ),
            **enforcement_attributes,
            **(extra or {}),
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
    *,
    show_reason: bool = True,
    formatted_error: bool = False,
) -> Generator[Span]:
    """Record the action taken on a failed ``result``.

    ``show_reason`` off leaves a Filter's span without ``reason``;
    ``formatted_error`` writes a Block's error as ``runtime_error_text``.
    """
    span = _action_span(
        guardrail_name,
        action,
        result,
        evaluation_span_id,
        enforcement,
        show_reason=show_reason,
    )
    with _active(span, formatted_error and action_type(action) == "Block"):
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
    show_reason: bool = True,
    formatted_error: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Record an action that decided in its own node without asking anyone.

    ``show_reason``, ``formatted_error``: as for ``guardrail_action_span``;
    ``extra`` adds attributes, such as a Filter's ``filter_attributes``.
    """
    span = _action_span(
        guardrail_name,
        action,
        result,
        enforcement=enforcement,
        context=context,
        start_time=start_time,
        span_id=span_id,
        show_reason=show_reason,
        extra=extra,
    )
    if error is None:
        span.set_status(StatusCode.OK)
    else:
        _set_error(span, error, formatted_error and action_type(action) == "Block")
    span.end()


def json_text(value: Any) -> str:
    """``value`` as JSON text; a string holding a Python literal is read first."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return value
        return json.dumps(parsed) if isinstance(parsed, (dict, list)) else value
    return str(value)


def filter_attributes(
    action: Any,
    stage: GuardrailExecutionStage | None,
    edited: str | dict[str, Any] | None,
) -> dict[str, Any]:
    """A Filter span's ``excludedFields``, ``updatedInput`` and ``updatedOutput``.

    An action that has a ``filter_details(edited)`` method gives them as
    ``excluded_fields``, ``updated_input`` and ``updated_output``; otherwise they
    are the paths of its ``fields`` and its edit, as the input before the tool
    runs and as the output after. Each is written only when it is not empty.
    """
    details = getattr(action, "filter_details", None)
    if callable(details):
        given = details(edited)
        provided: Mapping[str, Any] = given if isinstance(given, Mapping) else {}
        excluded = provided.get("excluded_fields")
        updated_input = provided.get("updated_input")
        updated_output = provided.get("updated_output")
    else:
        excluded = [
            path
            for field in getattr(action, "fields", None) or []
            if (path := getattr(field, "path", None))
        ]
        before = stage == GuardrailExecutionStage.PRE
        updated_input = edited if before else None
        updated_output = None if before else edited
    attributes: dict[str, Any] = {}
    if excluded:
        attributes["excludedFields"] = json_text(list(excluded))
    if updated_input:
        attributes["updatedInput"] = json_text(updated_input)
    if updated_output:
        attributes["updatedOutput"] = json_text(updated_output)
    return attributes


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


def set_rule_check_result(
    span: Span,
    result: GuardrailValidationResult,
    enforcement: EnforcementContext,
    guardrail: DeterministicGuardrail,
    payload: Mapping[str, Any],
) -> None:
    """Record a custom rule check as low-code agents do.

    ``validationResult`` is the failure text, ``details`` the rule descriptions
    and ``payload`` the data checked: ``input`` and ``output``, without the
    missing ones, and only the one there is when one is missing.
    """
    text = failure_text(result)
    if text:
        span.set_attribute("validationResult", text)
    span.set_attribute(
        "details",
        json.dumps(
            [
                description
                for rule in guardrail.rules
                if (description := getattr(rule, "rule_description", None))
            ]
        ),
    )
    present = {key: value for key, value in payload.items() if value is not None}
    if present:
        checked = next(iter(present.values())) if len(present) == 1 else present
        span.set_attribute("payload", json_text(checked))
    span.set_attributes(enforcement.attributes(result))


def failure_text(result: GuardrailValidationResult) -> str | None:
    """The result's reason; for a check that could not run, it says so."""
    if result.error_type is None:
        return result.reason or None
    return (
        f"Guardrail could not be evaluated ({result.error_type.value}): {result.reason}"
    )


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
