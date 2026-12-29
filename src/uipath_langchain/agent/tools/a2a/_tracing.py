"""The tool call span of the agents that a tool calls over A2A."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from langchain_core.messages import ToolCall
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp
from opentelemetry import trace as otel_trace
from uipath.core.tracing.span_utils import UiPathSpanUtils


@contextmanager
def trace_tool_call(tool: BaseTool, call: ToolCall) -> Iterator[Callable[[str], None]]:
    """Record a call that a tool wrapper answers without running the tool.

    LangChain reports a tool call when the tool runs. The A2A wrappers send the
    message themselves, so without this span the call is missing from the trace and
    evaluators do not see it.

    Args:
        tool: The tool the model calls.
        call: The call of the model.

    Yields:
        A function that records the result of the call.
    """
    with otel_trace.get_tracer(__name__).start_as_current_span(
        f"Tool call - {tool.name}",
        context=UiPathSpanUtils.get_parent_context(),
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        for key in ("openinference.span.kind", "type", "span_type"):
            span.set_attribute(key, "toolCall")
        span.set_attribute("uipath.custom_instrumentation", True)
        span.set_attribute("tool_type", "a2a")
        span.set_attribute("call_id", call["id"] or "")
        span.set_attribute("input", json.dumps(call["args"]))

        def record_result(result: str) -> None:
            span.set_attribute("output", result)

        try:
            yield record_result
        except GraphBubbleUp:
            # The run suspends and makes this call again when it resumes. Evaluators
            # count the spans that name a tool, so only the last one names it.
            span.set_attribute("task_state", "suspended")
            raise
        except Exception as e:
            span.record_exception(e)
            span.set_status(otel_trace.StatusCode.ERROR, str(e))
            _name_tool(span, tool)
            raise
        _name_tool(span, tool)


def _name_tool(span: otel_trace.Span, tool: BaseTool) -> None:
    span.set_attribute("tool.name", tool.name)
    if tool_id := (tool.metadata or {}).get("tool_id"):
        span.set_attribute("tool.id", tool_id)
