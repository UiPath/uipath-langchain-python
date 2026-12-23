"""``agent.json`` custom rules on the shared guardrail middleware.

The rules run locally, at Tool scope only, as on the standard (low-code) path: an
input rule reads the call's arguments, and an output rule reads the arguments
the tool received together with its result.
"""

import asyncio
import logging
import traceback
from collections.abc import Iterator
from typing import Any, cast

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from pydantic import TypeAdapter
from uipath.agent.models.agent import AgentCustomGuardrail, AgentGuardrail
from uipath.core.guardrails import (
    DeterministicGuardrail,
    DeterministicGuardrailsService,
)
from uipath.platform.guardrails import GuardrailScope
from uipath.platform.guardrails.decorators import BlockAction, GuardrailAction

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.guardrails.guardrails_factory import (
    _convert_agent_custom_guardrail_to_deterministic,
)
from uipath_langchain.guardrails.middlewares import _grouping
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)

_FLAG = "FLAG"
_BLOCK = BlockAction(title="Guardrail violation", detail="blocked")


class _Model(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self


class _RuleMiddleware(BuiltInGuardrailMiddlewareMixin):
    """The shared mixin with nothing overridden, for one custom guardrail."""

    def __init__(
        self, guardrail: DeterministicGuardrail, action: GuardrailAction
    ) -> None:
        self._guardrail = guardrail
        self._name = guardrail.name
        self.action = action
        self.scopes = [GuardrailScope.TOOL]
        assert guardrail.selector is not None
        self._tool_names = self._resolve_tool_names(guardrail.selector.match_names)
        self._middleware_instances = self._build_scope_instances("rule")

    def __iter__(self) -> Iterator[Any]:
        return iter(self._middleware_instances)


def _word_rule(source: str, path: str, value: str) -> dict[str, Any]:
    return {
        "$ruleType": "word",
        "fieldSelector": {
            "$selectorType": "specific",
            "fields": [{"path": path, "source": source}],
        },
        "operator": "contains",
        "value": value,
    }


def _custom_guardrail(
    rules: list[dict[str, Any]], tools: list[BaseTool]
) -> DeterministicGuardrail:
    adapter: TypeAdapter[Any] = TypeAdapter(cast(Any, AgentGuardrail))
    guardrail = adapter.validate_python(
        {
            "$guardrailType": "custom",
            "id": "id-rule",
            "name": "rule",
            "description": "rule",
            "enabledForEvals": True,
            "selector": {"scopes": ["Tool"], "matchNames": ["lookup"]},
            "action": {"$actionType": "block", "reason": "matched"},
            "rules": rules,
        }
    )
    assert isinstance(guardrail, AgentCustomGuardrail)
    return _convert_agent_custom_guardrail_to_deterministic(guardrail, tools)


def _lookup_tool(calls: list[str]) -> BaseTool:
    def lookup(query: str) -> str:
        calls.append(query)
        return f"result for {query}"

    return StructuredTool.from_function(
        func=lookup, name="lookup", description="Look something up."
    )


def _lookups(*queries: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "lookup", "args": {"query": query}, "id": f"l{index}"}
            for index, query in enumerate(queries)
        ],
    )


def _run(
    rules: list[dict[str, Any]],
    script: list[AIMessage],
    calls: list[str],
    action: GuardrailAction = _BLOCK,
) -> dict[str, Any]:
    tool = _lookup_tool(calls)
    middleware = _RuleMiddleware(_custom_guardrail(rules, [tool]), action)
    model = _Model(messages=iter([*script, AIMessage(content="done")]))
    graph = create_agent(model=model, tools=[tool], middleware=[*middleware])
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "hi"}]}))


@pytest.fixture(autouse=True)
def service_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Calls to the guardrail service, which custom rules must never make."""
    calls: list[str] = []

    def no_service(self: BuiltInGuardrailMiddlewareMixin) -> Any:
        calls.append(self._name)
        raise AssertionError("custom rules called the guardrail service")

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_get_uipath", no_service)
    return calls


def _assert_blocked(exc: pytest.ExceptionInfo[AgentRuntimeError]) -> None:
    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )


def test_input_rule_blocks_the_call_before_the_tool_runs(
    service_calls: list[str],
) -> None:
    rules = [_word_rule("input", "query", _FLAG)]
    script = [_lookups(f"x {_FLAG}")]
    calls: list[str] = []
    with pytest.raises(AgentRuntimeError) as exc:
        _run(rules, script, calls)

    _assert_blocked(exc)
    assert calls == []
    assert service_calls == []


def test_output_rule_blocks_after_the_tool_ran() -> None:
    rules = [_word_rule("output", "output", "result for")]
    script = [_lookups("a")]
    calls: list[str] = []
    with pytest.raises(AgentRuntimeError) as exc:
        _run(rules, script, calls)

    _assert_blocked(exc)
    assert calls == ["a"]


def test_a_rule_on_arguments_and_output_reads_both_after_the_tool_ran() -> None:
    rules = [
        _word_rule("input", "query", _FLAG),
        _word_rule("output", "output", "result for"),
    ]
    script = [_lookups(f"x {_FLAG}")]
    calls: list[str] = []
    with pytest.raises(AgentRuntimeError) as exc:
        _run(rules, script, calls)

    _assert_blocked(exc)
    assert calls == [f"x {_FLAG}"]


def test_a_rule_on_arguments_and_output_passes_when_the_arguments_do_not_match(
    service_calls: list[str],
) -> None:
    rules = [
        _word_rule("input", "query", _FLAG),
        _word_rule("output", "output", "result for"),
    ]
    calls: list[str] = []
    result = _run(rules, [_lookups("weather")], calls)

    assert calls == ["weather"]
    assert result["messages"][-1].content == "done"
    assert service_calls == []


def test_parallel_calls_each_read_their_own_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    original = DeterministicGuardrailsService.evaluate_post_deterministic_guardrail

    def record(
        self: Any,
        input_data: dict[str, Any],
        output_data: dict[str, Any],
        guardrail: Any,
    ) -> Any:
        seen.append((input_data, output_data))
        return original(
            self, input_data=input_data, output_data=output_data, guardrail=guardrail
        )

    monkeypatch.setattr(
        DeterministicGuardrailsService, "evaluate_post_deterministic_guardrail", record
    )
    rules = [
        _word_rule("input", "query", "never"),
        _word_rule("output", "output", "never"),
    ]
    _run(rules, [_lookups("a", "b")], [])

    assert sorted(seen, key=lambda pair: pair[0]["query"]) == [
        ({"query": "a"}, {"output": "result for a"}),
        ({"query": "b"}, {"output": "result for b"}),
    ]


@pytest.fixture
def recorded_spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    monkeypatch.setattr(_grouping, "_state", _grouping._GroupingState())
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    yield exporter
    provider.shutdown()


def test_the_evaluation_span_names_a_custom_guardrail(
    recorded_spans: InMemorySpanExporter,
) -> None:
    rules = [_word_rule("input", "query", _FLAG)]
    script = [_lookups(f"x {_FLAG}")]
    with pytest.raises(AgentRuntimeError):
        _run(rules, script, [])

    evaluations = [
        dict(span.attributes or {})
        for span in recorded_spans.get_finished_spans()
        if (span.attributes or {}).get("span_type") == "guardrailEvaluation"
    ]
    assert len(evaluations) == 1
    assert evaluations[0]["guardrailType"] == "custom"
    assert evaluations[0]["validationResult"] == "VALIDATION_FAILED"
    assert evaluations[0]["uipath_governance.guardrail_type"] == "custom"
    assert evaluations[0]["uipath_governance.hook"] == "TOOL_CALL"


def test_a_custom_guardrail_outside_tool_scope_is_rejected() -> None:
    guardrail = _custom_guardrail(
        [_word_rule("input", "query", _FLAG)], [_lookup_tool([])]
    )
    middleware = object.__new__(_RuleMiddleware)
    middleware._guardrail = guardrail
    middleware._name = guardrail.name
    middleware.action = _BLOCK
    middleware.scopes = [GuardrailScope.TOOL, GuardrailScope.LLM]
    middleware._tool_names = ["lookup"]

    with pytest.raises(ValueError, match="Tool scope"):
        middleware._build_scope_instances("rule")


@pytest.mark.parametrize(
    ("method", "rules", "ran"),
    [
        (
            "evaluate_pre_deterministic_guardrail",
            [_word_rule("input", "query", _FLAG)],
            [],
        ),
        (
            "evaluate_post_deterministic_guardrail",
            [_word_rule("output", "output", "result for")],
            ["a"],
        ),
    ],
)
def test_a_rule_engine_error_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    method: str,
    rules: list[dict[str, Any]],
    ran: list[str],
) -> None:
    def broken(self: Any, **kwargs: Any) -> Any:
        raise RuntimeError("engine broke")

    monkeypatch.setattr(DeterministicGuardrailsService, method, broken)
    script = [_lookups("a")]
    calls: list[str] = []
    with caplog.at_level(logging.DEBUG), pytest.raises(AgentRuntimeError) as exc:
        _run(rules, script, calls)

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert "(RuntimeError)" in exc.value.error_info.detail
    assert "engine broke" not in "".join(traceback.format_exception(exc.value))
    assert "engine broke" not in caplog.text
    assert calls == ran


def test_a_rule_engine_error_lists_its_evaluation_at_error(
    monkeypatch: pytest.MonkeyPatch, recorded_spans: InMemorySpanExporter
) -> None:
    def broken(self: Any, **kwargs: Any) -> Any:
        raise RuntimeError("engine broke")

    monkeypatch.setattr(
        DeterministicGuardrailsService, "evaluate_pre_deterministic_guardrail", broken
    )
    with pytest.raises(AgentRuntimeError):
        _run([_word_rule("input", "query", _FLAG)], [_lookups("a")], [])

    [evaluation] = [
        span
        for span in recorded_spans.get_finished_spans()
        if (span.attributes or {}).get("span_type") == "guardrailEvaluation"
    ]
    assert evaluation.status.status_code == StatusCode.ERROR
    assert (evaluation.attributes or {})["verbosityLevel"] == "Error"
