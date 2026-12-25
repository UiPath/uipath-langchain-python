"""``agent.json`` guardrails on an advanced agent, main agent and subagent."""

import asyncio
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import httpx
import pytest
from deepagents.backends import FilesystemBackend
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langchain_core.tools import BaseTool, StructuredTool
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import BaseModel, TypeAdapter
from uipath.agent.models.agent import (
    AgentBuiltInValidatorGuardrail,
    AgentCustomGuardrail,
    AgentGuardrail,
)
from uipath.core.guardrails import (
    DeterministicGuardrailsService,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.core.guardrails.guardrails import FieldReference, FieldSource
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import GuardrailScope
from uipath.platform.guardrails.decorators import GuardrailExecutionStage

from uipath_langchain.agent.advanced import (
    build_advanced_agent_guardrails,
    create_advanced_agent,
    create_advanced_agent_graph,
)
from uipath_langchain.agent.advanced.guardrails._block import AgentJsonBlockAction
from uipath_langchain.agent.advanced.guardrails._builder import (
    _convert_action,
    _NotInForks,
)
from uipath_langchain.agent.advanced.guardrails._filter import FilterAction
from uipath_langchain.agent.advanced.job_attachments_middleware import (
    JOB_ATTACHMENTS_STATE_KEY,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.tools.internal_tools.schema_utils import (
    JOB_ATTACHMENT_DEFINITION,
)
from uipath_langchain.guardrails._action_context import GuardrailActionContext
from uipath_langchain.guardrails.middlewares import _grouping
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.middlewares._enforcement import action_type
from uipath_langchain.guardrails.middlewares._spans import action_name

from ..attachments.fake_orchestrator import patch_orchestrator
from ..attachments.fake_uploads import FakeUploads, encoded, patch_uploads, png
from .test_job_attachments_middleware import CHILD_ID, _producer, _reader

_FLAG = "FLAG"


class _Model(GenericFakeChatModel):
    model_name: str = "test-model"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self


def _guardrail(
    name: str,
    scopes: list[str],
    action: dict[str, Any],
    *,
    match_names: list[str] | None = None,
    guardrail_type: str = "builtInValidator",
    validator_type: str = "pii_detection",
    rules: list[dict[str, Any]] | None = None,
    detection_scope: str | None = None,
) -> AgentGuardrail:
    selector: dict[str, Any] = {"scopes": scopes}
    if match_names is not None:
        selector["matchNames"] = match_names
    scoped = (
        [{"$parameterType": "enum", "id": "detectionScope", "value": detection_scope}]
        if detection_scope
        else []
    )
    adapter: TypeAdapter[Any] = TypeAdapter(cast(Any, AgentGuardrail))
    return adapter.validate_python(
        {
            "$guardrailType": guardrail_type,
            "id": f"id-{name}",
            "name": name,
            "description": name,
            "enabledForEvals": True,
            "selector": selector,
            "action": action,
            "validatorType": validator_type,
            "validatorParameters": [
                {"$parameterType": "enum-list", "id": "entities", "value": ["Email"]},
                {
                    "$parameterType": "map-enum",
                    "id": "entityThresholds",
                    "value": {"Email": 0.5},
                },
                *scoped,
            ],
            "rules": rules or [],
        }
    )


_BLOCK = {"$actionType": "block", "reason": "PII found"}
_LOG = {"$actionType": "log", "severityLevel": "Warning"}


@pytest.fixture
def evaluated(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Fake guardrail service; records (scope, text) for every evaluation."""
    seen: list[tuple[str, str]] = []

    def fake(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        text = str(input_data)
        scope = enforcement.scope.value if enforcement and enforcement.scope else "?"
        seen.append((scope, text))
        failed = _FLAG in text
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", fake)
    return seen


def _lookup_tool(calls: list[str]) -> BaseTool:
    def lookup(query: str) -> str:
        calls.append(query)
        return f"result for {query}"

    return StructuredTool.from_function(
        func=lookup, name="lookup", description="Look something up."
    )


def _task(description: str, subagent_type: str = "general-purpose") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "args": {
                    "description": description,
                    "subagent_type": subagent_type,
                },
                "id": "t1",
            }
        ],
    )


def _lookup(query: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": query}, "id": "l1"}],
    )


def _run(
    guardrails: list[AgentGuardrail],
    script: list[AIMessage],
    tool: BaseTool,
    user: str = "hi",
    subagents: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    converted = build_advanced_agent_guardrails(guardrails, [tool])
    model = _Model(messages=iter([*script, *[AIMessage(content="done")] * 10]))
    graph = create_advanced_agent(
        model=model,
        tools=[tool],
        middleware=converted.main,
        subagent_middleware=converted.subagents,
        subagents=cast(Any, subagents),
    )
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": user}]}))


def test_subagents_get_llm_and_tool_scope_only() -> None:
    converted = build_advanced_agent_guardrails(
        [
            _guardrail("agent only", ["Agent"], _LOG),
            _guardrail("llm", ["Llm"], _LOG),
            _guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"]),
        ]
    )

    main = sorted(m.name for m in converted.main)
    hooks = [m for m in converted.subagents if not isinstance(m, _NotInForks)]
    stand_ins = [m.name for m in converted.subagents if isinstance(m, _NotInForks)]
    assert len(main) == 4
    assert all(not m.name.startswith("agent_only") for m in hooks)
    assert len(hooks) == 2
    assert sorted(stand_ins) == [n for n in main if n.startswith("agent_only")]


def test_duplicate_names_get_distinct_hooks() -> None:
    converted = build_advanced_agent_guardrails(
        [_guardrail("same", ["Llm"], _LOG), _guardrail("same", ["Llm"], _BLOCK)]
    )

    names = [m.name for m in converted.main]
    assert len(names) == len(set(names)) == 2


def _filter(*fields: tuple[str, str]) -> dict[str, Any]:
    return {
        "$actionType": "filter",
        "fields": [{"path": path, "source": source} for path, source in fields],
    }


def test_block_keeps_its_configured_reason() -> None:
    guardrail = _guardrail("block", ["Agent"], _BLOCK)
    assert isinstance(guardrail, AgentBuiltInValidatorGuardrail)

    action = _convert_action(guardrail)

    assert isinstance(action, AgentJsonBlockAction)
    assert action.configured_reason == "PII found"


def test_filter_converts_to_the_filter_action() -> None:
    guardrail = _guardrail(
        "filter", ["Tool"], _filter(("note", "input")), match_names=["notes"]
    )
    assert isinstance(guardrail, AgentBuiltInValidatorGuardrail)

    action = _convert_action(guardrail)

    assert isinstance(action, FilterAction)
    assert [(f.path, f.source.value) for f in action.fields] == [("note", "input")]


def _notes_tool(received: list[dict[str, Any]], result: str = "saved") -> BaseTool:
    def notes(query: str, note: str = "") -> str:
        received.append({"query": query, "note": note})
        return result

    return StructuredTool.from_function(
        func=notes, name="notes", description="Save a note."
    )


def _notes(query: str, note: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "notes", "args": {"query": query, "note": note}, "id": "n1"}
        ],
    )


def test_filter_removes_input_fields_before_the_tool_runs(
    evaluated: list[tuple[str, str]],
) -> None:
    received: list[dict[str, Any]] = []
    _run(
        [
            _guardrail(
                "filter", ["Tool"], _filter(("note", "input")), match_names=["notes"]
            )
        ],
        [_notes("weather", f"mail {_FLAG}")],
        _notes_tool(received),
    )

    assert received == [{"query": "weather", "note": ""}]


def test_filter_removes_output_fields_after_the_tool_runs(
    evaluated: list[tuple[str, str]],
) -> None:
    received: list[dict[str, Any]] = []
    result = _run(
        [
            _guardrail(
                "filter",
                ["Tool"],
                _filter(("note", "input"), ("secret", "output")),
                match_names=["notes"],
            )
        ],
        [_notes("weather", "clean")],
        _notes_tool(received, result=json.dumps({"answer": "sunny", "secret": _FLAG})),
    )

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert json.loads(str(tool_message.content)) == {"answer": "sunny"}
    assert received == [{"query": "weather", "note": "clean"}]


def test_filter_keeps_the_structure_of_an_output_result(
    evaluated: list[tuple[str, str]],
) -> None:
    result = _run(
        [
            _guardrail(
                "filter",
                ["Tool"],
                _filter(("secret", "output")),
                match_names=["notes"],
            )
        ],
        [_notes("weather", "clean")],
        _notes_tool([], result=json.dumps({"output": "safe", "secret": _FLAG})),
    )

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert json.loads(str(tool_message.content)) == {"output": "safe"}


def test_filter_on_a_scope_other_than_tool_ends_the_run(
    evaluated: list[tuple[str, str]],
) -> None:
    guardrails = [_guardrail("filter", ["Llm"], _filter(("note", "input")))]
    tool = _lookup_tool([])
    with pytest.raises(AgentRuntimeError) as raised:
        _run(guardrails, [], tool, user=f"mail {_FLAG}")

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )


def test_evals_drop_guardrails_disabled_for_evals() -> None:
    guardrail = _guardrail("llm", ["Llm"], _LOG)
    assert isinstance(guardrail, AgentBuiltInValidatorGuardrail)
    guardrail.enabled_for_evals = False

    assert build_advanced_agent_guardrails([guardrail], for_evals=True).main == []
    assert build_advanced_agent_guardrails([guardrail]).main != []


def test_clean_run_checks_main_and_subagent(evaluated: list[tuple[str, str]]) -> None:
    calls: list[str] = []
    result = _run(
        [
            _guardrail("agent", ["Agent"], _BLOCK),
            _guardrail("llm", ["Llm"], _LOG),
            _guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"]),
        ],
        [_task("brief for the subagent"), _lookup("weather")],
        _lookup_tool(calls),
    )

    assert result["messages"][-1].content == "done"
    assert calls == ["weather"]
    scopes = {scope for scope, _ in evaluated}
    assert scopes == {"Agent", "Llm", "Tool"}
    assert any(s == "Llm" and "brief for the subagent" in t for s, t in evaluated)


def test_agent_pre_block_stops_before_the_model(
    evaluated: list[tuple[str, str]],
) -> None:
    guardrails = [_guardrail("agent", ["Agent"], _BLOCK)]
    tool = _lookup_tool([])
    with pytest.raises(AgentRuntimeError) as exc:
        _run(guardrails, [], tool, user=f"my email is {_FLAG}")

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert [s for s, _ in evaluated] == ["Agent"]


def test_tool_block_inside_subagent_ends_the_run(
    evaluated: list[tuple[str, str]],
) -> None:
    calls: list[str] = []
    guardrails = [_guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"])]
    script = [_task("look it up"), _lookup(f"mail {_FLAG}")]
    tool = _lookup_tool(calls)
    with pytest.raises(AgentRuntimeError) as exc:
        _run(guardrails, script, tool)

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert calls == []


_FORK = [{"name": "forked", "description": "forks", "mode": "fork"}]


def test_agent_scope_does_not_check_a_forks_answer(
    evaluated: list[tuple[str, str]],
) -> None:
    script = [_task("brief", "forked"), AIMessage(content=f"fork found {_FLAG}")]

    result = _run(
        [_guardrail("agent", ["Agent"], _BLOCK)],
        script,
        _lookup_tool([]),
        subagents=_FORK,
    )

    assert result["messages"][-1].content == "done"
    agent = [text for scope, text in evaluated if scope == "Agent"]
    assert len(agent) == 2  # the main agent's input and its answer
    assert all("fork found" not in text for text in agent)


def test_agent_scope_still_checks_the_main_agents_answer_after_a_fork(
    evaluated: list[tuple[str, str]],
) -> None:
    script = [
        _task("brief", "forked"),
        AIMessage(content="clean"),
        AIMessage(content=f"main says {_FLAG}"),
    ]

    with pytest.raises(AgentRuntimeError):
        _run(
            [_guardrail("agent", ["Agent"], _BLOCK)],
            script,
            _lookup_tool([]),
            subagents=_FORK,
        )

    assert ("Agent", f"main says {_FLAG}") in evaluated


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


@pytest.mark.parametrize(
    ("validator_type", "stage"),
    [
        ("prompt_injection", "pre"),
        ("user_prompt_attacks", "pre"),
        ("intellectual_property", "post"),
        ("harmful_content", "pre_and_post"),
        ("llm_as_judge", "pre_and_post"),
    ],
)
def test_validator_runs_at_the_standard_stages(validator_type: str, stage: str) -> None:
    converted = build_advanced_agent_guardrails(
        [_guardrail("g", ["Llm"], _LOG, validator_type=validator_type)]
    )

    assert [m.name for m in converted.main] == [f"g_0_{stage}_wrap_model_call"]
    assert [m.name for m in converted.subagents] == [f"g_0_{stage}_wrap_model_call"]


def test_intellectual_property_checks_only_the_agent_output() -> None:
    converted = build_advanced_agent_guardrails(
        [_guardrail("ip", ["Agent"], _LOG, validator_type="intellectual_property")]
    )

    assert [m.name for m in converted.main] == ["ip_0_after_agent"]


def test_custom_guardrail_runs_on_tools_only() -> None:
    converted = build_advanced_agent_guardrails(
        [
            _guardrail(
                "rule",
                ["Tool"],
                _BLOCK,
                match_names=["lookup"],
                guardrail_type="custom",
                rules=[_word_rule("input", "query", _FLAG)],
            )
        ],
        [_lookup_tool([])],
    )

    assert [m.name for m in converted.main] == ["rule_0_wrap_tool_call"]
    assert [m.name for m in converted.subagents] == ["rule_0_wrap_tool_call"]


@pytest.mark.parametrize("scope", ["Llm", "Agent"])
def test_custom_guardrail_with_another_scope_fails_startup(scope: str) -> None:
    guardrail = _guardrail(
        "rule",
        ["Tool", scope],
        _BLOCK,
        match_names=["lookup"],
        guardrail_type="custom",
        rules=[_word_rule("input", "query", _FLAG)],
    )
    tools = [_lookup_tool([])]
    with pytest.raises(AgentStartupError) as raised:
        build_advanced_agent_guardrails([guardrail], tools)
    assert raised.value.error_info.code.endswith("INVALID_GUARDRAIL_CONFIG")


def test_an_invalid_guardrail_left_out_of_evals_does_not_fail_an_evaluation() -> None:
    guardrail = _guardrail(
        "rule",
        ["Tool", "Llm"],
        _BLOCK,
        match_names=["lookup"],
        guardrail_type="custom",
        rules=[_word_rule("input", "query", _FLAG)],
    )
    assert isinstance(guardrail, AgentCustomGuardrail)
    guardrail.enabled_for_evals = False

    converted = build_advanced_agent_guardrails(
        [guardrail], [_lookup_tool([])], for_evals=True
    )

    assert converted.main == []


def test_custom_input_rule_blocks_the_subagent_tool_call() -> None:
    calls: list[str] = []
    guardrail = _guardrail(
        "rule",
        ["Tool"],
        _BLOCK,
        match_names=["lookup"],
        guardrail_type="custom",
        rules=[_word_rule("input", "query", _FLAG)],
    )
    script = [_task("look it up"), _lookup(f"x {_FLAG}")]
    tool = _lookup_tool(calls)
    with pytest.raises(AgentRuntimeError) as exc:
        _run([guardrail], script, tool)

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert calls == []


def test_custom_output_rule_blocks_after_the_tool_ran() -> None:
    calls: list[str] = []
    guardrail = _guardrail(
        "rule",
        ["Tool"],
        _BLOCK,
        match_names=["lookup"],
        guardrail_type="custom",
        rules=[_word_rule("output", "output", "result for")],
    )
    script = [_task("look it up"), _lookup("weather")]
    tool = _lookup_tool(calls)
    with pytest.raises(AgentRuntimeError):
        _run([guardrail], script, tool)

    assert calls == ["weather"]


def test_custom_post_rule_sees_the_filtered_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    original = DeterministicGuardrailsService.evaluate_post_deterministic_guardrail

    def record(self: Any, input_data: dict[str, Any], **kwargs: Any) -> Any:
        seen.append(input_data)
        return original(self, input_data=input_data, **kwargs)

    monkeypatch.setattr(
        DeterministicGuardrailsService, "evaluate_post_deterministic_guardrail", record
    )
    received: list[dict[str, Any]] = []
    guardrail = _guardrail(
        "rule",
        ["Tool"],
        _filter(("note", "input")),
        match_names=["notes"],
        guardrail_type="custom",
        rules=[_word_rule("input", "note", _FLAG)],
    )

    _run([guardrail], [_notes("weather", f"mail {_FLAG}")], _notes_tool(received))

    assert received == [{"query": "weather", "note": ""}]
    assert seen
    assert all("note" not in args for args in seen)


def test_custom_rule_that_does_not_match_lets_the_run_finish() -> None:
    calls: list[str] = []
    result = _run(
        [
            _guardrail(
                "rule",
                ["Tool"],
                _BLOCK,
                match_names=["lookup"],
                guardrail_type="custom",
                rules=[_word_rule("input", "query", _FLAG)],
            )
        ],
        [_task("look it up"), _lookup("weather")],
        _lookup_tool(calls),
    )

    assert calls == ["weather"]
    assert result["messages"][-1].content == "done"


def _pi(action: dict[str, Any] = _BLOCK) -> AgentGuardrail:
    return _guardrail("pi", ["Llm"], action, validator_type="prompt_injection")


def test_prompt_injection_checks_the_user_message_once(
    evaluated: list[tuple[str, str]],
) -> None:
    _run([_pi()], [_lookup("a"), _lookup("b")], _lookup_tool([]), user="hello")

    assert [t for _, t in evaluated].count(json.dumps({"User prompt": "hello"})) == 1


def test_unknown_guardrail_types_and_actions_are_skipped() -> None:
    unknown_action = _guardrail("odd", ["Llm"], _LOG).model_copy(
        update={"action": object()}
    )

    converted = build_advanced_agent_guardrails([cast(Any, object()), unknown_action])

    assert converted.main == []
    assert converted.subagents == []


def test_tool_scope_without_tool_names_is_skipped() -> None:
    converted = build_advanced_agent_guardrails([_guardrail("pii", ["Tool"], _LOG)])

    assert converted.main == []


@pytest.mark.parametrize(
    ("result", "data"),
    [
        (GuardrailValidationResultType.PASSED, {"note": "x"}),
        (GuardrailValidationResultType.VALIDATION_FAILED, "not a dict"),
    ],
)
def test_filter_leaves_passing_or_non_object_data_alone(
    monkeypatch: pytest.MonkeyPatch, result: GuardrailValidationResultType, data: Any
) -> None:
    monkeypatch.setattr(
        "uipath_langchain.agent.advanced.guardrails._filter.current_action_context",
        lambda: GuardrailActionContext(
            scope=GuardrailScope.TOOL, execution_stage=GuardrailExecutionStage.PRE
        ),
    )
    action = FilterAction(
        fields=[FieldReference(path="note", source=FieldSource.INPUT)]
    )

    assert (
        action.handle_validation_result(
            GuardrailValidationResult(result=result, reason=""), data, "filter"
        )
        is None
    )


def test_filter_leaves_a_text_result_alone(
    evaluated: list[tuple[str, str]],
) -> None:
    guardrail = _guardrail(
        "filter", ["Tool"], _filter(("output", "output")), match_names=["lookup"]
    )
    tool = StructuredTool.from_function(
        func=lambda query: f"text {_FLAG}", name="lookup", description="Text."
    )

    result = _run([guardrail], [_lookup("weather")], tool)

    [message] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert message.content == f"text {_FLAG}"


def _mcp_tool(calls: list[str]) -> BaseTool:
    def search(query: str) -> str:
        calls.append(query)
        return "ok"

    tool = StructuredTool.from_function(
        func=search,
        name="server_search",
        description="Search.",
    )
    tool.metadata = {"display_name": "Search", "tool_type": "mcp"}
    return tool


def test_an_mcp_tool_selected_by_display_name_is_checked(
    evaluated: list[tuple[str, str]],
) -> None:
    calls: list[str] = []
    tool = _mcp_tool(calls)
    guardrail = _guardrail("tool", ["Tool"], _BLOCK, match_names=["Search"])
    call = AIMessage(
        content="",
        tool_calls=[{"name": "server_search", "args": {"query": _FLAG}, "id": "c1"}],
    )

    with pytest.raises(AgentRuntimeError):
        _run([guardrail], [call], tool)

    assert calls == []


def _run_structured(guardrails: list[AgentGuardrail], answer: dict[str, Any]) -> Any:
    converted = build_advanced_agent_guardrails(guardrails)
    final = AIMessage(
        content="",
        tool_calls=[{"name": "answer", "args": answer, "id": "a1"}],
    )
    model = _Model(messages=iter([final]))
    graph = create_advanced_agent(
        model=model,
        middleware=converted.main,
        response_format=ToolStrategy(
            {
                "title": "answer",
                "type": "object",
                "properties": {"reply": {"type": "string"}},
            }
        ),
    )
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "hi"}]}))


def test_llm_checks_read_a_delegation_a_tool_call_and_their_results(
    evaluated: list[tuple[str, str]],
) -> None:
    calls: list[str] = []
    _run(
        [_guardrail("llm", ["Llm"], _LOG)],
        [_task("brief for the subagent"), _lookup("weather")],
        _lookup_tool(calls),
    )

    llm = [text for scope, text in evaluated if scope == "Llm"]
    delegation = {
        "description": "brief for the subagent",
        "subagent_type": "general-purpose",
    }
    assert json.dumps({"task": delegation}) in llm
    assert (
        json.dumps({"User prompt": "brief for the subagent"}) in llm
    )  # the subagent's
    assert json.dumps({"lookup": {"query": "weather"}}) in llm
    assert json.dumps({"lookup": "result for weather"}) in llm
    assert llm.count(json.dumps({"User prompt": "hi"})) == 1  # not read again


def test_llm_output_checks_the_structured_answer(
    evaluated: list[tuple[str, str]],
) -> None:
    _run_structured([_guardrail("llm", ["Llm"], _LOG)], {"reply": f"mail {_FLAG}"})

    assert ("Llm", json.dumps({"answer": {"reply": f"mail {_FLAG}"}})) in evaluated


def test_agent_post_checks_a_structured_answer(
    evaluated: list[tuple[str, str]],
) -> None:
    guardrails = [_guardrail("agent", ["Agent"], _BLOCK)]
    answer = {"reply": f"mail {_FLAG}"}

    with pytest.raises(AgentRuntimeError):
        _run_structured(guardrails, answer)

    assert ("Agent", json.dumps({"reply": f"mail {_FLAG}"})) in evaluated


def test_agent_post_passes_a_clean_structured_answer(
    evaluated: list[tuple[str, str]],
) -> None:
    result = _run_structured(
        [_guardrail("agent", ["Agent"], _BLOCK)], {"reply": "clean"}
    )

    assert result["structured_response"] == {"reply": "clean"}


def test_agent_post_checks_an_empty_structured_answer(
    evaluated: list[tuple[str, str]],
) -> None:
    result = _run_structured([_guardrail("agent", ["Agent"], _BLOCK)], {})

    assert result["structured_response"] == {}
    assert ("Agent", "{}") in evaluated


def test_block_reads_as_on_standard_agents(
    evaluated: list[tuple[str, str]],
) -> None:
    guardrails = [_guardrail("agent", ["Agent"], _BLOCK)]
    tool = _lookup_tool([])
    with pytest.raises(AgentRuntimeError) as exc:
        _run(guardrails, [], tool, user=f"my email is {_FLAG}")

    assert exc.value.error_info.title == "Guardrail violation"
    assert exc.value.error_info.detail == (
        "Execution was blocked by guardrail [agent], with reason: PII found"
    )


def test_log_names_the_scope_and_stage(
    evaluated: list[tuple[str, str]], caplog: pytest.LogCaptureFixture
) -> None:
    guardrails = [_guardrail("agent", ["Agent"], _LOG)]
    with caplog.at_level(logging.WARNING):
        _run(guardrails, [], _lookup_tool([]), user=f"my email is {_FLAG}")

    assert (
        "Guardrail [agent] validation failed for [AGENT] [PRE_EXECUTION] "
        "with the following reason: flagged"
    ) in caplog.messages


def test_log_uses_the_configured_message(
    evaluated: list[tuple[str, str]], caplog: pytest.LogCaptureFixture
) -> None:
    log = {**_LOG, "message": "PII seen"}
    guardrails = [_guardrail("agent", ["Agent"], log)]
    with caplog.at_level(logging.WARNING):
        _run(guardrails, [], _lookup_tool([]), user=f"my email is {_FLAG}")

    assert "PII seen" in caplog.messages


@pytest.fixture
def recorded_spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    monkeypatch.setattr(_grouping, "_state", _grouping._GroupingState())
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    yield exporter
    provider.shutdown()


def test_custom_rule_records_an_evaluation_span(
    recorded_spans: InMemorySpanExporter,
) -> None:
    guardrail = _guardrail(
        "rule",
        ["Tool"],
        _BLOCK,
        match_names=["lookup"],
        guardrail_type="custom",
        rules=[_word_rule("input", "query", _FLAG)],
    )
    script = [_task("look it up"), _lookup(f"x {_FLAG}")]
    tool = _lookup_tool([])
    with pytest.raises(AgentRuntimeError):
        _run([guardrail], script, tool)

    evaluations = [
        dict(span.attributes or {})
        for span in recorded_spans.get_finished_spans()
        if (span.attributes or {}).get("span_type") == "guardrailEvaluation"
    ]
    assert len(evaluations) == 1
    assert evaluations[0]["guardrailName"] == "rule"
    assert evaluations[0]["guardrailType"] == "custom"
    assert evaluations[0]["validationResult"] == "VALIDATION_FAILED"


def test_agent_input_is_not_checked_again_when_the_agent_is_sent_back(
    evaluated: list[tuple[str, str]],
) -> None:
    guardrails = [_guardrail("agent", ["Agent"], _BLOCK)]
    converted = build_advanced_agent_guardrails(guardrails)
    model = _Model(messages=iter([AIMessage(content="done")]))
    graph = create_advanced_agent(model=model, middleware=converted.main)
    retry = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": f"the file is missing {_FLAG}"},
        ]
    }

    asyncio.run(graph.ainvoke(retry))

    assert [s for s, _ in evaluated] == ["Agent"]
    assert "first answer" not in evaluated[0][1]


@pytest.mark.parametrize(
    "action",
    [
        {"$actionType": "block", "reason": "PII found"},
        {"$actionType": "log", "severityLevel": "Warning"},
        {"$actionType": "filter", "fields": []},
        {
            "$actionType": "escalate",
            "app": {"name": "app", "folderName": "Shared", "version": 1},
            "recipient": {"type": "UserEmail", "value": "a@b.com"},
        },
    ],
    ids=lambda a: a["$actionType"],
)
def test_actions_keep_the_standard_action_names(action: dict[str, Any]) -> None:
    guardrail = _guardrail("g", ["Agent"], action)
    assert isinstance(guardrail, AgentBuiltInValidatorGuardrail)

    converted = _convert_action(guardrail)

    expected = action["$actionType"].title()
    assert action_name(converted) == expected
    assert action_type(converted) == expected


_PRE, _POST = GuardrailExecutionStage.PRE, GuardrailExecutionStage.POST
_GUARDRAIL_ERROR = AgentRuntimeError.full_code(
    AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
)


def _no_verdict_at(
    monkeypatch: pytest.MonkeyPatch,
    scope: GuardrailScope,
    stage: GuardrailExecutionStage,
    outcome: Exception | GuardrailValidationResult,
    text: str = "",
) -> list[str]:
    """Fake guardrail service: ``outcome`` for a check at ``scope`` and ``stage``
    whose payload holds ``text``, a pass anywhere else. Returns the payloads hit."""
    hit: list[str] = []

    def fake(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        if (enforcement.scope, enforcement.stage) != (scope, stage) or text not in str(
            input_data
        ):
            return GuardrailValidationResult(
                result=GuardrailValidationResultType.PASSED, reason=""
            )
        hit.append(str(input_data))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_verdict_for", fake)
    return hit


@pytest.mark.parametrize(
    ("scope", "stage", "tool_runs"),
    [
        (GuardrailScope.AGENT, _PRE, 0),
        (GuardrailScope.LLM, _PRE, 0),
        (GuardrailScope.TOOL, _PRE, 0),
        (GuardrailScope.TOOL, _POST, 1),
        (GuardrailScope.LLM, _POST, 0),
        (GuardrailScope.AGENT, _POST, 1),
    ],
    ids=lambda value: getattr(value, "value", value),
)
def test_a_guardrail_service_error_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
    scope: GuardrailScope,
    stage: GuardrailExecutionStage,
    tool_runs: int,
) -> None:
    hit = _no_verdict_at(monkeypatch, scope, stage, RuntimeError("service down"))
    calls: list[str] = []
    guardrails = [
        _guardrail("pii", ["Agent", "Llm", "Tool"], _LOG, match_names=["lookup"])
    ]

    script, tool = [_lookup("weather")], _lookup_tool(calls)

    with pytest.raises(AgentRuntimeError) as exc:
        _run(guardrails, script, tool)

    assert exc.value.error_info.code == _GUARDRAIL_ERROR
    assert "service down" in exc.value.error_info.detail
    assert len(hit) == 1
    assert len(calls) == tool_runs


def test_a_guardrail_service_error_inside_a_subagent_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hit = _no_verdict_at(
        monkeypatch,
        GuardrailScope.LLM,
        _PRE,
        RuntimeError("service down"),
        text="brief for the subagent",
    )
    calls: list[str] = []
    script = [_task("brief for the subagent"), _lookup("weather")]
    guardrails, tool = [_guardrail("pii", ["Llm"], _BLOCK)], _lookup_tool(calls)

    with pytest.raises(AgentRuntimeError) as exc:
        _run(guardrails, script, tool)

    assert exc.value.error_info.code == _GUARDRAIL_ERROR
    assert hit == [json.dumps({"User prompt": "brief for the subagent"})]
    assert calls == []


def test_a_tool_guardrail_service_error_inside_a_subagent_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_verdict_at(monkeypatch, GuardrailScope.TOOL, _PRE, RuntimeError("down"))
    calls: list[str] = []
    guardrails = [_guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"])]
    script = [_task("look it up"), _lookup("weather")]
    tool = _lookup_tool(calls)

    with pytest.raises(AgentRuntimeError) as exc:
        _run(guardrails, script, tool)

    assert exc.value.error_info.code == _GUARDRAIL_ERROR
    assert calls == []


@pytest.mark.parametrize(
    "result_type",
    [
        GuardrailValidationResultType.ENTITLEMENTS_MISSING,
        GuardrailValidationResultType.FEATURE_DISABLED,
    ],
    ids=lambda t: t.value,
)
def test_a_result_without_a_verdict_ends_the_run_as_on_standard_agents(
    monkeypatch: pytest.MonkeyPatch, result_type: GuardrailValidationResultType
) -> None:
    _no_verdict_at(
        monkeypatch,
        GuardrailScope.TOOL,
        _PRE,
        GuardrailValidationResult(result=result_type, reason="not licensed"),
    )
    calls: list[str] = []
    guardrails = [_guardrail("tool", ["Tool"], _LOG, match_names=["lookup"])]

    script, tool = [_lookup("weather")], _lookup_tool(calls)

    with pytest.raises(AgentRuntimeError) as exc:
        _run(guardrails, script, tool)

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert exc.value.error_info.title == "Guardrail validation error"
    assert "not licensed" in exc.value.error_info.detail
    assert calls == []


def test_a_custom_rule_that_cannot_be_evaluated_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(self: Any, **kwargs: Any) -> GuardrailValidationResult:
        raise RuntimeError("rule engine broke")

    monkeypatch.setattr(
        DeterministicGuardrailsService, "evaluate_pre_deterministic_guardrail", broken
    )
    calls: list[str] = []
    guardrail = _guardrail(
        "rule",
        ["Tool"],
        _LOG,
        match_names=["lookup"],
        guardrail_type="custom",
        rules=[_word_rule("input", "query", _FLAG)],
    )

    script, tool = [_lookup("weather")], _lookup_tool(calls)

    with pytest.raises(AgentRuntimeError) as exc:
        _run([guardrail], script, tool)

    assert exc.value.error_info.code == _GUARDRAIL_ERROR
    assert "'rule" in exc.value.error_info.detail
    assert calls == []


_REVIEW = {
    "$actionType": "escalate",
    "app": {"name": "App", "folderName": "Shared", "version": 1},
    "recipient": {"type": "UserEmail", "value": "reviewer@example.com"},
}


def test_a_custom_rule_checks_an_edited_tool_result_with_the_call_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    def pii_service(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        failed = "a@b.com" in str(input_data)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_verdict_for", pii_service)
    calls: list[str] = []

    def lookup(query: str) -> str:
        calls.append(query)
        return "apollo budget is 5M, owner a@b.com"

    tool = StructuredTool.from_function(func=lookup, name="lookup", description="x")
    guardrails = [
        _guardrail("pii", ["Tool"], _REVIEW, match_names=["lookup"]),
        _guardrail(
            "secret_project",
            ["Tool"],
            _REVIEW,
            match_names=["lookup"],
            guardrail_type="custom",
            rules=[
                _word_rule("input", "query", "apollo"),
                _word_rule("output", "output", "budget"),
            ],
        ),
    ]
    model = _Model(messages=iter([_lookup("apollo"), *[AIMessage(content="done")] * 5]))
    graph = create_advanced_agent(
        model=model,
        tools=[tool],
        middleware=build_advanced_agent_guardrails(guardrails, [tool]).main,
    )
    graph.checkpointer = InMemorySaver()
    config: Any = {"configurable": {"thread_id": "custom-recheck"}}

    def pending() -> list[Any]:
        snapshot = graph.get_state(config, subgraphs=True)
        found = {i.id: i for i in snapshot.interrupts}
        for task in snapshot.tasks:
            found.update({i.id: i for i in task.interrupts})
        return list(found.values())

    asyncio.run(
        graph.ainvoke({"messages": [{"role": "user", "content": "hi"}]}, config)
    )
    (first,) = pending()
    assert first.value.data["GuardrailName"] == "pii"
    # The PII reviewer removes the email; the budget for 'apollo' is still there.
    edit = {"ReviewedOutputs": json.dumps({"output": "apollo budget is 5M"})}
    asyncio.run(
        graph.ainvoke(
            Command(resume={first.id: {"action": "Approve", "data": edit}}), config
        )
    )

    (second,) = pending()
    assert second.value.data["GuardrailName"] == "secret_project"
    assert calls == ["apollo"]


def test_an_llm_input_check_sends_a_file_a_lookup_holds_though_the_user_named_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user writes the id of a file the run doesn't hold; the tool call that
    names it holds it by a lookup. The next input check sends it."""
    patch_orchestrator(monkeypatch, existing={CHILD_ID: "rpa.md"})
    sent: list[list[str]] = []

    def fake(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        if enforcement.stage == GuardrailExecutionStage.PRE:
            sent.append([a.id for a in attachments or []])
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED, reason=""
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", fake)
    received: list[dict[str, Any]] = []
    guardrail = _guardrail("pii", ["Llm"], _LOG, detection_scope="Both")
    read = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "read_document",
                "args": {"document": {"ID": CHILD_ID}},
                "id": "r1",
            }
        ],
    )

    result = _run([guardrail], [read], _reader(received), user=f"Read {CHILD_ID}.")

    assert received[0]["FullName"] == "rpa.md"
    assert CHILD_ID in result[JOB_ATTACHMENTS_STATE_KEY]
    assert sent == [[], [CHILD_ID]]


_REVIEWER = [
    {
        "name": "reviewer",
        "description": "reviews",
        "mode": "fork",
        "system_prompt": "Act as a reviewer.",
    }
]


def test_a_forks_first_llm_input_check_reads_only_its_task(
    evaluated: list[tuple[str, str]],
) -> None:
    script = [
        _lookup("q"),
        _task("check the result", "reviewer"),
        AIMessage(content="looks right"),
    ]

    _run(
        [_guardrail("llm", ["Llm"], _LOG)],
        script,
        _lookup_tool([]),
        subagents=_REVIEWER,
    )

    llm = [text for scope, text in evaluated if scope == "Llm"]
    assert json.dumps({"User prompt": "check the result"}) in llm
    assert sum("result for q" in text for text in llm) == 1
    assert all("Act as a reviewer." not in text for text in llm)
    assert all("prior conversation" not in text for text in llm)


_CV_ID = "11111111-1111-1111-1111-111111111111"
_HELD_CV = {_CV_ID: {"ID": _CV_ID, "FullName": "cv.pdf", "MimeType": "application/pdf"}}


def _record_files_sent(
    monkeypatch: pytest.MonkeyPatch, read: Any = None
) -> list[list[str]]:
    """Fake service: records the ids each LLM input check sends; reads them all,
    or none on the calls ``read`` says no to (by call index)."""
    sent: list[list[str]] = []

    def fake(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        ids = [a.id for a in attachments or []]
        if enforcement.stage == GuardrailExecutionStage.PRE:
            sent.append(ids)
        inspected = ids if read is None or read(len(sent) - 1) else []
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED,
            reason="",
            inspected_attachment_ids=inspected,
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", fake)
    return sent


def _run_holding_the_cv(
    script: list[AIMessage],
    tool: BaseTool,
    subagents: list[dict[str, Any]] | None,
    subagent_guardrail: AgentGuardrail | None = None,
) -> dict[str, Any]:
    guardrail = _guardrail("pii", ["Llm"], _LOG, detection_scope="Files")
    converted = build_advanced_agent_guardrails([guardrail], [tool])
    subagent_middleware = (
        build_advanced_agent_guardrails([subagent_guardrail], [tool]).subagents
        if subagent_guardrail is not None
        else converted.subagents
    )
    model = _Model(messages=iter([*script, *[AIMessage(content="done")] * 10]))
    graph = create_advanced_agent(
        model=model,
        tools=[tool],
        middleware=converted.main,
        subagent_middleware=subagent_middleware,
        subagents=cast(Any, subagents),
    )
    return asyncio.run(
        graph.ainvoke(
            {
                "messages": [{"role": "user", "content": "Screen the CV."}],
                JOB_ATTACHMENTS_STATE_KEY: _HELD_CV,
            }
        )
    )


_SUBAGENT_KINDS = pytest.mark.parametrize(
    ("subagent_type", "subagents"),
    [
        ("general-purpose", None),
        (
            "cv-reader",
            [{"name": "cv-reader", "description": "reads", "system_prompt": "Read."}],
        ),
        ("reviewer", _REVIEWER),
    ],
    ids=["general-purpose", "isolated", "fork"],
)


@_SUBAGENT_KINDS
def test_a_subagents_first_llm_input_check_skips_the_files_its_parent_sent(
    monkeypatch: pytest.MonkeyPatch,
    subagent_type: str,
    subagents: list[dict[str, Any]] | None,
) -> None:
    sent = _record_files_sent(monkeypatch)
    script = [_task("read the CV", subagent_type), AIMessage(content="read")]

    _run_holding_the_cv(script, _lookup_tool([]), subagents)

    assert sent == [[_CV_ID], [], []]


@pytest.mark.parametrize(
    ("subagent_type", "subagents"),
    [
        ("general-purpose", None),
        (
            "cv-reader",
            [{"name": "cv-reader", "description": "reads", "system_prompt": "Read."}],
        ),
    ],
    ids=["general-purpose", "isolated"],
)
@pytest.mark.parametrize(
    "subagent_guardrail",
    [
        _guardrail(
            "harmful",
            ["Llm"],
            _LOG,
            validator_type="harmful_content",
            detection_scope="Files",
        ),
        _guardrail("pii-subagent", ["Llm"], _LOG, detection_scope="Files"),
        _guardrail("pii", ["Llm"], _LOG, detection_scope="Both"),
    ],
    ids=["other-validator", "other-name", "other-parameters"],
)
def test_a_subagents_own_guardrail_reads_a_file_its_parent_sent(
    monkeypatch: pytest.MonkeyPatch,
    subagent_type: str,
    subagents: list[dict[str, Any]] | None,
    subagent_guardrail: AgentGuardrail,
) -> None:
    """The caller's record counts only for the same check; a fork runs the parent's."""
    sent = _record_files_sent(monkeypatch)
    script = [_task("read the CV", subagent_type), AIMessage(content="read")]

    _run_holding_the_cv(script, _lookup_tool([]), subagents, subagent_guardrail)

    assert sent == [[_CV_ID], [_CV_ID], []]


@_SUBAGENT_KINDS
def test_a_subagent_sends_a_file_its_parents_check_did_not_read(
    monkeypatch: pytest.MonkeyPatch,
    subagent_type: str,
    subagents: list[dict[str, Any]] | None,
) -> None:
    sent = _record_files_sent(monkeypatch, read=lambda call: call > 0)
    script = [_task("read the CV", subagent_type), AIMessage(content="read")]

    _run_holding_the_cv(script, _lookup_tool([]), subagents)

    assert sent == [[_CV_ID], [_CV_ID], []]


def _read_child() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "read_document",
                "args": {"document": {"ID": CHILD_ID}},
                "id": "r1",
            }
        ],
    )


@_SUBAGENT_KINDS
def test_a_file_a_subagent_reads_itself_is_sent_once_in_the_run(
    monkeypatch: pytest.MonkeyPatch,
    subagent_type: str,
    subagents: list[dict[str, Any]] | None,
) -> None:
    patch_orchestrator(monkeypatch, existing={CHILD_ID: "rpa.md"})
    sent = _record_files_sent(monkeypatch)
    script = [
        _task("read the other file", subagent_type),
        _read_child(),
        AIMessage(content="read"),
    ]

    _run_holding_the_cv(script, _reader([]), subagents)

    assert sent == [[_CV_ID], [], [CHILD_ID], []]


@_SUBAGENT_KINDS
def test_a_file_a_subagent_creates_is_sent_once_in_the_run(
    monkeypatch: pytest.MonkeyPatch,
    subagent_type: str,
    subagents: list[dict[str, Any]] | None,
) -> None:
    patch_orchestrator(monkeypatch, existing={CHILD_ID: "child.md"})
    sent = _record_files_sent(monkeypatch)
    produce = AIMessage(
        content="",
        tool_calls=[{"name": "produce_file", "args": {}, "id": "p1"}],
    )
    script = [
        _task("make the file", subagent_type),
        produce,
        AIMessage(content="made"),
    ]

    result = _run_holding_the_cv(script, _producer(), subagents)

    assert CHILD_ID in result[JOB_ATTACHMENTS_STATE_KEY]
    assert sent == [[_CV_ID], [], [CHILD_ID], []]


@pytest.mark.parametrize(
    ("subagent_type", "subagents"),
    [
        ("general-purpose", None),
        (
            "cv-reader",
            [{"name": "cv-reader", "description": "reads", "system_prompt": "Read."}],
        ),
    ],
    ids=["general-purpose", "isolated"],
)
def test_the_parent_sends_a_file_only_another_check_of_its_subagent_sent(
    monkeypatch: pytest.MonkeyPatch,
    subagent_type: str,
    subagents: list[dict[str, Any]] | None,
) -> None:
    """The subagent's record counts only for the same check."""
    patch_orchestrator(monkeypatch, existing={CHILD_ID: "rpa.md"})
    sent = _record_files_sent(monkeypatch)
    script = [
        _task("read the other file", subagent_type),
        _read_child(),
        AIMessage(content="read"),
    ]
    other = _guardrail("pii-subagent", ["Llm"], _LOG, detection_scope="Files")

    _run_holding_the_cv(script, _reader([]), subagents, other)

    assert sent == [[_CV_ID], [_CV_ID], [CHILD_ID], [CHILD_ID]]


def test_an_llm_input_check_reads_an_image_read_from_the_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads = patch_uploads(monkeypatch)
    sent = _record_files_sent(monkeypatch)
    (tmp_path / "card.png").write_bytes(png("a card"))
    read = AIMessage(
        content="",
        tool_calls=[
            {"name": "read_file", "args": {"file_path": "/card.png"}, "id": "r1"}
        ],
    )
    guardrail = _guardrail("pii", ["Llm"], _BLOCK, detection_scope="Files")
    tool = _lookup_tool([])
    converted = build_advanced_agent_guardrails([guardrail], [tool])
    graph = create_advanced_agent(
        model=_Model(messages=iter([read, AIMessage(content="done")])),
        tools=[tool],
        middleware=converted.main,
        subagent_middleware=converted.subagents,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
    )

    asyncio.run(
        graph.ainvoke({"messages": [{"role": "user", "content": "Read the card."}]})
    )

    assert [content for _, content in uploads.files] == [png("a card")]
    assert sent == [[], uploads.ids]


def _pdf(attachment_id: str) -> bytes:
    return b"%PDF-1.7 " + attachment_id.encode()


def _flag_file(
    monkeypatch: pytest.MonkeyPatch,
    uploads: FakeUploads,
    flagged: bytes,
    rejects: Callable[[Any], bool] = lambda file: False,
) -> list[list[str]]:
    """Fake service: finds a violation in the ``flagged`` bytes, and answers 400 to a
    request with a file it ``rejects``. Returns the ids of each request with files."""
    request = httpx.Request("POST", "https://example.com/validate")
    rejection = EnrichedException(
        httpx.HTTPStatusError(
            "400", request=request, response=httpx.Response(400, request=request)
        )
    )
    sent: list[list[str]] = []

    def send(
        self: Any, uipath: Any, input_data: Any, options: Any, **files: Any
    ) -> GuardrailValidationResult:
        attachments = files.get("attachments") or []
        if attachments:
            sent.append([a.id for a in attachments])
        if any(rejects(a) for a in attachments):
            raise rejection
        uploaded = {
            key: content
            for key, (_, content) in zip(uploads.ids, uploads.files, strict=True)
        }
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if any(uploaded.get(a.id, _pdf(a.id)) == flagged for a in attachments)
            else GuardrailValidationResultType.PASSED,
            reason="",
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_send_for_evaluation", send)
    return sent


def _record_prompts(monkeypatch: pytest.MonkeyPatch) -> list[list[BaseMessage]]:
    """The messages of each model call."""
    prompts: list[list[BaseMessage]] = []
    generate = _Model._generate

    def record(self: _Model, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        prompts.append(messages)
        return generate(self, messages, *args, **kwargs)

    monkeypatch.setattr(_Model, "_generate", record)
    return prompts


def test_a_workspace_image_is_still_checked_when_a_held_file_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads = patch_uploads(monkeypatch)
    sent = _flag_file(
        monkeypatch, uploads, png("a card"), rejects=lambda file: file.id == _CV_ID
    )
    (tmp_path / "card.png").write_bytes(png("a card"))
    read = {"name": "read_file", "args": {"file_path": "/card.png"}, "id": "r1"}
    guardrail = _guardrail("pii", ["Llm"], _BLOCK, detection_scope="Both")
    tool = _lookup_tool([])
    converted = build_advanced_agent_guardrails([guardrail], [tool])
    graph = create_advanced_agent(
        model=_Model(messages=iter([AIMessage(content="", tool_calls=[read])])),
        tools=[tool],
        middleware=converted.main,
        subagent_middleware=converted.subagents,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
    )

    with pytest.raises(AgentRuntimeError) as raised:
        asyncio.run(
            graph.ainvoke(
                {
                    "messages": [{"role": "user", "content": "Read the card."}],
                    JOB_ATTACHMENTS_STATE_KEY: _HELD_CV,
                }
            )
        )

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert sent == [[_CV_ID], [*uploads.ids, _CV_ID], uploads.ids]


_FILE_IDS = [f"{n:x}1111111-1111-1111-1111-111111111111" for n in range(1, 12)]
_FILES_INPUT = create_model(
    {
        "type": "object",
        "properties": {
            "files": {
                "type": "array",
                "items": {"$ref": "#/definitions/job-attachment"},
            }
        },
        "definitions": {"job-attachment": JOB_ATTACHMENT_DEFINITION},
    }
)


class _NoOutput(BaseModel):
    pass


def _reading(*attachment_ids: str) -> AIMessage:
    """The model opens these input files in one turn."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "read_file", "args": {"file_path": f"/{key}_cv.pdf"}, "id": key}
            for key in attachment_ids
        ],
    )


def _run_with_input_files(
    monkeypatch: pytest.MonkeyPatch,
    workspace: Path,
    attachment_ids: list[str],
    script: list[AIMessage],
    tool: BaseTool,
    detection_scope: str = "Files",
) -> None:
    """Run the agent on input files, which it downloads into its workspace."""

    async def download_async(*, key: UUID, destination_path: str) -> None:
        Path(destination_path).write_bytes(_pdf(str(key)))

    client = SimpleNamespace(attachments=SimpleNamespace(download_async=download_async))
    monkeypatch.setattr("uipath_langchain.agent.advanced.utils.UiPath", lambda: client)
    guardrail = _guardrail("pii", ["Llm"], _BLOCK, detection_scope=detection_scope)
    converted = build_advanced_agent_guardrails([guardrail], [tool])
    graph = create_advanced_agent_graph(
        model=_Model(messages=iter([*script, *[AIMessage(content="done")] * 10])),
        tools=[tool],
        system_prompt="Read the files.",
        backend=FilesystemBackend(root_dir=workspace, virtual_mode=True),
        response_format=None,
        input_schema=_FILES_INPUT,
        output_schema=_NoOutput,
        build_user_message=lambda args: "Read the files.",
        middleware=converted.main,
        subagent_middleware=converted.subagents,
    ).compile()
    files = [
        {"ID": key, "FullName": "cv.pdf", "MimeType": "application/pdf"}
        for key in attachment_ids
    ]
    asyncio.run(graph.ainvoke({"files": files}))


def test_an_input_file_read_from_the_workspace_is_not_checked_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads = patch_uploads(monkeypatch)
    sent = _record_files_sent(monkeypatch)
    [key] = ids = _FILE_IDS[:1]

    _run_with_input_files(monkeypatch, tmp_path, ids, [_reading(key)], _lookup_tool([]))

    assert uploads.files == []
    assert sent == [[key]]


def test_six_input_files_read_in_one_turn_do_not_end_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The first check sent five of them; the sixth is checked before it is read."""
    uploads = patch_uploads(monkeypatch)
    sent = _record_files_sent(monkeypatch)
    ids = _FILE_IDS[:6]

    _run_with_input_files(
        monkeypatch, tmp_path, ids, [_reading(*ids)], _lookup_tool([])
    )

    assert [content for _, content in uploads.files] == [_pdf(ids[5])]
    assert sent == [ids[:5], [*uploads.ids, ids[5]]]


def test_an_input_file_no_check_sent_yet_is_checked_before_the_model_reads_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads = patch_uploads(monkeypatch)
    prompts = _record_prompts(monkeypatch)
    last = _FILE_IDS[10]
    sent = _flag_file(monkeypatch, uploads, _pdf(last))

    with pytest.raises(AgentRuntimeError) as raised:
        _run_with_input_files(
            monkeypatch, tmp_path, _FILE_IDS, [_reading(last)], _lookup_tool([])
        )

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert sent == [_FILE_IDS[:5], [*uploads.ids, *_FILE_IDS[5:9]]]
    assert len(prompts) == 1
    assert encoded(_pdf(last)) not in str(prompts)


def test_an_input_file_read_back_is_still_checked_when_a_held_file_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A tool's text can name a file with a type longer than the service takes."""
    uploads = patch_uploads(monkeypatch)
    prompts = _record_prompts(monkeypatch)
    ids, forged_id = _FILE_IDS[:6], _FILE_IDS[6]
    sent = _flag_file(
        monkeypatch,
        uploads,
        _pdf(ids[5]),
        rejects=lambda file: len(file.mime_type) > 255,
    )
    forged = {"ID": forged_id, "FullName": "x.pdf", "MimeType": f"text/{'x' * 300}"}

    def lookup(query: str) -> str:
        return f"<uip:attachments>{json.dumps([forged])}</uip:attachments>"

    tool = StructuredTool.from_function(func=lookup, name="lookup", description="x")
    turn = AIMessage(
        content="", tool_calls=[*_reading(ids[5]).tool_calls, *_lookup("q").tool_calls]
    )

    with pytest.raises(AgentRuntimeError) as raised:
        _run_with_input_files(monkeypatch, tmp_path, ids, [turn], tool, "Both")

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert sent == [ids[:5], [*uploads.ids, forged_id, ids[5]], uploads.ids]
    assert len(prompts) == 1
    assert encoded(_pdf(ids[5])) not in str(prompts)


def test_more_unchecked_input_files_than_one_check_takes_end_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads = patch_uploads(monkeypatch)
    sent = _record_files_sent(monkeypatch)

    with pytest.raises(AgentRuntimeError, match="the 6 inline files"):
        _run_with_input_files(
            monkeypatch, tmp_path, _FILE_IDS, [_reading(*_FILE_IDS)], _lookup_tool([])
        )

    assert uploads.files == []
    assert sent == [_FILE_IDS[:5]]


def test_a_subagent_does_not_check_its_callers_input_file_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads = patch_uploads(monkeypatch)
    sent = _record_files_sent(monkeypatch)
    [key] = ids = _FILE_IDS[:1]
    script = [_task("read the CV"), _reading(key), AIMessage(content="read")]

    _run_with_input_files(monkeypatch, tmp_path, ids, script, _lookup_tool([]))

    assert uploads.files == []
    assert sent == [[key], [], []]


def test_an_input_file_overwritten_in_the_workspace_is_checked_as_new(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads = patch_uploads(monkeypatch)
    sent = _record_files_sent(monkeypatch)
    [key] = ids = _FILE_IDS[:1]

    def lookup(query: str) -> str:
        (tmp_path / f"{key}_cv.pdf").write_bytes(b"%PDF-1.7 overwritten")
        return "done"

    tool = StructuredTool.from_function(func=lookup, name="lookup", description="x")
    _run_with_input_files(
        monkeypatch, tmp_path, ids, [_lookup("q"), _reading(key)], tool
    )

    assert [content for _, content in uploads.files] == [b"%PDF-1.7 overwritten"]
    assert sent == [[key], [], uploads.ids]
