"""The low-code Filter action edits the state as the legacy Filter node did."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.react.guardrails import _filter_fields, _host
from uipath_langchain.agent.react.guardrails._actions import Guard, node_name
from uipath_langchain.agent.react.guardrails._builder import (
    build_react_agent_guardrails,
)
from uipath_langchain.agent.react.guardrails._execution_stage import ExecutionStage
from uipath_langchain.agent.react.utils import create_state_with_input
from uipath_langchain.agent.tools import create_tool_node
from uipath_langchain.guardrails.middlewares._grouping import GUARDRAIL_STATE_KEY
from uipath_langchain.guardrails.middlewares._stages import GuardrailStages

from ._fixtures import (
    LOOKUP,
    NOTIFY,
    custom,
    error_view,
    filter_fields,
    legacy,
    parsed,
    validator,
    word_rule,
)

PRE, POST = ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION
SECRET_NOTE = word_rule("note", "input", "contains", "secret")
RECORD = '{"name": "Ada", "ssn": "1"}'


class _LookupArgs(BaseModel):
    name: str = Field(description="Who to look up.")
    note: str = Field(default="", description="A note.")


class _NotifyArgs(BaseModel):
    message: str = Field(description="What to say.")


def _tools(output: str = RECORD) -> list[BaseTool]:
    return [
        StructuredTool.from_function(
            func=lambda **kwargs: output,
            name=name,
            description=f"The {name} tool.",
            args_schema=schema,
        )
        for name, schema in ((LOOKUP, _LookupArgs), (NOTIFY, _NotifyArgs))
    ]


@pytest.fixture(autouse=True)
def platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UIPATH_URL", "https://cloud.uipath.test/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "token")


@pytest.fixture
def edits(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []
    act = GuardrailStages.act

    def spying(self: GuardrailStages, *args: Any, **kwargs: Any) -> Any:
        edited = act(self, *args, **kwargs)
        seen.append(edited)
        return edited

    monkeypatch.setattr(GuardrailStages, "act", spying)
    return seen


def _calls(*calls: tuple[str, dict[str, Any], str]) -> AIMessage:
    return AIMessage(
        content="",
        id="answer-1",
        tool_calls=[
            create_tool_call(name=name, args=args, id=call_id)
            for name, args, call_id in calls
        ],
    )


def _secret_call() -> list[Any]:
    return [
        HumanMessage(content="Look up Ada.", id="h1"),
        _calls((LOOKUP, {"name": "Ada", "note": "secret"}, "c1")),
    ]


def _answered_call() -> list[Any]:
    return [
        HumanMessage(content="Look up Ada.", id="h1"),
        _calls((LOOKUP, {"name": "Ada"}, "c1")),
        ToolMessage(content=RECORD, tool_call_id="c1", id="t1"),
    ]


def _nodes(
    definition: dict[str, Any], scope: GuardrailScope, stage: ExecutionStage
) -> tuple[Any, Guard]:
    """The Filter node of ``definition``, and its guard."""
    (react,) = build_react_agent_guardrails(parsed(definition), _tools()).guardrails
    guard = Guard(
        stages=react.stages,
        scope=scope,
        stage=stage,
        guarded_node=LOOKUP,
        check_node=node_name(scope, stage, react.guardrail.name),
        tool_name=LOOKUP if scope == GuardrailScope.TOOL else None,
    )
    ((name, new_node),) = react.action.nodes(guard)
    assert name == f"{guard.check_node}_filter"
    return new_node, guard


def _state(messages: list[Any], guard: Guard | None = None) -> Any:
    verdict = {
        "result": {"result": "validation_failed", "reason": "Matched."},
        "payload": {"name": "Ada"},
        "checked_at": 1,
    }
    saved = {GUARDRAIL_STATE_KEY: {guard.check_node: verdict}} if guard else {}
    return _host.guard_state(None)(messages=messages, **saved)


def _view(messages: list[Any]) -> list[dict[str, Any]]:
    return [m.model_dump(mode="json", exclude={"response_metadata"}) for m in messages]


def _rule_filter(*fields: tuple[str, str]) -> dict[str, Any]:
    rule = word_rule(fields[0][0], fields[0][1], "isNotEmpty", None)
    return custom("Secret", filter_fields(*fields), scopes=["Tool"], rules=[rule])


async def test_input_filter_rewrites_the_tool_call_as_before(edits: list[Any]) -> None:
    new_node, guard = _nodes(_rule_filter(("note", "input")), GuardrailScope.TOOL, PRE)

    new = await new_node(_state(_secret_call(), guard))

    assert _view(new["messages"]) == legacy("filter_input_messages")
    (rewritten,) = new["messages"]
    assert rewritten.id == "answer-1"
    assert rewritten.tool_calls[0]["args"] == {"name": "Ada"}
    assert edits == [{"name": "Ada"}]
    assert new[GUARDRAIL_STATE_KEY] == {guard.check_node: None}


async def test_output_filter_rewrites_the_tool_message_as_before(
    edits: list[Any],
) -> None:
    new_node, guard = _nodes(_rule_filter(("ssn", "output")), GuardrailScope.TOOL, POST)

    new = await new_node(_state(_answered_call(), guard))

    assert _view(new["messages"]) == legacy("filter_output_messages")
    assert new["messages"][-1].content == '{"name": "Ada"}'
    assert edits == [{"name": "Ada"}]
    assert new[GUARDRAIL_STATE_KEY] == {guard.check_node: None}


async def test_a_field_of_the_other_stage_changes_nothing(edits: list[Any]) -> None:
    new_node, guard = _nodes(_rule_filter(("note", "input")), GuardrailScope.TOOL, POST)

    new = await new_node(_state(_answered_call(), guard))

    assert new == {GUARDRAIL_STATE_KEY: {guard.check_node: None}}
    assert edits == [None]


def _parent(node: Any) -> Any:
    graph = StateGraph(create_state_with_input(None))
    graph.add_node("agent", node)
    graph.add_edge("__start__", "agent")
    return graph.compile()


async def test_the_filtered_call_is_what_the_tool_and_the_history_see() -> None:
    received: list[dict[str, Any]] = []

    def lookup(**kwargs: Any) -> str:
        received.append(kwargs)
        return RECORD

    agent_tools: list[BaseTool] = [
        StructuredTool.from_function(
            func=lookup, name=LOOKUP, description="Lookup.", args_schema=_LookupArgs
        )
    ]
    definitions = parsed(
        custom(
            "Secret",
            filter_fields(("note", "input"), ("ssn", "output")),
            scopes=["Tool"],
            rules=[SECRET_NOTE],
        )
    )
    tool_nodes = create_tool_node(agent_tools)
    new = build_react_agent_guardrails(definitions, agent_tools)
    node = _host.guarded_tools(tool_nodes, new)[LOOKUP]

    state = await _parent(node).ainvoke({"messages": _secret_call()})

    _, answer, result = state["messages"]
    assert answer.tool_calls[0]["args"] == {"name": "Ada"}
    assert received == [{"name": "Ada", "note": ""}]
    assert result.content == RECORD
    assert GUARDRAIL_STATE_KEY not in state


async def _error(new_node: Any, guard: Guard, messages: Any) -> AgentRuntimeError:
    with pytest.raises(AgentRuntimeError) as new:
        await new_node(_state(messages(), guard))
    return new.value


async def test_a_filter_that_cannot_read_the_call_fails_as_before() -> None:
    new_node, guard = _nodes(_rule_filter(("note", "input")), GuardrailScope.TOOL, PRE)

    def messages() -> list[Any]:
        return [*_secret_call(), HumanMessage(content="Late.")]

    new = await _error(new_node, guard, messages)

    assert error_view(new) == legacy("filter_error_cannot_read")
    assert new.error_info.title == "Filter action failed"
    assert new.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )


async def test_a_call_of_another_tool_fails_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _filter_fields, "extract_current_tool_call_index", lambda *args, **kwargs: 1
    )
    new_node, guard = _nodes(_rule_filter(("note", "input")), GuardrailScope.TOOL, PRE)

    def messages() -> list[Any]:
        return [
            HumanMessage(content="Go."),
            _calls(
                (LOOKUP, {"name": "Ada", "note": "secret"}, "c1"),
                (NOTIFY, {"message": "x"}, "n1"),
            ),
        ]

    new = await _error(new_node, guard, messages)

    assert error_view(new) == legacy("filter_error_other_tool")
    assert new.error_info.title == "Filter action failed"
    assert (
        f"Expected tool call for '{LOOKUP}' but found '{NOTIFY}'"
        in new.error_info.detail
    )


async def test_filter_outside_tool_scope_fails_as_before() -> None:
    definition = validator("PII", ["Llm"], filter_fields(("x", "input")))
    new_node, guard = _nodes(definition, GuardrailScope.LLM, PRE)

    new = await _error(new_node, guard, _secret_call)

    assert error_view(new) == legacy("filter_error_outside_tool_scope")
    assert new.error_info.title == "Guardrail filter action not supported"
