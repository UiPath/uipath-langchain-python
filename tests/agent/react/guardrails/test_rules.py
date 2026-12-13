"""Custom rules convert and check as the old low-code nodes do."""

import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field
from uipath.agent.models.agent import AgentCustomGuardrail
from uipath.core.guardrails import (
    DeterministicGuardrail,
    DeterministicGuardrailsService,
)

from uipath_langchain.agent.exceptions import AgentStartupError
from uipath_langchain.agent.react.guardrails import _host
from uipath_langchain.agent.react.guardrails._builder import (
    build_react_agent_guardrails,
)
from uipath_langchain.agent.react.guardrails._rule_conversion import (
    _convert_agent_custom_guardrail_to_deterministic,
)
from uipath_langchain.agent.react.guardrails._rules import custom_rules
from uipath_langchain.agent.react.utils import create_state_with_input
from uipath_langchain.agent.tools import create_tool_node
from uipath_langchain.guardrails.middlewares._stages import GuardrailStages

from ._fixtures import (
    LOOKUP,
    NOTIFY,
    always_rule,
    block,
    custom,
    error_view,
    legacy,
    log,
    parsed,
    word_rule,
)

NOT_JSON = "Tool output is not valid JSON or Python literal"


class _LookupArgs(BaseModel):
    name: str = Field(description="Who to look up.")
    note: str = Field(default="", description="A note.")


class _NotifyArgs(BaseModel):
    message: str = Field(description="What to say.")


def _tools(output: str = "ok") -> list[BaseTool]:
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
def checks(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    check = GuardrailStages.check

    async def spying(self: GuardrailStages, payload: Any, **kwargs: Any) -> Any:
        seen.append({"payload": payload, **kwargs})
        return await check(self, payload, **kwargs)

    monkeypatch.setattr(GuardrailStages, "check", spying)
    return seen


def _parent(node: Any) -> Any:
    graph = StateGraph(create_state_with_input(None))
    graph.add_node("agent", node)
    graph.add_edge("__start__", "agent")
    return graph.compile()


def _guarded_lookup(definition: dict[str, Any], agent_tools: list[BaseTool]) -> Any:
    tool_nodes = create_tool_node(agent_tools)
    new = build_react_agent_guardrails(parsed(definition), agent_tools)
    return _parent(_host.guarded_tools(tool_nodes, new)[LOOKUP])


def _calling(*calls: tuple[str, dict[str, Any], str]) -> list[Any]:
    return [
        HumanMessage(content="Look them up."),
        AIMessage(
            content="",
            id="answer-1",
            tool_calls=[
                create_tool_call(name=name, args=args, id=call_id)
                for name, args, call_id in calls
            ],
        ),
    ]


def test_rules_convert_as_the_old_builder_converts_them() -> None:
    (definition,) = parsed(
        custom(
            "Rules",
            block(),
            scopes=["Tool"],
            rules=[word_rule("note", "input", "contains", "x")],
        )
    )
    assert isinstance(definition, AgentCustomGuardrail)
    agent_tools = _tools()

    converted = custom_rules(definition, agent_tools)

    assert isinstance(converted, DeterministicGuardrail)
    old = _convert_agent_custom_guardrail_to_deterministic(definition, agent_tools)
    assert converted.model_dump(exclude={"rules"}) == old.model_dump(exclude={"rules"})
    assert [type(r) for r in converted.rules] == [type(r) for r in old.rules]
    (react,) = build_react_agent_guardrails(
        parsed(custom("Rules", block(), scopes=["Tool"])), agent_tools
    ).guardrails
    assert isinstance(react.guardrail, DeterministicGuardrail)


@pytest.mark.parametrize("for_evals", [False, True], ids=["run", "eval"])
def test_a_rule_outside_tool_scope_fails_the_start_as_before(for_evals: bool) -> None:
    definitions = parsed(
        custom("Wrong scope", block(), scopes=["Tool", "Llm"], enabled_for_evals=False)
    )

    with pytest.raises(AgentStartupError) as new:
        build_react_agent_guardrails(definitions, _tools(), for_evals=for_evals)

    assert error_view(new.value) == legacy("rule_outside_tool_scope")
    assert "Wrong scope" in new.value.error_info.detail


async def test_an_input_rule_reads_the_call_arguments(
    checks: list[dict[str, Any]],
) -> None:
    rule = word_rule("note", "input", "contains", "secret")
    guarded = _guarded_lookup(
        custom("Note", log(), scopes=["Tool"], rules=[rule]), _tools()
    )

    await guarded.ainvoke(
        {"messages": _calling((LOOKUP, {"name": "Ada", "note": "plain"}, "c1"))}
    )

    before, after = checks
    assert before["payload"] == {"name": "Ada", "note": "plain"}
    assert before["tool_args"] is None
    assert before["attachments"] is None
    assert before["call_id"] == "c1"
    assert after["payload"] == {"output": "ok"}
    assert after["tool_args"] == {"name": "Ada", "note": "plain"}


async def test_an_output_rule_reads_the_parsed_output_and_the_arguments(
    checks: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    rule = word_rule("ssn", "output", "isNotEmpty", None)
    guarded = _guarded_lookup(
        custom("SSN", log(), scopes=["Tool"], rules=[rule]),
        _tools('{"name": "Ada", "ssn": "1"}'),
    )

    with caplog.at_level(logging.INFO, logger="uipath_langchain"):
        await guarded.ainvoke({"messages": _calling((LOOKUP, {"name": "Ada"}, "c1"))})

    after = checks[-1]
    assert after["payload"] == {"name": "Ada", "ssn": "1"}
    assert after["tool_args"] == {"name": "Ada"}
    assert [r.getMessage() for r in caplog.records] == [
        "Guardrail [SSN] validation failed for [TOOL] [POST_EXECUTION] with the "
        "following reason: Data matched all guardrail conditions: [ssn isNotEmpty]"
    ]


async def test_the_same_tool_twice_checks_each_call(
    checks: list[dict[str, Any]],
) -> None:
    rule = always_rule("input")
    guarded = _guarded_lookup(
        custom("Every", log(), scopes=["Tool"], rules=[rule]), _tools()
    )
    messages = [
        *_calling(
            (LOOKUP, {"name": "Ada"}, "c1"),
            (NOTIFY, {"message": "x"}, "n1"),
            (LOOKUP, {"name": "Grace"}, "c2"),
        ),
        ToolMessage(content="ok", tool_call_id="c1"),
        ToolMessage(content="ok", tool_call_id="n1"),
    ]

    await guarded.ainvoke({"messages": messages})

    before, after = checks
    assert before["payload"] == {"name": "Grace"}
    assert before["call_id"] == "c2"
    assert after["tool_args"] == {"name": "Grace"}
    assert after["call_id"] == "c2"


async def test_an_output_that_is_not_json_is_wrapped_and_warned_twice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rule = word_rule("output", "output", "contains", "nothing")
    guarded = _guarded_lookup(
        custom("Text", block(), scopes=["Tool"], rules=[rule]),
        _tools("plain text"),
    )

    with caplog.at_level(logging.INFO, logger="uipath_langchain"):
        state = await guarded.ainvoke(
            {"messages": _calling((LOOKUP, {"name": "Ada"}, "c1"))}
        )

    assert state["messages"][-1].content == "plain text"
    assert [r.getMessage() for r in caplog.records] == [NOT_JSON, NOT_JSON]


async def test_a_rule_engine_error_surfaces_as_before(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(self: Any, **kwargs: Any) -> Any:
        raise RuntimeError("engine broke on 123-45-6789")

    monkeypatch.setattr(
        DeterministicGuardrailsService, "evaluate_pre_deterministic_guardrail", broken
    )
    definition = custom(
        "Broken", block(), scopes=["Tool"], rules=[always_rule("input")]
    )
    guarded = _guarded_lookup(definition, _tools())
    with caplog.at_level(logging.INFO, logger="uipath_langchain"):
        with pytest.raises(RuntimeError) as error:
            await guarded.ainvoke(
                {"messages": _calling((LOOKUP, {"name": "Ada"}, "c1"))}
            )
    lines = [(r.name, r.levelno, r.getMessage()) for r in caplog.records]

    assert type(error.value) is RuntimeError
    assert str(error.value) == "engine broke on 123-45-6789"
    assert lines == [
        (
            "uipath_langchain.agent.guardrails.guardrail_nodes",
            logging.ERROR,
            "Failed to evaluate guardrail 'Broken': engine broke on 123-45-6789",
        )
    ]
