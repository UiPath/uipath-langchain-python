from unittest.mock import patch

import pytest
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import ToolMessage
from pydantic import BaseModel
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.advanced import agent
from uipath_langchain.agent.exceptions import AgentRuntimeError

from .test_create_advanced_agent_graph import _build
from .test_tool_choice import OUTPUT_SCHEMA, _end, _model, _run, _tool_names, lookup
from .test_tool_errors import _call

ERROR_CODE = "AGENT_RUNTIME.TERMINATION_LLM_RAISED_ERROR"


class Output(BaseModel):
    answer: str


@pytest.mark.parametrize(("unforced", "choice"), [(False, "any"), (True, "auto")])
def test_raise_error_propagates_the_user_error(unforced: bool, choice: str) -> None:
    reply = _call(
        "raise_error",
        {"message": "Invoice not found", "details": "No invoice matches id 42"},
        "error",
    )
    model = _model([reply], skip_forced=unforced)
    raise_error = agent._raise_error_tool()

    with pytest.raises(AgentRuntimeError) as error:
        _run(model, main_agent_tools=[raise_error], unforced_tool_choice=unforced)

    info = error.value.error_info
    assert info.code == ERROR_CODE
    assert info.title == "Invoice not found"
    assert info.detail == "No invoice matches id 42"
    assert info.category == UiPathErrorCategory.USER
    binding = model.bindings[0]
    assert binding["tool_choice"] == choice
    assert {"end_execution", "raise_error"} <= set(_tool_names(binding))


@pytest.mark.parametrize("unforced", [False, True], ids=["forced", "unforced"])
async def test_raise_error_beats_a_valid_output_call(unforced: bool) -> None:
    reply = _end("done")
    reply.tool_calls.extend(
        _call("raise_error", {"message": "failed"}, "error").tool_calls
    )
    model = _model([reply], skip_forced=unforced)
    graph = _build(
        model=model,
        tools=[lookup],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
        output_schema=Output,
        unforced_tool_choice=unforced,
    ).compile()

    with pytest.raises(AgentRuntimeError) as error:
        await graph.ainvoke({})

    assert error.value.error_info.code == ERROR_CODE


async def test_lookup_runs_when_the_reply_also_calls_raise_error() -> None:
    reply = _call("raise_error", {"message": "failed"}, "error")
    reply.tool_calls.extend(
        _call("lookup", {"query": "invoice 42"}, "lookup-1").tool_calls
    )
    model = _model([reply, _end("done")], skip_forced=False)
    graph = _build(
        model=model,
        tools=[lookup],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
        output_schema=Output,
    ).compile()

    result = await graph.ainvoke({})

    assert result == {"answer": "done"}
    assert len(model.calls) == 2
    lookup_result = model.calls[1][-1]
    assert isinstance(lookup_result, ToolMessage)
    assert lookup_result.tool_call_id == "lookup-1"
    assert lookup_result.content == "invoice 42"


def test_only_the_main_agent_receives_raise_error() -> None:
    with patch.object(agent, "_create_deep_agent") as builder:
        _build(
            model=_model([], skip_forced=False),
            tools=[lookup],
            subagents=[
                {"name": "worker", "description": "Works", "system_prompt": "Work"},
                {"name": "forked", "description": "Forks", "mode": "fork"},
            ],
        )

    kwargs = builder.call_args.kwargs
    assert [t.name for t in kwargs["tools"]] == ["lookup", "raise_error"]
    assert {
        spec["name"]: [t.name for t in spec["tools"]] for spec in kwargs["subagents"]
    } == {"worker": ["lookup"], "forked": ["lookup"]}


def test_conversational_agent_does_not_expose_raise_error() -> None:
    with patch.object(agent, "_create_deep_agent") as builder:
        agent.create_conversational_advanced_agent_graph(
            model=_model([], skip_forced=False),
            tools=[lookup],
            system_prompt="sys",
            backend=None,
        )

    assert "raise_error" not in [t.name for t in builder.call_args.kwargs["tools"]]
