"""The guard subgraphs of ``_host`` have the old shape and keep their verdicts inside."""

import logging
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from uipath.core.guardrails import GuardrailValidationResult
from uipath.platform.attachments import Attachment
from uipath.platform.guardrails import GuardrailScope, GuardrailsService

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.guardrails import build_guardrails_with_actions
from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.guardrails.utils import current_tool_call_args
from uipath_langchain.agent.react.guardrails import _host
from uipath_langchain.agent.react.guardrails._actions import Guard
from uipath_langchain.agent.react.guardrails._builder import (
    ReactAgentGuardrails,
    build_react_agent_guardrails,
)
from uipath_langchain.agent.react.guardrails.guardrails_subgraph import (
    create_agent_init_guardrails_subgraph,
    create_agent_terminate_guardrails_subgraph,
    create_llm_guardrails_subgraph,
    create_tools_guardrails_subgraph,
)
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.react.utils import create_state_with_input
from uipath_langchain.agent.tools import create_tool_node
from uipath_langchain.guardrails.middlewares._grouping import GUARDRAIL_STATE_KEY
from uipath_langchain.guardrails.middlewares._stages import GuardrailStages

from ._fixtures import LOOKUP, NOTIFY, block, log, parsed, tools, validator

FILE_ID = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"

EVERY_STAGE = (
    validator("Agent PII", ["Agent"], block()),
    validator("Agent judge", ["Agent", "Llm"], log(), validator_type="llm_as_judge"),
    validator(
        "Before only",
        ["Agent", "Llm", "Tool"],
        log(),
        tools=[LOOKUP],
        validator_type="prompt_injection",
    ),
    validator(
        "After only",
        ["Agent", "Llm", "Tool"],
        block(),
        tools=[LOOKUP],
        validator_type="intellectual_property",
    ),
    validator("LLM PII", ["Llm"], log()),
    validator("Tool PII", ["Tool"], block(), tools=[LOOKUP]),
    validator("Tool odd name!", ["Tool"], log(), tools=[LOOKUP, NOTIFY]),
)


def _both(*definitions: dict[str, Any]) -> tuple[Any, ReactAgentGuardrails]:
    agent_tools = tools()
    return (
        build_guardrails_with_actions(parsed(*definitions), agent_tools),
        build_react_agent_guardrails(parsed(*definitions), agent_tools),
    )


@pytest.fixture(autouse=True)
def platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UIPATH_URL", "https://cloud.uipath.test/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "token")


@pytest.fixture
def compiled(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[CompiledStateGraph[Any, Any, Any, Any]]]:
    graphs: list[CompiledStateGraph[Any, Any, Any, Any]] = []
    compile_graph = StateGraph.compile

    def recording(
        self: StateGraph[Any, Any, Any, Any], *args: Any, **kwargs: Any
    ) -> Any:
        graph = compile_graph(self, *args, **kwargs)
        graphs.append(graph)
        return graph

    monkeypatch.setattr(StateGraph, "compile", recording)
    yield graphs


def _shape(
    graph: CompiledStateGraph[Any, Any, Any, Any],
) -> tuple[list[str], list[tuple[str, str]]]:
    drawn = graph.get_graph()
    return list(drawn.nodes), sorted((e.source, e.target) for e in drawn.edges)


def _llm(state: Any) -> dict[str, Any]:
    return {}


def _terminate(state: Any) -> dict[str, Any]:
    return {"answer": "done"}


def test_each_subgraph_has_the_old_nodes_and_edges(
    compiled: list[CompiledStateGraph[Any, Any, Any, Any]],
) -> None:
    old, new = _both(*EVERY_STAGE)
    tool_nodes = create_tool_node(tools())

    builds: list[tuple[Callable[[Any], Any], Callable[[Any], Any]]] = [
        (
            lambda g: create_agent_init_guardrails_subgraph(("guarded-init", _llm), g),
            lambda g: _host.guarded_init(("guarded-init", _llm), g),
        ),
        (
            lambda g: create_llm_guardrails_subgraph(("llm", _llm), g),
            lambda g: _host.guarded_llm(("llm", _llm), g),
        ),
        (
            lambda g: create_agent_terminate_guardrails_subgraph(
                ("guarded-terminate", _terminate), g
            ),
            lambda g: _host.guarded_terminate(("guarded-terminate", _terminate), g),
        ),
        (
            lambda g: create_tools_guardrails_subgraph(tool_nodes, g),
            lambda g: _host.guarded_tools(tool_nodes, g),
        ),
    ]
    for build_old, build_new in builds:
        compiled.clear()
        build_old(old)
        old_shapes = [_shape(graph) for graph in compiled]
        compiled.clear()
        build_new(new)
        new_shapes = [_shape(graph) for graph in compiled]

        assert old_shapes
        assert new_shapes == old_shapes


def test_check_and_action_nodes_carry_no_old_metadata() -> None:
    _, new = _both(*EVERY_STAGE)

    graph = _host.guarded_llm(("llm", _llm), new)

    for name, node in graph.builder.nodes.items():
        assert not (node.metadata or {}), name


def test_the_plain_node_is_returned_when_no_guardrail_applies() -> None:
    _, new = _both(
        validator("Notify only", ["Tool"], block(), tools=[NOTIFY]),
        validator(
            "After only", ["Agent"], log(), validator_type="intellectual_property"
        ),
    )
    _, none = _both()
    tool_nodes = create_tool_node(tools())

    guarded = _host.guarded_tools(tool_nodes, new)

    assert guarded[LOOKUP] is tool_nodes[LOOKUP]
    assert guarded[NOTIFY] is not tool_nodes[NOTIFY]
    assert _host.guarded_llm(("llm", _llm), new) is _llm
    assert _host.guarded_init(("init", _llm), new) is _llm
    assert _host.guarded_terminate(("terminate", _terminate), none) is _terminate


def _guard(stages: GuardrailStages) -> Guard:
    return Guard(
        stages=stages,
        scope=GuardrailScope.LLM,
        stage=ExecutionStage.PRE_EXECUTION,
        guarded_node="llm",
        check_node="llm_pre_execution_pii",
    )


def _react(definition: dict[str, Any]) -> Any:
    (react,) = build_react_agent_guardrails(parsed(definition), tools()).guardrails
    return react


async def test_an_action_without_its_verdict_ends_the_run() -> None:
    react = _react(validator("PII", ["Llm"], log()))
    guard = _guard(react.stages)
    ((_, node),) = react.action.nodes(guard)

    with pytest.raises(AgentRuntimeError) as raised:
        await node(_host.guard_state(None)(messages=[]))

    info = raised.value.error_info
    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert info.title == "Guardrail verdict is missing"
    assert "PII" in info.detail and "llm_pre_execution_pii" in info.detail
    assert info.category == "System"


async def test_a_log_removes_its_verdict_and_lets_the_files_through(
    caplog: pytest.LogCaptureFixture,
) -> None:
    react = _react(validator("PII", ["Llm"], log()))
    guard = _guard(react.stages)
    ((name, node),) = react.action.nodes(guard)
    verdict = {
        "result": {"result": "validation_failed", "reason": "Ada"},
        "payload": "Ada",
        "checked_at": 1,
    }
    state = _host.guard_state(None)(
        messages=[],
        inner_state={"guardrail_files_sent_pending": {"k": [FILE_ID]}},
        **{GUARDRAIL_STATE_KEY: {guard.check_node: verdict}},
    )

    with caplog.at_level(logging.INFO, logger="uipath_langchain"):
        update = await node(state)

    assert name == "llm_pre_execution_pii_log"
    assert update == {
        "inner_state": {
            "guardrail_files_sent": {"k": [FILE_ID]},
            "guardrail_files_sent_pending": None,
        },
        GUARDRAIL_STATE_KEY: {guard.check_node: None},
    }
    assert len(caplog.records) == 1


def test_the_state_reducer_merges_and_removes_verdicts() -> None:
    def save(state: Any) -> dict[str, Any]:
        return {GUARDRAIL_STATE_KEY: {"a": {"n": 1}, "b": {"n": 2}}}

    def replace_and_remove(state: Any) -> dict[str, Any]:
        assert getattr(state, GUARDRAIL_STATE_KEY) == {"a": {"n": 1}, "b": {"n": 2}}
        return {GUARDRAIL_STATE_KEY: {"a": None, "c": {"n": 3}}}

    state_class = _host.guard_state(None)
    graph: StateGraph[Any, Any, Any, Any] = StateGraph(state_class)
    graph.add_node("save", save, input_schema=state_class)
    graph.add_node("change", replace_and_remove, input_schema=state_class)
    graph.add_edge("__start__", "save")
    graph.add_edge("save", "change")

    result = graph.compile().invoke({"messages": []})

    assert result[GUARDRAIL_STATE_KEY] == {"b": {"n": 2}, "c": {"n": 3}}


class _Service:
    def __init__(self, *outcomes: dict[str, Any]) -> None:
        self.outcomes = [GuardrailValidationResult.model_validate(o) for o in outcomes]
        self.requests: list[dict[str, Any]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def evaluate(_self: Any, text: Any, guardrail: Any, **kwargs: Any) -> Any:
            self.requests.append({"text": text, **kwargs})
            return self.outcomes.pop(0)

        monkeypatch.setattr(GuardrailsService, "evaluate_guardrail", evaluate)


def _parent(node: Any) -> Any:
    graph = StateGraph(create_state_with_input(None))
    graph.add_node("agent", node)
    graph.add_edge("__start__", "agent")
    return graph.compile()


def _registry() -> dict[str, Any]:
    return {
        FILE_ID: Attachment(id=FILE_ID, full_name="cv.pdf", mime_type="application/pdf")
    }


@pytest.mark.parametrize("passes", [True, False], ids=["pass", "log"])
async def test_files_an_llm_input_check_read_are_recorded(
    monkeypatch: pytest.MonkeyPatch, passes: bool
) -> None:
    outcome = (
        {"result": "passed", "reason": "ok"}
        if passes
        else {"result": "validation_failed", "reason": "Ada"}
    )
    service = _Service(outcome, {"result": "passed", "reason": "ok"})
    service.install(monkeypatch)
    react = build_react_agent_guardrails(
        parsed(validator("PII", ["Llm"], log(), detection_scope="Files")), tools()
    )

    parent = _parent(_host.guarded_llm(("llm", _llm), react))
    state = await parent.ainvoke(
        {
            "messages": [HumanMessage(content="Screen the CV.")],
            "inner_state": {"job_attachments": _registry()},
        }
    )

    (sent,) = state["inner_state"].guardrail_files_sent.values()
    assert sent == [FILE_ID]
    assert service.requests[0]["attachments"][0].id == FILE_ID
    assert GUARDRAIL_STATE_KEY not in state


async def test_verdicts_never_reach_the_agent_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _Service(
        {"result": "validation_failed", "reason": "Ada"},
        {"result": "validation_failed", "reason": "Ada"},
    )
    service.install(monkeypatch)
    react = build_react_agent_guardrails(
        parsed(validator("PII", ["Llm"], log())), tools()
    )
    seen: list[Any] = []

    def llm(state: Any) -> dict[str, Any]:
        seen.append(getattr(state, GUARDRAIL_STATE_KEY, None))
        return {"messages": [AIMessage(content="Ada was here.")]}

    parent = _parent(_host.guarded_llm(("llm", llm), react))
    state = await parent.ainvoke({"messages": [HumanMessage(content="Who?")]})

    assert len(service.requests) == 2
    assert seen == [{}]
    assert GUARDRAIL_STATE_KEY not in state
    assert GUARDRAIL_STATE_KEY not in AgentGraphState.model_fields


_TWICE = AIMessage(
    content="",
    id="answer-1",
    tool_calls=[
        create_tool_call(name=LOOKUP, args={"name": "Ada"}, id="c1"),
        create_tool_call(name=NOTIFY, args={"message": "x"}, id="n1"),
        create_tool_call(name=LOOKUP, args={"name": "Grace"}, id="c2"),
    ],
)


def _answered(*ids: str) -> list[Any]:
    return [
        HumanMessage(content="Find them."),
        _TWICE,
        *(ToolMessage(content="ok", tool_call_id=i) for i in ids),
    ]


@pytest.mark.parametrize(
    ("messages", "stage", "expected"),
    [
        (_answered(), ExecutionStage.PRE_EXECUTION, "c1"),
        (_answered("c1"), ExecutionStage.POST_EXECUTION, "c1"),
        (_answered("c1", "n1"), ExecutionStage.PRE_EXECUTION, "c2"),
        (_answered("c1", "n1", "c2"), ExecutionStage.POST_EXECUTION, "c2"),
        (_answered("c1", "n1"), ExecutionStage.POST_EXECUTION, "c1"),
    ],
    ids=["first-before", "first-after", "second-before", "second-after", "fallback"],
)
def test_the_checked_call_is_the_one_the_old_payload_reads(
    messages: Sequence[Any], stage: ExecutionStage, expected: str
) -> None:
    call, answer = _host.current_tool_call(list(messages), LOOKUP, stage)

    assert call is not None and call["id"] == expected
    assert answer is _TWICE
    assert call["args"] == current_tool_call_args(list(messages), LOOKUP, stage)


async def test_a_tool_called_twice_checks_and_saves_the_second_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _Service(
        {"result": "validation_failed", "reason": "Grace"},
        {"result": "passed", "reason": "ok"},
    )
    service.install(monkeypatch)
    checked: list[str | None] = []
    check = GuardrailStages.check

    async def spying(self: GuardrailStages, *args: Any, **kwargs: Any) -> Any:
        checked.append(kwargs.get("call_id"))
        return await check(self, *args, **kwargs)

    monkeypatch.setattr(GuardrailStages, "check", spying)
    react = build_react_agent_guardrails(
        parsed(validator("PII", ["Tool"], log(), tools=[LOOKUP])), tools()
    )
    tool_node = _host.guarded_tools(create_tool_node(tools()), react)[LOOKUP]
    captured: list[dict[str, Any]] = []
    action = react.guardrails[0].action
    data = action.data

    def capturing(state: Any, guard: Guard, verdict: Any) -> Any:
        captured.append(verdict)
        return data(state, guard, verdict)

    monkeypatch.setattr(action, "data", capturing)

    state = await _parent(tool_node).ainvoke({"messages": _answered("c1", "n1")})

    assert checked == ["c2", "c2"]
    assert service.requests[0]["text"] == '{"name": "Grace"}'
    assert captured[0]["tool_call_id"] == "c2"
    assert captured[0]["message_id"] == "answer-1"
    assert state["messages"][-1].tool_call_id == "c2"


def test_guard_state_names_the_shared_verdict_key() -> None:
    assert GUARDRAIL_STATE_KEY in _host.GuardGraphState.model_fields
