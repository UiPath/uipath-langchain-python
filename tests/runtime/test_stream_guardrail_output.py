"""A streamed run's output is the agent's, even when a guardrail node runs last.

Debug and conversational runs go through ``stream()``, which builds the output
from the last state update of a node that is not middleware.
"""

import asyncio
import operator
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Annotated, Any, NotRequired, TypedDict
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain.agents import AgentState, create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel
from uipath.core.guardrails import (
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.action_center.tasks import Task
from uipath.runtime import UiPathExecuteOptions, UiPathRuntimeResult
from uipath.runtime.events import UiPathRuntimeStateEvent

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.guardrails import (
    EscalateAction,
    GuardrailAction,
    GuardrailBlockException,
    GuardrailExecutionStage,
)
from uipath_langchain.guardrails import escalate_action as escalate_module
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import UiPathPIIDetectionMiddleware
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.middlewares._grouping import GUARDRAIL_STATE_KEY
from uipath_langchain.guardrails.models import PIIDetectionEntity
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

_PRE, _POST = GuardrailExecutionStage.PRE, GuardrailExecutionStage.POST


class _Model(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self


class _Storage:
    def __init__(self) -> None:
        self.values: dict[Any, Any] = {}

    async def set_value(
        self, runtime_id: str, namespace: str, key: str, value: Any
    ) -> None:
        self.values[(runtime_id, namespace, key)] = value

    async def get_value(self, runtime_id: str, namespace: str, key: str) -> Any:
        return self.values.get((runtime_id, namespace, key))


@pytest.fixture(autouse=True)
def _no_platform_config() -> Iterator[None]:
    config = SimpleNamespace(tenant_name=None, base_url=None)
    with patch.object(escalate_module, "UiPathConfig", config):
        yield


def _service(monkeypatch: pytest.MonkeyPatch, flagged: set[str]) -> None:
    def verdict_for(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        failed = any(word in str(input_data) for word in flagged)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_verdict_for", verdict_for)


def _runtime(
    scope: GuardrailScope,
    stage: GuardrailExecutionStage,
    lookup: BaseTool | None = None,
    state_schema: Any = None,
) -> UiPathLangGraphRuntime:
    lookup = lookup or StructuredTool.from_function(
        func=lambda query: f"result for {query}", name="lookup", description="x"
    )
    model = _Model(
        disable_streaming=True,  # a streamed fake model drops its tool calls
        messages=iter(
            [
                AIMessage(
                    "looking",
                    tool_calls=[{"name": "lookup", "args": {"query": "q"}, "id": "c1"}],
                ),
                *[AIMessage("all done")] * 3,
            ]
        ),
    )
    graph = create_agent(
        model,
        tools=[lookup],
        middleware=list(
            UiPathPIIDetectionMiddleware(
                name="pii",
                scopes=[scope],
                action=EscalateAction(app_name="app", app_folder_path="Shared"),
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
                tools=["lookup"] if scope == GuardrailScope.TOOL else None,
                stage=stage,
            )
        ),
        state_schema=state_schema,
        checkpointer=InMemorySaver(),
    )
    return UiPathLangGraphRuntime(
        graph=graph, runtime_id=str(uuid4()), storage=_Storage()
    )


async def _streamed(
    runtime: UiPathLangGraphRuntime, graph_input: Any, options: Any = None
) -> UiPathRuntimeResult:
    result = None
    async for event in runtime.stream(graph_input, options=options):
        if isinstance(event, UiPathRuntimeResult):
            result = event
    assert result is not None
    return result


def _last_text(result: UiPathRuntimeResult) -> Any:
    output: Any = result.output or {}
    messages = output.get("messages") or [{}]
    last = messages[-1]
    return last.get("content") if isinstance(last, dict) else last.content


@pytest.mark.parametrize("stage", [_PRE, _POST], ids=["input", "output"])
def test_a_streamed_run_with_an_escalating_tool_guardrail_returns_the_answer(
    monkeypatch: pytest.MonkeyPatch, stage: GuardrailExecutionStage
) -> None:
    _service(monkeypatch, set())

    result = asyncio.run(
        _streamed(_runtime(GuardrailScope.TOOL, stage), {"messages": [("user", "hi")]})
    )

    assert _last_text(result) == "all done"


def test_a_streamed_resume_that_only_runs_a_guardrail_returns_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _service(monkeypatch, {"all done"})
    runtime = _runtime(GuardrailScope.AGENT, _POST)
    first = asyncio.run(_streamed(runtime, {"messages": [("user", "hi")]}))
    (interrupt_id,) = list(first.output or {})

    _service(monkeypatch, set())
    resumed = asyncio.run(
        _streamed(
            runtime,
            {interrupt_id: Task(action="Approve", data={})},
            UiPathExecuteOptions(resume=True),
        )
    )

    assert _last_text(resumed) == "all done"


class _Redact(GuardrailAction):
    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        if isinstance(data, dict):
            return {key: str(value).replace("@", " at ") for key, value in data.items()}
        return str(data).replace("@", " at ")


def _redacting(scope: GuardrailScope, stage: GuardrailExecutionStage) -> list[Any]:
    return list(
        UiPathPIIDetectionMiddleware(
            name="redact",
            scopes=[scope],
            action=_Redact(),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            tools=["lookup"] if scope == GuardrailScope.TOOL else None,
            stage=stage,
        )
    )


@pytest.mark.parametrize(
    "scope", [GuardrailScope.AGENT, GuardrailScope.LLM], ids=["agent", "llm"]
)
def test_a_streamed_run_returns_the_answer_a_guardrail_redacted(
    monkeypatch: pytest.MonkeyPatch, scope: GuardrailScope
) -> None:
    _service(monkeypatch, {"@"})
    graph = create_agent(
        _Model(disable_streaming=True, messages=iter([AIMessage("mail a@b.com")])),
        tools=[],
        middleware=_redacting(scope, _POST),
        checkpointer=InMemorySaver(),
    )
    runtime = UiPathLangGraphRuntime(
        graph=graph, runtime_id=str(uuid4()), storage=_Storage()
    )

    result = asyncio.run(_streamed(runtime, {"messages": [("user", "hi")]}))

    assert _last_text(result) == "mail a at b.com"


def test_a_streamed_run_returns_a_tool_result_released_when_it_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _service(monkeypatch, {"@"})
    lookup = StructuredTool.from_function(
        func=lambda query: f"result for {query}",
        name="lookup",
        description="x",
        return_direct=True,
    )
    model = _Model(
        disable_streaming=True,
        messages=iter(
            [
                AIMessage(
                    "looking",
                    tool_calls=[
                        {"name": "lookup", "args": {"query": "a@b.com"}, "id": "c1"}
                    ],
                )
            ]
        ),
    )
    escalating = list(
        UiPathPIIDetectionMiddleware(
            name="pii",
            scopes=[GuardrailScope.TOOL],
            action=EscalateAction(app_name="app", app_folder_path="Shared"),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            tools=["lookup"],
            stage=_POST,
        )
    )
    graph = create_agent(
        model,
        tools=[lookup],
        middleware=[*_redacting(GuardrailScope.TOOL, _POST), *escalating],
        checkpointer=InMemorySaver(),
    )
    runtime = UiPathLangGraphRuntime(
        graph=graph, runtime_id=str(uuid4()), storage=_Storage()
    )

    result = asyncio.run(_streamed(runtime, {"messages": [("user", "hi")]}))

    assert _last_text(result) == "result for a at b.com"


async def _state_events(
    runtime: UiPathLangGraphRuntime, graph_input: Any, options: Any = None
) -> list[UiPathRuntimeStateEvent]:
    events: list[UiPathRuntimeStateEvent] = []
    try:
        async for event in runtime.stream(graph_input, options=options):
            if isinstance(event, UiPathRuntimeStateEvent):
                events.append(event)
    except Exception:
        pass
    return events


def _shown(events: list[UiPathRuntimeStateEvent]) -> str:
    """What the events show, but the reviewer's own task."""
    return " ".join(
        repr({k: v for k, v in e.payload.items() if k != "interrupts"}) for e in events
    )


class _Docs(AgentState[Any]):
    docs: NotRequired[Annotated[list[str], operator.add]]


def _command_lookup() -> BaseTool:
    def lookup(
        query: str, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command[Any]:
        return Command(
            update={
                "messages": [
                    ToolMessage(f"result for {query}", tool_call_id=tool_call_id),
                    HumanMessage(f"rows for {query}"),
                ],
                "docs": [f"rows for {query}"],
            }
        )

    return StructuredTool.from_function(func=lookup, name="lookup", description="x")


@pytest.mark.parametrize("returns_command", [False, True], ids=["message", "command"])
def test_streamed_state_events_never_show_a_held_tool_result(
    monkeypatch: pytest.MonkeyPatch, returns_command: bool
) -> None:
    _service(monkeypatch, {"result for"})
    runtime = (
        _runtime(GuardrailScope.TOOL, _POST, _command_lookup(), _Docs)
        if returns_command
        else _runtime(GuardrailScope.TOOL, _POST)
    )

    held = asyncio.run(_state_events(runtime, {"messages": [("user", "hi")]}))
    rejected = asyncio.run(
        _state_events(
            runtime,
            {_pending_interrupt(runtime): Task(action="Reject", data={"Reason": "no"})},
            UiPathExecuteOptions(resume=True),
        )
    )
    next_run = asyncio.run(_state_events(runtime, {"messages": [("user", "again")]}))

    for events in (held, rejected, next_run):
        shown = _shown(events)
        assert "result for q" not in shown
        assert "rows for q" not in shown
        assert GUARDRAIL_STATE_KEY not in shown


def _pending_interrupt(runtime: UiPathLangGraphRuntime) -> str:
    config: Any = {"configurable": {"thread_id": runtime.runtime_id}}
    state = runtime.graph.get_state(config, subgraphs=True)
    (pending,) = [i.id for task in state.tasks for i in task.interrupts]
    return pending


def test_a_breakpoint_never_shows_a_held_tool_result() -> None:
    runtime = _runtime(GuardrailScope.TOOL, _POST)
    held = {"held:c1": {"content": "result for q"}}
    snapshot = StateSnapshot(
        values={"messages": [], GUARDRAIL_STATE_KEY: held},
        next=("tools",),
        config={},
        metadata=None,
        created_at=None,
        parent_config=None,
        tasks=(),
        interrupts=(),
    )

    result = runtime._create_breakpoint_result(snapshot)

    assert GUARDRAIL_STATE_KEY not in result.current_state


class _Answer(BaseModel):
    text: str


def test_a_streamed_redaction_keeps_the_structured_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _service(monkeypatch, {"@"})
    answer = AIMessage(
        "mail a@b.com",
        tool_calls=[{"name": "_Answer", "args": {"text": "done"}, "id": "s1"}],
    )
    graph = create_agent(
        _Model(disable_streaming=True, messages=iter([answer])),
        tools=[],
        response_format=ToolStrategy(_Answer),
        middleware=_redacting(GuardrailScope.AGENT, _POST),
        checkpointer=InMemorySaver(),
    )
    runtime = UiPathLangGraphRuntime(
        graph=graph, runtime_id=str(uuid4()), storage=_Storage()
    )

    result = asyncio.run(_streamed(runtime, {"messages": [("user", "hi")]}))

    output: Any = result.output or {}
    assert output.get("structured_response") == {"text": "done"}
    assert _last_text(result) == "mail a at b.com"


def _resumed_after_an_agent_output_review(
    monkeypatch: pytest.MonkeyPatch, runtime: UiPathLangGraphRuntime
) -> UiPathRuntimeResult:
    _service(monkeypatch, {"all done"})
    first = asyncio.run(_streamed(runtime, {"messages": [("user", "hi")]}))
    (interrupt_id,) = list(first.output or {})
    _service(monkeypatch, set())
    return asyncio.run(
        _streamed(
            runtime,
            {interrupt_id: Task(action="Approve", data={})},
            UiPathExecuteOptions(resume=True),
        )
    )


def _texts(output: Any) -> list[Any]:
    return [
        m.get("content") if isinstance(m, dict) else m.content
        for m in output.get("messages") or []
    ]


def test_a_streamed_resume_that_only_runs_a_guardrail_outputs_only_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime(GuardrailScope.AGENT, _POST)

    resumed = _resumed_after_an_agent_output_review(monkeypatch, runtime)

    assert _texts(resumed.output or {}) == ["all done"]


def test_a_streamed_resume_never_outputs_the_guardrail_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime(GuardrailScope.AGENT, _POST)

    async def final_values(graph_config: Any) -> dict[str, Any]:
        return {GUARDRAIL_STATE_KEY: {"held:c1": {"content": "secret"}}, "notes": "x"}

    monkeypatch.setattr(runtime, "_final_values", final_values)

    resumed = _resumed_after_an_agent_output_review(monkeypatch, runtime)

    assert resumed.output == {"notes": "x"}


class _WithGuardrailState(TypedDict):
    messages: Annotated[list[Any], add_messages]
    uipath_guardrail_output_actions: dict[str, Any]


def test_a_streamed_run_never_outputs_the_guardrail_state_a_node_wrote() -> None:
    def worker(state: _WithGuardrailState) -> dict[str, Any]:
        return {
            "messages": [AIMessage("done")],
            GUARDRAIL_STATE_KEY: {"held:c1": {"content": "secret"}},
        }

    builder = StateGraph(_WithGuardrailState)
    builder.add_node("worker", worker)
    builder.add_edge(START, "worker")
    builder.add_edge("worker", END)
    runtime = UiPathLangGraphRuntime(
        graph=builder.compile(checkpointer=InMemorySaver()),
        runtime_id=str(uuid4()),
        storage=_Storage(),
    )

    result = asyncio.run(_streamed(runtime, {"messages": [("user", "hi")]}))

    assert GUARDRAIL_STATE_KEY not in (result.output or {})
    assert _texts(result.output or {}) == ["done"]


async def _run(
    runtime: UiPathLangGraphRuntime, streamed: bool, graph_input: Any, options: Any
) -> UiPathRuntimeResult:
    if streamed:
        return await _streamed(runtime, graph_input, options)
    return await runtime.execute(graph_input, options=options)


@pytest.mark.parametrize("streamed", [True, False], ids=["stream", "execute"])
def test_a_rejected_escalation_ends_the_run_with_a_guardrail_violation(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    _service(monkeypatch, {"all done"})
    runtime = _runtime(GuardrailScope.AGENT, _POST)
    asyncio.run(_run(runtime, streamed, {"messages": [("user", "hi")]}, None))
    reject = Task(action="Reject", data={"Reason": "AL-771 reviewer reason"})

    with pytest.raises(AgentRuntimeError) as exc_info:
        asyncio.run(
            _run(
                runtime,
                streamed,
                {_pending_interrupt(runtime): reject},
                UiPathExecuteOptions(resume=True),
            )
        )

    error = exc_info.value.error_info
    assert error.code == "AGENT_RUNTIME.TERMINATION_GUARDRAIL_VIOLATION"
    assert "AL-771 reviewer reason" in error.detail
    assert isinstance(exc_info.value.__cause__, GuardrailBlockException)
