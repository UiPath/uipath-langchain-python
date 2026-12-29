"""The advanced agent loop honors the configured iteration budget."""

import asyncio
import json
import operator
from collections import Counter
from collections.abc import Iterator, Sequence
from itertools import chain
from typing import Annotated, Any, NotRequired, cast, get_type_hints
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableConfig, ensure_config
from langchain_core.runnables.config import set_config_context
from langchain_core.tools import BaseTool, tool
from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel
from uipath.agent.models.agent import AdvancedAgentBuiltInToolSettings
from uipath.agent.react import (
    get_forced_answer_prompt,
    get_subagent_forced_answer_prompt,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.advanced.agent import (
    _NO_REPORT,
    _NOT_STARTED_REPORT,
    _SUBAGENT_CALLS_KEY,
    _SUBAGENT_ITERATIONS_KEY,
    _ConversationalSubagentIterationsMiddleware,
    _forced_answer_request,
    _IterationBudget,
    _MaxIterationsMiddleware,
    _PayloadHandlerMiddleware,
    _SubagentIterationsMiddleware,
    _with_subagent_spend,
    create_advanced_agent,
    create_advanced_agent_graph,
    create_conversational_advanced_agent_graph,
)
from uipath_langchain.agent.advanced.built_in_tools import (
    ResolvedBuiltInTools,
    resolve_built_in_tools,
)
from uipath_langchain.agent.advanced.code_interpreter import (
    EVAL_TOOL_NAME,
    build_code_interpreter_middleware,
)
from uipath_langchain.agent.advanced.guardrails._sandbox import SandboxGuardrailLatch
from uipath_langchain.agent.contracts.tool_call_streaming import streams_tool_calls
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    llm_raised_error,
    max_iterations_error,
)


class _Input(BaseModel):
    task: str = ""


class _Output(BaseModel):
    result: str = ""


@tool
def ping(value: str) -> str:
    """Echo the value back."""
    return value


class _ToolCallingFakeModel(GenericFakeChatModel):
    """A fake model that accepts tool bindings, so the real loop can run."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> BaseChatModel:
        return self


_RUNAWAY_CALL_COUNT = 50


def _ping_forever(calls: list[int]) -> Iterator[AIMessage]:
    while True:
        if len(calls) >= _RUNAWAY_CALL_COUNT:
            raise AssertionError(
                f"{len(calls)} model calls: the iteration budget never stopped them"
            )
        calls.append(len(calls) + 1)
        yield AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "ping",
                    "args": {"value": str(len(calls))},
                    "id": f"call-{len(calls)}",
                }
            ],
        )


def _never_stops(calls: list[int]) -> _ToolCallingFakeModel:
    """A model that always asks for another tool call, so only the budget stops it."""
    return _ToolCallingFakeModel(messages=_ping_forever(calls))


def _autonomous_graph(
    model: BaseChatModel,
    max_iterations: int | None,
    built_in_tools: ResolvedBuiltInTools | None = None,
    *,
    tools: Sequence[BaseTool] = (ping,),
    checkpointer: InMemorySaver | None = None,
) -> Any:
    return create_advanced_agent_graph(
        model=model,
        tools=tools,
        system_prompt="sys",
        backend=None,
        response_format=None,
        input_schema=_Input,
        output_schema=_Output,
        build_user_message=lambda args: args.get("task", ""),
        max_iterations=max_iterations,
        built_in_tools=built_in_tools,
    ).compile(checkpointer=checkpointer)


@pytest.mark.asyncio
async def test_autonomous_loop_stops_at_max_iterations() -> None:
    calls: list[int] = []
    graph = _autonomous_graph(_never_stops(calls), max_iterations=3)

    with pytest.raises(AgentRuntimeError) as error:
        await graph.ainvoke({"task": "loop"}, {"recursion_limit": 100})

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert error.value.error_info.title == "Maximum iterations of '3' reached."
    assert error.value.error_info.category == UiPathErrorCategory.USER
    assert len(calls) == 3


def test_no_middleware_without_a_limit() -> None:
    with patch(
        "uipath_langchain.agent.advanced.agent._create_deep_agent",
        return_value=MagicMock(),
    ) as mock_create:
        _autonomous_graph(MagicMock(spec=BaseChatModel), max_iterations=None)

    middleware = mock_create.call_args.kwargs["middleware"]
    assert not any(isinstance(m, _MaxIterationsMiddleware) for m in middleware)


@pytest.mark.asyncio
async def test_conversational_budget_is_per_exchange() -> None:
    """Messages carried in from earlier exchanges do not spend this exchange's budget."""
    calls: list[int] = []
    graph = create_conversational_advanced_agent_graph(
        model=_never_stops(calls),
        tools=[ping],
        system_prompt="sys",
        backend=None,
        max_iterations=2,
    ).compile()

    history: list[Any] = [
        HumanMessage(content="hi", id="u1"),
        AIMessage(content="hello", id="a1"),
        AIMessage(content="still here", id="a2"),
        HumanMessage(content="keep going", id="u2"),
    ]

    await graph.ainvoke({"messages": history}, {"recursion_limit": 100})

    # Two tool-capable calls for this exchange, then the uncounted answer.
    assert len(calls) == 3


def _delegates_then_never_stops(calls: list[int]) -> _ToolCallingFakeModel:
    """A model whose first call delegates to a subagent that then loops forever."""

    def messages() -> Iterator[AIMessage]:
        calls.append(1)
        yield AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "task",
                    "args": {
                        "description": "loop",
                        "subagent_type": "general-purpose",
                    },
                    "id": "delegate",
                }
            ],
        )
        yield from _ping_forever(calls)

    return _ToolCallingFakeModel(messages=messages())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "built_in_tools",
    [
        None,
        resolve_built_in_tools(
            {"read_file": AdvancedAgentBuiltInToolSettings(enabled=True)}
        ),
    ],
    ids=["without_tool_settings", "with_tool_settings"],
)
async def test_subagent_calls_spend_the_turn_budget(
    built_in_tools: ResolvedBuiltInTools | None,
) -> None:
    calls: list[int] = []
    graph = _autonomous_graph(
        _delegates_then_never_stops(calls),
        max_iterations=3,
        built_in_tools=built_in_tools,
    )

    with pytest.raises(AgentRuntimeError) as error:
        await graph.ainvoke({"task": "delegate"}, {"recursion_limit": 100})

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert len(calls) == 3


class _DelegatingModel(_ToolCallingFakeModel):
    """Delegates on the user's request, then asks for another tool call forever.

    ``subagent_answers`` makes the subagent reply on its first call, and
    ``main_answers`` makes the main agent reply once the subagent reported back.
    """

    calls: list[int] = []
    subagent_answers: bool = False
    main_answers: bool = False

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        self.calls.append(1)
        last = messages[-1]
        if isinstance(last, HumanMessage) and last.content == "delegate":
            call: dict[str, Any] = {
                "name": "task",
                "args": {"description": "loop", "subagent_type": "general-purpose"},
            }
        elif (isinstance(last, HumanMessage) and self.subagent_answers) or (
            isinstance(last, ToolMessage) and last.name == "task" and self.main_answers
        ):
            return ChatResult(generations=[ChatGeneration(message=AIMessage("done"))])
        else:
            call = {"name": "ping", "args": {"value": "x"}}
        message = AIMessage(
            content="", tool_calls=[{**call, "id": f"call-{len(self.calls)}"}]
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.mark.asyncio
async def test_budget_is_kept_per_thread() -> None:
    """Concurrent runs sharing a compiled graph each get the whole budget."""
    model = _DelegatingModel(messages=iter([]), calls=[])
    graph = _autonomous_graph(model, max_iterations=3)

    async def run(thread_id: str) -> None:
        with pytest.raises(AgentRuntimeError):
            await graph.ainvoke(
                {"task": "delegate"},
                {"recursion_limit": 100, "configurable": {"thread_id": thread_id}},
            )

    await asyncio.gather(run("a"), run("b"))

    assert len(model.calls) == 6


@pytest.mark.asyncio
async def test_finished_subagent_calls_still_count() -> None:
    """A subagent's calls keep counting after its task call returns."""
    model = _DelegatingModel(messages=iter([]), calls=[], subagent_answers=True)
    graph = _autonomous_graph(model, max_iterations=4)

    with pytest.raises(AgentRuntimeError):
        await graph.ainvoke({"task": "delegate"}, {"recursion_limit": 100})

    assert len(model.calls) == 4


@pytest.mark.asyncio
async def test_each_exchange_gets_a_fresh_subagent_budget() -> None:
    model = _DelegatingModel(
        messages=iter([]), calls=[], subagent_answers=True, main_answers=True
    )
    graph = create_conversational_advanced_agent_graph(
        model=model,
        tools=[ping],
        system_prompt="sys",
        backend=None,
        max_iterations=3,
    ).compile(checkpointer=InMemorySaver())
    config: Any = {"recursion_limit": 100, "configurable": {"thread_id": "chat"}}

    await graph.ainvoke({"messages": [HumanMessage("delegate")]}, config)
    state = await graph.aget_state(config)
    history = [*state.values["messages"], HumanMessage("delegate")]
    await graph.ainvoke({"messages": history}, config)

    assert len(model.calls) == 6


def test_sync_hooks_share_the_budget() -> None:
    """The sync hooks charge the same budget as the async ones."""
    budget = _IterationBudget(max_iterations=3)
    main = _MaxIterationsMiddleware(budget)
    subagent = _SubagentIterationsMiddleware(budget)
    state = {"messages": [HumanMessage("delegate"), AIMessage("", id="a1")]}
    answer = ToolMessage(content="done", tool_call_id="t1")

    def run_subagent(request: Any) -> ToolMessage:
        model_response = ModelResponse(result=[AIMessage("done")])
        first = subagent.wrap_model_call(MagicMock(state={}), lambda _: model_response)
        assert first.command is not None
        second = subagent.wrap_model_call(
            MagicMock(state=first.command.update), lambda _: model_response
        )
        assert second.command is not None
        with pytest.raises(AgentRuntimeError):
            subagent.wrap_model_call(
                MagicMock(state=second.command.update), lambda _: model_response
            )
        return answer

    with patch(
        "uipath_langchain.agent.advanced.agent.get_config",
        return_value={"configurable": {"thread_id": "t"}},
    ):
        response = MagicMock()
        assert (
            main.wrap_model_call(MagicMock(state=state), lambda _: response) is response
        )
        ping_request = MagicMock(tool_call={"name": "ping"}, state=state)
        assert main.wrap_tool_call(ping_request, lambda _: answer) is answer
        task_request = MagicMock(tool_call={"name": "task"}, state=state)
        result = main.wrap_tool_call(task_request, run_subagent)

    assert result == Command(update={"messages": [answer], _SUBAGENT_ITERATIONS_KEY: 2})
    assert budget._running == {}


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_a_subagent_retry_spends_the_turn_budget(use_async: bool) -> None:
    """A model call that returns a stalled reply and its retry spends two calls."""
    budget = _IterationBudget(max_iterations=3)
    main = _MaxIterationsMiddleware(budget)
    subagent = _SubagentIterationsMiddleware(budget)
    state = {"messages": [HumanMessage("delegate"), AIMessage("", id="a1")]}
    answer = ToolMessage(content="done", tool_call_id="t1")
    stalled_then_retried = ModelResponse(
        result=[AIMessage("thinking aloud"), AIMessage("done")]
    )

    def call(request_state: Any) -> Any:
        request = MagicMock(state=request_state)
        if use_async:

            async def handler(_: Any) -> ModelResponse[Any]:
                return stalled_then_retried

            return asyncio.run(subagent.awrap_model_call(request, handler))
        return subagent.wrap_model_call(request, lambda _: stalled_then_retried)

    def run_subagent(request: Any) -> ToolMessage:
        first = call({})
        assert first.command is not None
        with pytest.raises(AgentRuntimeError):
            call(first.command.update)
        return answer

    with patch(
        "uipath_langchain.agent.advanced.agent.get_config",
        return_value={"configurable": {"thread_id": "t"}},
    ):
        task_request = MagicMock(tool_call={"name": "task"}, state=state)
        result = main.wrap_tool_call(task_request, run_subagent)

    assert result == Command(update={"messages": [answer], _SUBAGENT_ITERATIONS_KEY: 2})


def test_subagent_spend_rides_on_any_task_result() -> None:
    message = ToolMessage(content="no such subagent", tool_call_id="t1")

    assert _with_subagent_spend(message, 0) is message
    assert _with_subagent_spend(message, 2) == Command(
        update={"messages": [message], _SUBAGENT_ITERATIONS_KEY: 2}
    )
    with_list_update: Command[Any] = Command(update=[("messages", [message])])
    assert _with_subagent_spend(with_list_update, 2) is with_list_update


def test_parallel_state_updates_sum_subagent_iterations() -> None:
    schema = _MaxIterationsMiddleware(_IterationBudget(5)).state_schema
    builder = StateGraph(schema)
    builder.add_node("first", lambda state: {_SUBAGENT_ITERATIONS_KEY: 2})
    builder.add_node("second", lambda state: {_SUBAGENT_ITERATIONS_KEY: 3})
    builder.add_edge(START, "first")
    builder.add_edge(START, "second")

    result = builder.compile().invoke({"messages": []})

    assert result[_SUBAGENT_ITERATIONS_KEY] == 5


def _delegate(*task_ids: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "id": task_id,
                "args": {"description": task_id, "subagent_type": "general-purpose"},
            }
            for task_id in task_ids
        ],
    )


class _RecordSpend(AgentMiddleware[AgentState[Any], Any]):
    def __init__(self) -> None:
        self.totals: list[int | None] = []

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self.totals.append(request.state.get(_SUBAGENT_ITERATIONS_KEY))
        return await handler(request)


@pytest.mark.asyncio
async def test_parallel_tasks_both_report_to_the_main_agent() -> None:
    model = _ToolCallingFakeModel(
        messages=iter([_delegate("first", "second"), "done", "done", "final answer"])
    )
    main = _RecordSpend()
    graph = create_advanced_agent(model, max_iterations=5, middleware=[main])

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]})

    tasks = [
        message.tool_call_id
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == "task"
    ]
    assert sorted(tasks) == ["first", "second"]
    assert main.totals[1:] == [2]
    assert result["messages"][-1].content == "final answer"
    assert isinstance(graph.channels[_SUBAGENT_ITERATIONS_KEY], BinaryOperatorAggregate)


@pytest.mark.asyncio
async def test_parallel_tasks_with_staggered_model_calls_sum_to_three() -> None:
    first_returned = asyncio.Event()

    class SignalFirstTask(AgentMiddleware[AgentState[Any], Any]):
        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            result = await handler(request)
            if request.tool_call["id"] == "first":
                first_returned.set()
            return result

    class WaitForFirstTask(AgentMiddleware[AgentState[Any], Any]):
        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            if request.messages[-1].content == "second":
                await first_returned.wait()
            return await handler(request)

    call_ping = AIMessage(
        content="", tool_calls=[{"name": "ping", "id": "echo", "args": {"value": "x"}}]
    )
    model = _ToolCallingFakeModel(
        messages=iter(
            [
                _delegate("first", "second"),
                "first result",
                call_ping,
                "second result",
                "final answer",
            ]
        )
    )
    graph = create_advanced_agent(
        model,
        tools=[ping],
        max_iterations=5,
        middleware=[SignalFirstTask()],
        subagent_middleware=[WaitForFirstTask()],
    )

    async with asyncio.timeout(10):
        states = [
            state
            async for state in graph.astream(
                {"messages": [HumanMessage("delegate")]}, stream_mode="values"
            )
        ]

    assert states[-1][_SUBAGENT_ITERATIONS_KEY] == 3
    assert states[-1]["messages"][-1].content == "final answer"


def _sequential_delegations() -> Iterator[AIMessage]:
    yield _delegate("first")
    yield AIMessage("first result")
    yield _delegate("second")
    yield AIMessage("second result")


@pytest.mark.asyncio
async def test_sequential_tasks_accumulate_in_main_model_requests() -> None:
    model = _ToolCallingFakeModel(
        messages=chain(_sequential_delegations(), [AIMessage("final answer")])
    )
    main = _RecordSpend()
    graph = create_advanced_agent(model, max_iterations=5, middleware=[main])

    await graph.ainvoke({"messages": [HumanMessage("delegate")]})

    assert main.totals[1:] == [1, 2]


@pytest.mark.asyncio
async def test_sequential_tasks_count_toward_the_autonomous_budget() -> None:
    calls: list[int] = []

    def messages() -> Iterator[AIMessage]:
        for response in _sequential_delegations():
            calls.append(len(calls) + 1)
            yield response
        yield from _ping_forever(calls)

    graph = _autonomous_graph(
        _ToolCallingFakeModel(messages=messages()), max_iterations=5
    )

    with pytest.raises(AgentRuntimeError) as error:
        await graph.ainvoke({"task": "delegate"}, {"recursion_limit": 100})

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert len(calls) == 5


class _SubagentSpendState(AgentState[Any]):
    uipath__subagent_iterations: NotRequired[int]


class _RecordSubagentSpend(_RecordSpend):
    state_schema = _SubagentSpendState


@pytest.mark.asyncio
async def test_second_subagent_cannot_see_main_agent_spend() -> None:
    model = _ToolCallingFakeModel(
        messages=chain(_sequential_delegations(), [AIMessage("final answer")])
    )
    main = _RecordSpend()
    subagent = _RecordSubagentSpend()
    graph = create_advanced_agent(
        model, max_iterations=5, middleware=[main], subagent_middleware=[subagent]
    )

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]})

    assert main.totals[1] == 1
    assert subagent.totals == [None, None]
    assert _SUBAGENT_ITERATIONS_KEY not in result


def test_subagent_spend_is_private_in_public_schemas() -> None:
    schema = _MaxIterationsMiddleware(_IterationBudget(5)).state_schema
    annotation = get_type_hints(schema, include_extras=True)[_SUBAGENT_ITERATIONS_KEY]
    graph = create_advanced_agent(
        _ToolCallingFakeModel(messages=iter([])), max_iterations=5
    )

    assert _SUBAGENT_ITERATIONS_KEY not in graph.get_input_jsonschema()["properties"]
    assert _SUBAGENT_ITERATIONS_KEY not in graph.get_output_jsonschema()["properties"]
    assert annotation == NotRequired[Annotated[int, PrivateStateAttr, operator.add]]


@tool
def ask() -> str:
    """Ask for approval before continuing."""
    return interrupt("continue?")


def _ping_call(number: int) -> AIMessage:
    return AIMessage(
        "", tool_calls=[{"name": "ping", "args": {"value": "x"}, "id": f"p{number}"}]
    )


class _TaskScriptModel(_ToolCallingFakeModel):
    """Select each task's next response from its checkpointed message history."""

    scripts: dict[str, list[AIMessage]]
    calls: list[str] = []

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        task = next(m.text for m in reversed(messages) if isinstance(m, HumanMessage))
        self.calls.append(task)
        index = sum(isinstance(m, AIMessage) for m in messages)
        script = self.scripts[task]
        response = script[index] if index < len(script) else _ping_call(index + 1)
        return ChatResult(generations=[ChatGeneration(message=response)])


def _sibling_graph(saver: InMemorySaver) -> tuple[Any, _TaskScriptModel]:
    model = _TaskScriptModel(
        messages=iter([]),
        scripts={
            "delegate": [_delegate("Y", "X")],
            "Y": [*(_ping_call(n) for n in range(1, 6)), AIMessage("Y done")],
            "X": [AIMessage("", tool_calls=[{"name": "ask", "args": {}, "id": "a"}])],
        },
    )
    return _autonomous_graph(model, 10, tools=[ping, ask], checkpointer=saver), model


_TURN: RunnableConfig = {"recursion_limit": 100, "configurable": {"thread_id": "t"}}


async def _suspend_siblings(saver: InMemorySaver) -> tuple[Any, _TaskScriptModel]:
    graph, model = _sibling_graph(saver)
    result = await graph.ainvoke({"task": "delegate"}, _TURN)
    assert [i.value for i in result["__interrupt__"]] == ["continue?"]
    assert Counter(model.calls) == {"delegate": 1, "X": 1, "Y": 6}
    return graph, model


@pytest.mark.asyncio
async def test_resumed_turn_keeps_the_spend_of_parallel_subagents() -> None:
    saver = InMemorySaver()
    _, first_model = await _suspend_siblings(saver)
    resumed, model = _sibling_graph(saver)

    with pytest.raises(AgentRuntimeError) as error:
        await resumed.ainvoke(Command(resume="yes"), _TURN)

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert model.calls == ["X", "X"]
    assert len(first_model.calls) + len(model.calls) == 10


@pytest.mark.asyncio
async def test_a_paused_sibling_keeps_the_finished_siblings_spend() -> None:
    graph, _ = await _suspend_siblings(InMemorySaver())

    (inner,) = (await graph.aget_state(_TURN, subgraphs=True)).tasks

    assert inner.state.values[_SUBAGENT_ITERATIONS_KEY] == 6


@pytest.mark.asyncio
async def test_resume_after_a_subagent_answer_still_charges_its_call() -> None:
    class ReviewAnswer(AgentMiddleware[AgentState[Any], Any]):
        def after_model(self, state: AgentState[Any], runtime: Any) -> None:
            interrupt(state["messages"][-1].content)

    saver = InMemorySaver()

    def build() -> tuple[Any, _TaskScriptModel]:
        model = _TaskScriptModel(
            messages=iter([]),
            scripts={
                "delegate": [_delegate("first"), _delegate("second")],
                "first": [AIMessage("first answer")],
            },
        )
        graph = create_advanced_agent(
            model,
            max_iterations=3,
            subagents=[
                {
                    "name": "general-purpose",
                    "description": "Answer the delegated request.",
                    "system_prompt": "Answer the request.",
                    "middleware": [ReviewAnswer()],
                }
            ],
        )
        graph.checkpointer = saver
        return graph, model

    graph, first_model = build()
    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)
    assert [i.value for i in result["__interrupt__"]] == ["first answer"]
    assert first_model.calls == ["delegate", "first"]

    resumed, model = build()
    with pytest.raises(AgentRuntimeError) as error:
        await resumed.ainvoke(Command(resume="approved"), _TURN)

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert model.calls == ["delegate"]


# ---------------------------------------------------------------------------
# Spent conversational turns
# ---------------------------------------------------------------------------


class _RecordRequests(AgentMiddleware[AgentState[Any], Any]):
    """Sees the request after the budget middleware overrides it."""

    def __init__(self) -> None:
        self.requests: list[Any] = []

    async def awrap_model_call(self, request: Any, handler: Any) -> ModelResponse[Any]:
        self.requests.append(request)
        return await handler(request)


def _conversational_graph(
    model: BaseChatModel,
    max_iterations: int,
    middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    subagents: Any = None,
    checkpointer: InMemorySaver | None = None,
    subagent_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
) -> Any:
    return create_conversational_advanced_agent_graph(
        model=model,
        tools=[ping],
        system_prompt="sys",
        backend=None,
        max_iterations=max_iterations,
        middleware=middleware,
        subagents=subagents,
        subagent_middleware=subagent_middleware,
    ).compile(checkpointer=checkpointer)


@pytest.mark.asyncio
async def test_a_spent_turn_answers_instead_of_raising() -> None:
    calls: list[int] = []

    result = await _conversational_graph(_never_stops(calls), 2).ainvoke(
        {"messages": [HumanMessage("hi")]}, {"recursion_limit": 100}
    )

    assert len(calls) == 3
    assert result["uipath__agent_response_messages"]


@pytest.mark.asyncio
async def test_the_answer_is_an_extra_uncounted_call() -> None:
    """A limit of N buys N tool-capable calls, then the answer."""
    for limit in (1, 2, 4):
        calls: list[int] = []
        await _conversational_graph(_never_stops(calls), limit).ainvoke(
            {"messages": [HumanMessage("hi")]}, {"recursion_limit": 100}
        )
        assert len(calls) == limit + 1


@pytest.mark.asyncio
async def test_the_answer_call_asks_for_a_reply_without_tool_calling() -> None:
    probe = _RecordRequests()
    calls: list[int] = []

    await _conversational_graph(_never_stops(calls), 2, [probe]).ainvoke(
        {"messages": [HumanMessage("hi")]}, {"recursion_limit": 100}
    )

    answer = probe.requests[-1]
    assert answer.messages[-1].text == get_forced_answer_prompt()
    assert answer.tool_choice == "none"
    # Same tools as the previous call.
    bound = [t.name for t in answer.tools if isinstance(t, BaseTool)]
    assert bound == [
        t.name for t in probe.requests[-2].tools if isinstance(t, BaseTool)
    ]
    assert "ping" in bound
    assert all(
        get_forced_answer_prompt() not in request.messages[-1].text
        for request in probe.requests[:-1]
    )


@pytest.mark.asyncio
async def test_the_instruction_is_not_persisted() -> None:
    """transform_output emits the exchange, so the instruction must not be in it."""
    calls: list[int] = []

    result = await _conversational_graph(_never_stops(calls), 2).ainvoke(
        {"messages": [HumanMessage("hi")]}, {"recursion_limit": 100}
    )

    emitted = str(result["uipath__agent_response_messages"])
    assert get_forced_answer_prompt() not in emitted


@pytest.mark.asyncio
async def test_tool_calls_on_the_answer_are_dropped() -> None:
    """_never_stops always calls a tool, as Converse can despite "none"."""
    calls: list[int] = []
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "t"}, "recursion_limit": 100}
    graph = _conversational_graph(_never_stops(calls), 2, checkpointer=saver)

    await graph.ainvoke({"messages": [HumanMessage("hi")]}, config)

    messages = graph.get_state(config).values["messages"]
    last = [m for m in messages if isinstance(m, AIMessage)][-1]
    assert not last.tool_calls


class _StreamingToolCallingModel(_ToolCallingFakeModel):
    """Streams each reply as one chunk, tool calls included, as a provider does."""

    def _stream(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        reply = next(self.messages)
        assert isinstance(reply, AIMessage)
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=reply.content,
                tool_call_chunks=[
                    {
                        "name": call["name"],
                        "args": json.dumps(call["args"]),
                        "id": call["id"],
                        "index": index,
                    }
                    for index, call in enumerate(reply.tool_calls)
                ],
            )
        )


@pytest.mark.asyncio
async def test_the_answer_call_does_not_stream_tool_calls() -> None:
    """A tool call on the answer is dropped, so the chat must never see it start.

    The mark rides on the model the request carries, and reaches the chat stream.
    Earlier calls of the turn keep announcing theirs.
    """
    calls: list[int] = []
    graph = _conversational_graph(
        _StreamingToolCallingModel(messages=_ping_forever(calls)), 2
    )
    streamed: dict[Any, bool] = {}

    async for _, (message, metadata) in graph.astream(
        {"messages": [HumanMessage("hi")]},
        {"recursion_limit": 100},
        stream_mode="messages",
        subgraphs=True,
    ):
        if isinstance(message, AIMessage):
            streamed.setdefault(message.id, streams_tool_calls(metadata))

    assert len(calls) == 3
    assert list(streamed.values()) == [True, True, False]


@pytest.mark.asyncio
async def test_autonomous_turns_never_answer() -> None:
    calls: list[int] = []

    with pytest.raises(AgentRuntimeError) as error:
        await _autonomous_graph(_never_stops(calls), 2).ainvoke({"task": "go"})

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert len(calls) == 2


class _ReportsWhenAsked(_ToolCallingFakeModel):
    """Delegates, then calls ping until an instruction says to reply in text."""

    calls: list[str] = []

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        last = messages[-1]
        said = last.text if isinstance(last, HumanMessage) else ""
        if said == get_subagent_forced_answer_prompt():
            self.calls.append("report")
            reply = AIMessage("Checked vendors A and B; C is left.")
        elif said == get_forced_answer_prompt():
            self.calls.append("answer")
            reply = AIMessage("A and B are checked. Want me to look at C?")
        else:
            delegating = said == "delegate"
            self.calls.append("delegate" if delegating else "ping")
            call: dict[str, Any] = (
                {
                    "name": "task",
                    "args": {
                        "description": "compare vendors",
                        "subagent_type": "general-purpose",
                    },
                }
                if delegating
                else {"name": "ping", "args": {"value": "x"}}
            )
            reply = AIMessage(
                content="", tool_calls=[{**call, "id": f"call-{len(self.calls)}"}]
            )
        return ChatResult(generations=[ChatGeneration(message=reply)])


_GENERAL_PURPOSE = [
    {
        "name": "general-purpose",
        "description": "Delegate work.",
        "system_prompt": "Do the work.",
    }
]


@pytest.mark.asyncio
async def test_a_subagent_out_of_budget_reports_and_the_main_agent_answers() -> None:
    """The refused subagent call becomes its report, and the main agent answers."""
    model = _ReportsWhenAsked(messages=iter([]), calls=[])
    saver = InMemorySaver()
    config: Any = {"configurable": {"thread_id": "t"}, "recursion_limit": 100}
    graph = _conversational_graph(
        model, 2, subagents=_GENERAL_PURPOSE, checkpointer=saver
    )

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, config)

    # The subagent's report and the main answer are both uncounted extras.
    assert model.calls == ["delegate", "ping", "report", "answer"]
    messages = graph.get_state(config).values["messages"]
    [report] = [m for m in messages if isinstance(m, ToolMessage)]
    assert report.name == "task"
    assert report.text == "Checked vendors A and B; C is left."
    assert report.status != "error"
    emitted = str(result["uipath__agent_response_messages"])
    assert "Want me to look at C?" in emitted
    assert get_subagent_forced_answer_prompt() not in emitted


@pytest.mark.asyncio
async def test_the_subagent_report_call_suppresses_tool_calling() -> None:
    probe = _RecordRequests()
    model = _ReportsWhenAsked(messages=iter([]), calls=[])

    await _conversational_graph(
        model, 2, subagents=_GENERAL_PURPOSE, subagent_middleware=[probe]
    ).ainvoke({"messages": [HumanMessage("delegate")]}, {"recursion_limit": 100})

    report = probe.requests[-1]
    assert report.messages[-1].text == get_subagent_forced_answer_prompt()
    assert report.tool_choice == "none"
    bound = [t.name for t in report.tools if isinstance(t, BaseTool)]
    assert bound == [
        t.name for t in probe.requests[-2].tools if isinstance(t, BaseTool)
    ]


@pytest.mark.asyncio
async def test_a_subagent_report_that_calls_a_tool_still_ends_the_turn() -> None:
    """A report that only calls tools is stripped, and the main agent answers."""
    calls: list[int] = []

    result = await _conversational_graph(
        _delegates_then_never_stops(calls), 2, subagents=_GENERAL_PURPOSE
    ).ainvoke({"messages": [HumanMessage("delegate")]}, {"recursion_limit": 100})

    # The delegating call, the subagent's one call, its report, then the answer.
    assert len(calls) == 4
    assert result["uipath__agent_response_messages"]


def _subagent_request() -> ModelRequest[Any]:
    return ModelRequest(
        model=GenericFakeChatModel(messages=iter([])),
        messages=[HumanMessage("compare vendors")],
        tools=[ping],
        tool_choice=None,
        response_format=None,
        model_settings={},
        state=cast(Any, {}),
    )


def test_a_refused_subagent_call_becomes_its_report() -> None:
    """The sync path: the refused call is replaced, not retried, and uncounted."""
    middleware = _ConversationalSubagentIterationsMiddleware(_IterationBudget(2))
    sent: list[ModelRequest[Any]] = []

    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        sent.append(request)
        # A tool call the strip must drop.
        return ModelResponse(
            result=[
                AIMessage(
                    content="Checked A; B is left.",
                    tool_calls=[{"name": "ping", "args": {"value": "x"}, "id": "c1"}],
                )
            ]
        )

    request = _subagent_request().override(state=cast(Any, {_SUBAGENT_CALLS_KEY: 1}))
    with patch.object(middleware, "_spend", side_effect=max_iterations_error(2)):
        response = middleware.wrap_model_call(request, handler)

    [report] = sent
    assert report.messages[-1].text == get_subagent_forced_answer_prompt()
    assert report.tool_choice == "none"
    [reply] = response.model_response.result
    assert isinstance(reply, AIMessage)
    assert reply.text == "Checked A; B is left."
    assert not reply.tool_calls
    assert response.command is None


@pytest.mark.parametrize(
    "report", [_ping_call(1), AIMessage("")], ids=["tool_call", "empty"]
)
def test_a_subagent_report_without_text_returns_fixed_text(report: AIMessage) -> None:
    budget = _IterationBudget(2)
    middleware = _ConversationalSubagentIterationsMiddleware(budget)
    request = _subagent_request().override(state=cast(Any, {_SUBAGENT_CALLS_KEY: 1}))

    def report_text() -> str:
        with budget.task_call(1):
            response = middleware.wrap_model_call(
                request,
                lambda sent: _PayloadHandlerMiddleware().wrap_model_call(
                    sent, lambda _: ModelResponse(result=[report])
                ),
            )
        [reply] = response.model_response.result
        return reply.text

    with set_config_context(_TURN) as context:
        assert context.run(report_text) == _NO_REPORT


def test_a_rejected_subagent_report_still_fails() -> None:
    middleware = _ConversationalSubagentIterationsMiddleware(_IterationBudget(2))
    request = _subagent_request().override(state=cast(Any, {_SUBAGENT_CALLS_KEY: 1}))
    rejected = AgentRuntimeError(
        code=AgentRuntimeErrorCode.LLM_INVALID_RESPONSE,
        title="The report was rejected.",
        detail="detail",
    )

    with (
        patch.object(middleware, "_spend", side_effect=max_iterations_error(2)),
        pytest.raises(AgentRuntimeError) as error,
    ):
        middleware.wrap_model_call(request, MagicMock(side_effect=rejected))

    assert error.value is rejected


def test_other_subagent_errors_are_not_turned_into_reports() -> None:
    middleware = _ConversationalSubagentIterationsMiddleware(_IterationBudget(2))
    calls: list[int] = []

    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        calls.append(1)
        raise llm_raised_error("stop", "")

    with pytest.raises(AgentRuntimeError) as error:
        middleware.wrap_model_call(_subagent_request(), handler)

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_LLM_RAISED_ERROR"
    assert calls == [1]


def _answer_request_for(model: BaseChatModel) -> Any:
    return _forced_answer_request(
        ModelRequest(
            model=model,
            messages=[HumanMessage("hi")],
            tools=[ping],
            tool_choice=None,
            response_format=None,
            model_settings={},
        ),
        [HumanMessage("hi")],
    )


def test_the_answer_call_suppresses_tool_calling_per_provider() -> None:
    """Most providers take tool_choice "none"."""
    answer = _answer_request_for(GenericFakeChatModel(messages=iter([])))

    assert answer.tool_choice == "none"
    assert "tool_config" not in answer.model_settings


def test_gemini_rides_in_model_settings_rather_than_tool_choice() -> None:
    """Gemini takes a tool_config, which cannot be sent with a tool_choice."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    answer = _answer_request_for(
        ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key="dummy")
    )

    assert answer.tool_choice is None
    assert answer.model_settings["tool_config"] == {
        "function_calling_config": {"mode": "NONE"}
    }


# ---------------------------------------------------------------------------
# Subagent dispatch and iteration spend
# ---------------------------------------------------------------------------


@pytest.fixture
def quickjs() -> None:
    pytest.importorskip("langchain_quickjs", reason="needs the code-interpreter extra")


@pytest.fixture
def interpreter(quickjs: None) -> list[AgentMiddleware[Any, Any]]:
    return build_code_interpreter_middleware([ping])


_EVAL_FAN_OUT = """
await Promise.all([1, 2].map(() =>
    task({description: "loop", subagentType: "general-purpose"})
))
"""
_FINAL_ANSWER = "Finished delegating."
_SUBAGENT_REPORT = "Checked the first vendor. The second remains."


def _eval_call(code: str) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[
            {"name": EVAL_TOOL_NAME, "args": {"code": code}, "id": "eval-call"}
        ],
    )


class _BudgetDelegationModel(_ToolCallingFakeModel):
    """Records the task and tool choice for each actual provider call."""

    delegation: AIMessage
    calls: list[tuple[str, str | None]] = []
    tool_messages: list[ToolMessage] = []
    report_ids: list[str | None] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(tool_choice=kwargs.get("tool_choice"))

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        assert len(self.calls) < _RUNAWAY_CALL_COUNT, (
            "the budget never stopped delegation"
        )
        instruction = next(m for m in messages if isinstance(m, HumanMessage))
        task = instruction.text
        tool_choice = kwargs.get("tool_choice")
        self.calls.append((task, tool_choice))
        if task == "delegate":
            self.tool_messages[:] = [m for m in messages if isinstance(m, ToolMessage)]
            reply = AIMessage(_FINAL_ANSWER) if self.tool_messages else self.delegation
        elif tool_choice == "none":
            self.report_ids.append(instruction.id)
            reply = AIMessage(_SUBAGENT_REPORT)
        elif task == "quick":
            reply = AIMessage("Task finished.")
        else:
            reply = _ping_call(len(self.calls))
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "with_latch", [False, True], ids=["without_latch", "with_latch"]
)
async def test_eval_fan_out_shares_the_conversational_budget(
    interpreter: list[AgentMiddleware[Any, Any]], with_latch: bool
) -> None:
    middleware = [SandboxGuardrailLatch(), *interpreter] if with_latch else interpreter
    model = _BudgetDelegationModel(
        messages=iter([]), delegation=_eval_call(_EVAL_FAN_OUT)
    )
    graph = _conversational_graph(model, 3, middleware, subagents=_GENERAL_PURPOSE)

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    assert sum(task == "delegate" for task, _ in model.calls) == 2
    assert sum(task == "loop" and choice != "none" for task, choice in model.calls) == 2
    assert len(model.report_ids) == len(set(model.report_ids)) <= 2
    assert _FINAL_ANSWER in str(result["uipath__agent_response_messages"])


@pytest.mark.asyncio
async def test_autonomous_budget_raises_even_when_eval_catches_rejection(
    interpreter: list[AgentMiddleware[Any, Any]],
) -> None:
    model = _BudgetDelegationModel(
        messages=iter([]),
        delegation=_eval_call(f'try {{ {_EVAL_FAN_OUT} }} catch (e) {{}} "ok"'),
    )
    graph = create_advanced_agent(
        model, tools=[ping], max_iterations=3, middleware=interpreter
    )

    with pytest.raises(AgentRuntimeError) as error:
        await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert [task for task, _ in model.calls] == ["delegate", "loop", "loop"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "on_refusal", ["", ".catch(() => {})"], ids=["uncaught", "caught"]
)
async def test_eval_budget_refusal_preempts_a_structured_answer(
    interpreter: list[AgentMiddleware[Any, Any]], on_refusal: str
) -> None:
    quick = 'task({description: "quick", subagentType: "general-purpose"})'
    delegation = _eval_call(f'await {quick}; await {quick}{on_refusal}; "ok"')
    delegation.tool_calls.append(
        {
            "name": _Output.__name__,
            "args": {"result": _FINAL_ANSWER},
            "id": "answer-call",
        }
    )
    model = _BudgetDelegationModel(messages=iter([]), delegation=delegation)
    graph = create_advanced_agent(
        model,
        tools=[ping],
        response_format=ToolStrategy(_Output),
        max_iterations=2,
        middleware=interpreter,
    )

    with pytest.raises(AgentRuntimeError) as error:
        await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
    assert [task for task, _ in model.calls] == ["delegate", "quick"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "refused"),
    [
        pytest.param(
            """
            const quick = {description: "quick", subagentType: "general-purpose"};
            const responseSchema = {type: "object", properties: {}};
            const reports = [];
            for (const options of [{}, {}, {}, {responseSchema}]) {
                reports.push(await task({...quick, ...options}));
            }
            reports.join("|")
            """,
            2,
            id="sequential",
        ),
        pytest.param(
            """
            const reports = await Promise.all([...Array(40)].map(() =>
                task({description: "quick", subagentType: "general-purpose"})
            ));
            reports.join("|")
            """,
            38,
            id="wider_than_the_interpreter_concurrency",
        ),
    ],
)
async def test_eval_keeps_finished_results_when_later_dispatches_are_refused(
    interpreter: list[AgentMiddleware[Any, Any]], code: str, refused: int
) -> None:
    model = _BudgetDelegationModel(messages=iter([]), delegation=_eval_call(code))
    graph = _conversational_graph(model, 3, interpreter, subagents=_GENERAL_PURPOSE)

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    [eval_result] = model.tool_messages
    assert eval_result.name == EVAL_TOOL_NAME
    assert eval_result.text.count("Task finished.") == 2
    assert eval_result.text.count(_NOT_STARTED_REPORT) == refused
    assert Counter(task for task, _ in model.calls) == {"delegate": 2, "quick": 2}
    assert _FINAL_ANSWER in str(result["uipath__agent_response_messages"])


@pytest.mark.asyncio
async def test_eval_records_each_completed_dispatch_when_javascript_throws(
    interpreter: list[AgentMiddleware[Any, Any]],
) -> None:
    code = f'{_EVAL_FAN_OUT}; throw new Error("after both tasks");'
    model = _TaskScriptModel(
        messages=iter([]),
        scripts={
            "delegate": [_eval_call(code), AIMessage(_FINAL_ANSWER)],
            "loop": [AIMessage("Task finished.")],
        },
    )
    spend = _RecordSpend()
    graph = create_advanced_agent(
        model, tools=[ping], max_iterations=10, middleware=[spend, *interpreter]
    )

    await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    assert Counter(model.calls) == {"delegate": 2, "loop": 2}
    assert spend.totals[1:] == [2]


@pytest.mark.asyncio
async def test_a_pending_eval_write_is_counted_once_when_a_sibling_opens(
    interpreter: list[AgentMiddleware[Any, Any]],
) -> None:
    holder_open = asyncio.Event()
    eval_saved = asyncio.Event()
    late_started = asyncio.Event()
    held, late = _delegate("hold", "late").tool_calls
    (eval_call,) = _eval_call(_EVAL_FAN_OUT).tool_calls

    class StaggeredSaver(InMemorySaver):
        async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
            metadata = ensure_config().get("metadata", {})
            path = metadata.get("langgraph_path", ())
            # The third tool call must read the eval's already persisted pending write.
            if metadata.get("langgraph_node") == "tools" and path[1:2] == (2,):
                await eval_saved.wait()
            return await super().aget_tuple(config)

        async def aput_writes(
            self,
            config: RunnableConfig,
            writes: Sequence[tuple[str, Any]],
            task_id: str,
            task_path: str = "",
        ) -> None:
            await super().aput_writes(config, writes, task_id, task_path)
            if any(
                isinstance(message, ToolMessage)
                and message.tool_call_id == eval_call["id"]
                for channel, messages in writes
                if channel == "messages"
                for message in messages
            ):
                eval_saved.set()

    class HoldSiblingOpen(AgentMiddleware[AgentState[Any], Any]):
        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            task = request.messages[-1].text
            if task == "hold":
                holder_open.set()
                await late_started.wait()
            elif task == "loop":
                await holder_open.wait()
            elif task == "late":
                late_started.set()
            return await handler(request)

    model = _TaskScriptModel(
        messages=iter([]),
        scripts={
            "delegate": [
                AIMessage("", tool_calls=[held, eval_call, late]),
                AIMessage(_FINAL_ANSWER),
            ],
            "hold": [AIMessage("Holder finished.")],
            "loop": [AIMessage("Eval worker finished.")],
            "late": [AIMessage("Late task finished.")],
        },
    )
    spend = _RecordSpend()
    graph = create_advanced_agent(
        model,
        tools=[ping],
        max_iterations=6,
        middleware=[spend, *interpreter],
        subagent_middleware=[HoldSiblingOpen()],
    )
    graph.checkpointer = StaggeredSaver()

    async with asyncio.timeout(30):
        result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    assert spend.totals[1:] == [4]
    assert result["messages"][-1].text == _FINAL_ANSWER


@pytest.mark.asyncio
async def test_a_schema_subagent_reports_in_text_with_tool_calling_off(
    interpreter: list[AgentMiddleware[Any, Any]],
) -> None:
    code = """
    await Promise.allSettled([task({
        description: "loop",
        subagentType: "general-purpose",
        responseSchema: {
            type: "object",
            properties: {topic: {type: "string"}},
            required: ["topic"]
        }
    })])
    """
    model = _BudgetDelegationModel(messages=iter([]), delegation=_eval_call(code))
    graph = _conversational_graph(model, 2, interpreter, subagents=_GENERAL_PURPOSE)

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    [work_choice, report_choice] = [
        choice for task, choice in model.calls if task == "loop"
    ]
    assert work_choice != "none"
    assert report_choice == "none"
    [eval_result] = model.tool_messages
    assert eval_result.name == EVAL_TOOL_NAME
    assert _SUBAGENT_REPORT in eval_result.text
    assert _FINAL_ANSWER in str(result["uipath__agent_response_messages"])


class _EmptyReportModel(_BudgetDelegationModel):
    """Answers a capped subagent's report call with an empty message."""

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        reports = len(self.report_ids)
        result = super()._generate(messages, *args, **kwargs)
        if len(self.report_ids) == reports:
            return result
        return ChatResult(generations=[ChatGeneration(message=AIMessage(""))])


@pytest.mark.asyncio
@pytest.mark.parametrize("from_eval", [False, True], ids=["direct", "eval"])
async def test_an_empty_subagent_report_returns_fixed_text(
    from_eval: bool, request: pytest.FixtureRequest
) -> None:
    middleware = request.getfixturevalue("interpreter") if from_eval else []
    delegation = (
        _eval_call(_EVAL_FAN_OUT) if from_eval else _delegate("first", "second")
    )
    model = _EmptyReportModel(messages=iter([]), delegation=delegation)
    graph = _conversational_graph(model, 2, middleware, subagents=_GENERAL_PURPOSE)

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    assert len(model.report_ids) == 1
    reports = "".join(message.text for message in model.tool_messages)
    assert reports.count(_NO_REPORT) == 1
    assert reports.count(_NOT_STARTED_REPORT) == 1
    assert _FINAL_ANSWER in str(result["uipath__agent_response_messages"])


@pytest.mark.asyncio
async def test_direct_tasks_refused_before_their_first_call_do_not_report() -> None:
    tasks = ("first", "second", "third", "fourth", "fifth")
    model = _BudgetDelegationModel(messages=iter([]), delegation=_delegate(*tasks))
    graph = _conversational_graph(model, 3, subagents=_GENERAL_PURPOSE)

    result = await graph.ainvoke({"messages": [HumanMessage("delegate")]}, _TURN)

    assert len(model.calls) == 6
    assert sum(task == "delegate" for task, _ in model.calls) == 2
    worked = {
        task for task, choice in model.calls if task in tasks and choice != "none"
    }
    assert len(worked) == 2
    assert Counter(
        task for task, choice in model.calls if task in tasks and choice == "none"
    ) == Counter(worked)

    reports = {message.tool_call_id: message.text for message in model.tool_messages}
    assert reports == {
        task: _SUBAGENT_REPORT if task in worked else _NOT_STARTED_REPORT
        for task in tasks
    }
    assert _FINAL_ANSWER in str(result["uipath__agent_response_messages"])
