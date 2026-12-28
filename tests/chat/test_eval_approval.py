"""A tool that needs approval, in an evaluation where nobody can give it."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from uipath.agent.models.agent import AgentClientSideToolResourceConfig
from uipath.eval.mocks import SimulationConfig, build_mocking_context, mockable
from uipath.eval.mocks._mock_context import mocker_context, mocking_context
from uipath.eval.mocks._mocker import UiPathNoMockFoundError
from uipath.runtime import UiPathRuntimeContext

from uipath_langchain._utils._eval_run import eval_run
from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.types import AgentGraphConfig, AgentGraphState
from uipath_langchain.agent.tools.client_side_tool import (
    available_client_side_tools,
    create_client_side_tool,
)
from uipath_langchain.chat.hitl import requires_approval
from uipath_langchain.runtime.factory import UiPathLangGraphRuntimeFactory
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

ran: list[str] = []


@requires_approval
def delete_order(order_id: str) -> str:
    """Delete an order."""
    ran.append(order_id)
    return "deleted"


@requires_approval(name="remove_order", description="Remove an order.")  # type: ignore[operator]
@mockable()
def delete_order_mockable(order_id: str) -> str:
    """Delete an order."""
    ran.append(order_id)
    return "deleted"


show_map = create_client_side_tool(
    AgentClientSideToolResourceConfig(
        name="show_map",
        description="Show a map",
        input_schema={"type": "object", "properties": {"order_id": {"type": "string"}}},
        output_schema=None,
    )
)


@pytest.fixture(autouse=True)
def _clean() -> None:
    ran.clear()


@pytest.fixture
def eval_job() -> Iterator[None]:
    token = eval_run.set(True)
    yield
    eval_run.reset(token)


@contextmanager
def simulating(name: str, answer: Any = "simulated") -> Iterator[None]:
    async def respond(func: Any, params: dict[str, Any], invocation: Any) -> Any:
        if params["name"] == name:
            return answer
        raise UiPathNoMockFoundError()

    config = SimulationConfig.model_validate({"components": [{"componentId": name}]})
    context = mocking_context.set(build_mocking_context(config))
    mocker = mocker_context.set(AsyncMock(response=respond))
    try:
        yield
    finally:
        mocker_context.reset(mocker)
        mocking_context.reset(context)


def graph_with(node: Any) -> Any:
    graph = StateGraph(AgentGraphState)
    graph.add_node("tool", node)
    graph.add_edge(START, "tool")
    graph.add_edge("tool", END)
    return graph.compile(checkpointer=InMemorySaver())


def asking_for(tool: Any) -> dict[str, Any]:
    call = {"name": tool.name, "args": {"order_id": "7"}, "id": "c1"}
    return {"messages": [AIMessage(content="", tool_calls=[call])]}


THREAD: RunnableConfig = {"configurable": {"thread_id": "t"}}


async def call(tool: Any) -> dict[str, Any]:
    # A coded agent's graph runs its tools with LangGraph's own node.
    return await graph_with(ToolNode([tool])).ainvoke(asking_for(tool), THREAD)


async def test_simulated_tool_does_not_wait(eval_job: None) -> None:
    with simulating("delete_order"):
        result = await call(delete_order)

    assert "__interrupt__" not in result
    assert result["messages"][-1].content == "simulated"
    assert ran == []


@pytest.mark.parametrize("name", ["remove_order", "delete_order_mockable"])
async def test_simulated_by_tool_name_or_function_name(
    eval_job: None, name: str
) -> None:
    with simulating(name):
        result = await call(delete_order_mockable)

    assert result["messages"][-1].content == "simulated"
    assert ran == []


@pytest.mark.parametrize("tool", [delete_order, delete_order_mockable])
async def test_tool_that_is_not_simulated_ends_the_run(
    eval_job: None, tool: BaseTool
) -> None:
    with simulating("another_tool"):
        with pytest.raises(AgentRuntimeError) as error:
            await call(tool)

    assert (
        f"{tool.name} needs approval, so it can't run in an evaluation. Simulate it in the dataset."
        in str(error.value)
    )
    assert ran == []


async def test_outside_an_evaluation_a_tool_waits_for_approval() -> None:
    with simulating("delete_order"):
        result = await call(delete_order)

    assert len(result["__interrupt__"]) == 1
    assert ran == []


async def test_simulated_client_side_tool_answers(eval_job: None) -> None:
    # The app registered nothing, which must not refuse a simulated tool.
    token = available_client_side_tools.set(set())
    try:
        with simulating("show_map", {"output": "shown"}):
            result = await call(show_map)
    finally:
        available_client_side_tools.reset(token)

    assert result["messages"][-1].content == "shown"


async def test_client_side_tool_waits_for_the_client_in_a_chat() -> None:
    result = await call(show_map)

    assert len(result["__interrupt__"]) == 1


class ChatModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


def chat_agent(tool: BaseTool) -> Any:
    ask = asking_for(tool)["messages"][0]
    model = ChatModel(messages=iter([ask, AIMessage(content="Here is the map.")]))
    return create_agent(
        model=model,
        tools=[tool],
        messages=[],
        config=AgentGraphConfig(is_conversational=True),
    ).compile(checkpointer=InMemorySaver())


async def test_a_chat_agent_cannot_answer_around_the_missing_simulation() -> None:
    runtime = UiPathLangGraphRuntime(chat_agent(show_map), runtime_id="t", is_eval=True)

    with pytest.raises(AgentRuntimeError, match="Simulate it in the dataset"):
        await runtime.execute({"messages": [HumanMessage("Show me")]})

    assert eval_run.get() is False


@pytest.mark.parametrize("is_eval", [False, True])
async def test_the_runtime_tells_the_tools_that_it_is_an_evaluation(
    is_eval: bool,
) -> None:
    seen: list[bool] = []

    def note(state: AgentGraphState) -> dict[str, Any]:
        seen.append(eval_run.get())
        return {}

    graph = graph_with(note)
    runtime = UiPathLangGraphRuntime(graph, runtime_id="t", is_eval=is_eval)

    await runtime.execute({"messages": []})
    async for _ in runtime.stream({"messages": []}):
        pass

    assert seen == [is_eval, is_eval]
    assert eval_run.get() is False


@pytest.mark.parametrize("command", ["run", "eval"])
async def test_the_factory_takes_it_from_the_runtime_context(
    tmp_path: Path, command: str
) -> None:
    context = UiPathRuntimeContext(
        command=command,
        runtime_dir=str(tmp_path),
        state_file=str(tmp_path / "state.db"),
    )
    seen: list[bool] = []

    class Recording(UiPathLangGraphRuntime):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(kwargs["is_eval"])
            super().__init__(*args, **kwargs)

    factory = UiPathLangGraphRuntimeFactory(context)
    try:
        with patch(
            "uipath_langchain.runtime.factory.UiPathLangGraphRuntime", Recording
        ):
            await factory._create_runtime_instance(
                chat_agent(show_map), runtime_id="t", entrypoint="agent"
            )
    finally:
        await factory.dispose()

    assert seen == [command == "eval"]
