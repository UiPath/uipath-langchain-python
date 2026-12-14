"""A Data Fabric tool's inner graph stays out of the conversation.

The Data Fabric tools run their own LangGraph sub-agent, whose model calls the
inner-only ``execute_sql`` tool. The runtime streams the agent with
``subgraphs=True``, and a low-code agent's tool node is named after its tool, so
the runtime's own ``tools`` namespace filter does not catch the inner graph. Left
untagged, the inner ``execute_sql`` call and result reach the chat, come back as
history, and the outer model calls ``execute_sql`` itself: ROUTING_ERROR
(PC-5248).

These tests run the real handlers in a real tool node through
``UiPathLangGraphRuntime.stream``.
"""

from typing import Annotated, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel
from uipath.runtime.events import UiPathRuntimeMessageEvent

from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.datafabric_tool import datafabric_tool
from uipath_langchain.agent.tools.datafabric_tool.datafabric_tool import (
    DataFabricTextQueryHandler,
)
from uipath_langchain.agent.tools.datafabric_tool.ontology import ontology_tool
from uipath_langchain.agent.tools.datafabric_tool.ontology.ontology_tool import (
    DataFabricOntologyQueryHandler,
)
from uipath_langchain.agent.tools.tool_node import UiPathToolNode
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

TOOL_NAME = "query_entities"
INNER_CALL_ID = "inner-sql-1"
OUTER_CALL_ID = "outer-1"


class _InnerState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = []


def _inner_graph() -> Any:
    """Same shape as the Data Fabric sub-graph: a model that calls execute_sql."""
    inner_llm = FakeMessagesListChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute_sql",
                        "args": {"sql_query": "SELECT COUNT(*) FROM Orders"},
                        "id": INNER_CALL_ID,
                    }
                ],
            )
        ]
    )

    async def inner_llm_node(state: _InnerState) -> dict[str, Any]:
        return {"messages": [await inner_llm.ainvoke(state.messages)]}

    async def inner_tool_node(state: _InnerState) -> dict[str, Any]:
        return {
            "messages": [
                ToolMessage(
                    content="{'records': [{'count': 3}], 'total_count': 1}",
                    name="execute_sql",
                    tool_call_id=INNER_CALL_ID,
                )
            ]
        }

    graph = StateGraph(_InnerState)
    graph.add_node("inner_llm", inner_llm_node)
    graph.add_node("inner_tool", inner_tool_node)
    graph.add_edge(START, "inner_llm")
    graph.add_edge("inner_llm", "inner_tool")
    graph.add_edge("inner_tool", END)
    return graph.compile()


def _text_handler() -> DataFabricTextQueryHandler:
    handler = DataFabricTextQueryHandler(entity_set=[], llm=MagicMock())
    handler._compiled = _inner_graph()
    return handler


def _ontology_handler() -> DataFabricOntologyQueryHandler:
    handler = DataFabricOntologyQueryHandler(ontology_id="onto-1", llm=MagicMock())
    handler._ensure_graph = AsyncMock(return_value=_inner_graph())  # type: ignore[method-assign]
    return handler


def _agent_runtime(handler: Any) -> UiPathLangGraphRuntime:
    """A low-code shaped agent: the tool node is named after its tool."""

    async def query(user_query: str) -> str:
        return await handler(user_query)

    tool = StructuredTool.from_function(
        coroutine=query, name=TOOL_NAME, description="Query the Orders entity."
    )
    outer_llm = FakeMessagesListChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": TOOL_NAME,
                        "args": {"user_query": "how many orders?"},
                        "id": OUTER_CALL_ID,
                    }
                ],
            ),
            AIMessage(content="There are 3 orders."),
        ]
    )

    async def agent(state: AgentGraphState) -> dict[str, Any]:
        return {"messages": [await outer_llm.ainvoke(state.messages)]}

    def route(state: AgentGraphState) -> str:
        last = state.messages[-1]
        return TOOL_NAME if isinstance(last, AIMessage) and last.tool_calls else END

    builder = StateGraph(AgentGraphState)
    builder.add_node("agent", agent)
    builder.add_node(TOOL_NAME, UiPathToolNode(tool))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, [TOOL_NAME, END])
    builder.add_edge(TOOL_NAME, "agent")
    runtime = UiPathLangGraphRuntime(graph=builder.compile())
    runtime._get_graph_input = AsyncMock(  # type: ignore[method-assign]
        return_value={"messages": [HumanMessage(content="how many orders?")]}
    )
    runtime.chat.map_event = AsyncMock(side_effect=lambda message: [message])  # type: ignore[method-assign]
    return runtime


async def _chat_messages(runtime: UiPathLangGraphRuntime) -> list[BaseMessage]:
    return [
        event.payload
        async for event in runtime.stream()
        if isinstance(event, UiPathRuntimeMessageEvent)
    ]


def _calls_execute_sql(message: BaseMessage) -> bool:
    if isinstance(message, AIMessage):
        return any(call["name"] == "execute_sql" for call in message.tool_calls)
    if isinstance(message, ToolMessage):
        return message.tool_call_id == INNER_CALL_ID
    return False


HANDLERS = [
    pytest.param(_text_handler, datafabric_tool, id="entity-set"),
    pytest.param(_ontology_handler, ontology_tool, id="ontology"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("make_handler", "module"), HANDLERS)
async def test_inner_graph_messages_do_not_reach_the_chat(
    make_handler: Any, module: Any
) -> None:
    messages = await _chat_messages(_agent_runtime(make_handler()))

    assert not [m for m in messages if _calls_execute_sql(m)]
    # The agent's own conversation still streams: its tool call, the tool's
    # result and its answer.
    assert any(
        isinstance(m, AIMessage) and [c["name"] for c in m.tool_calls] == [TOOL_NAME]
        for m in messages
    )
    assert any(
        isinstance(m, ToolMessage) and m.tool_call_id == OUTER_CALL_ID for m in messages
    )
    assert any(
        isinstance(m, AIMessage) and m.content == "There are 3 orders."
        for m in messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("make_handler", "module"), HANDLERS)
async def test_untagged_inner_graph_leaks_into_the_chat(
    make_handler: Any, module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: without the tags the inner execute_sql call and result leak."""
    monkeypatch.setattr(module, "config_hiding_inner_graph", lambda: None)

    messages = await _chat_messages(_agent_runtime(make_handler()))

    leaked = [m for m in messages if _calls_execute_sql(m)]
    assert {type(m) for m in leaked} == {AIMessage, ToolMessage}
