"""An MCP tool result that breaks the tool's own ``outputSchema``.

The MCP SDK validates every successful ``tools/call`` result against the
``outputSchema`` the server declared for the tool and raises a plain
``RuntimeError`` when it does not fit -- with the whole schema in its message.
The call went through and the server broke its own contract, so the tool hands
the model a short tool error instead of ending the run (PC-5792).

Driven against a real server over HTTP, so the error is the SDK's own and not a
hand-written imitation of its message: if the SDK rewords it, these tests fail.
The server reproduces the incident: a Test Manager log entry whose ``testCase``
is ``null`` although the schema declares an object.
"""

import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langchain_core.messages.tool import ToolCall, tool_call
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel
from starlette.requests import Request
from starlette.responses import Response
from uipath.agent.models.agent import AgentMcpResourceConfig, AgentMcpTool
from uipath.core.feature_flags import FeatureFlags

from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.types import AgentGraphConfig
from uipath_langchain.agent.tools.mcp import McpClient, create_mcp_tools
from uipath_langchain.agent.tools.mcp.mcp_task_suspension import (
    SUSPENSION_KILL_SWITCH,
)

from .real_server import (
    FOLDER_PATH,
    LEGACY_VERSION,
    SERVER_NAME,
    SERVER_SLUG,
    PinnedVersionServer,
    patched_sdk,
    serve,
)

TOOL_NAME = "Get_test_case_logs_by_test_execution"

INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"executionId": {"type": "string"}},
    "required": ["executionId"],
}

#: The schema's description pads it the way a real one is padded, so a test can
#: tell whether the schema leaked into what the model is shown.
SCHEMA_PADDING = "A log line of a test case execution. " * 100

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": SCHEMA_PADDING,
    "properties": {
        "data": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "testCase": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
                "required": ["id", "testCase"],
            },
        }
    },
    "required": ["data"],
}

#: What the server answered in the incident: a log entry with no test case.
NULL_TEST_CASE = {"data": [{"id": "log-1", "testCase": None}]}

#: Leave ``structuredContent`` out of the result altogether.
OMITTED = object()


class SchemaBreakingServer(PinnedVersionServer):
    """Declare ``TOOL_NAME`` with ``OUTPUT_SCHEMA``, then answer outside it.

    Args:
        structured_content: The ``structuredContent`` every ``tools/call``
            answers with, or ``OMITTED`` to send none.
    """

    def __init__(self, structured_content: Any) -> None:
        super().__init__(LEGACY_VERSION)
        self.structured_content = structured_content
        self.tool_calls = 0

    async def _handle(self, request: Request) -> Response:
        if request.method == "POST":
            body = json.loads(await request.body())
            if body.get("method") == "tools/list":
                return self._result(
                    body["id"],
                    {
                        "tools": [
                            {
                                "name": TOOL_NAME,
                                "description": "Read the logs of a test execution",
                                "inputSchema": INPUT_SCHEMA,
                                "outputSchema": OUTPUT_SCHEMA,
                            }
                        ]
                    },
                )
            if body.get("method") == "tools/call":
                self.tool_calls += 1
                result: dict[str, Any] = {
                    "content": [{"type": "text", "text": "logs"}],
                    "isError": False,
                }
                if self.structured_content is not OMITTED:
                    result["structuredContent"] = self.structured_content
                return self._result(body["id"], result)
        # Starlette keeps the body it has read, so the base class can read it again.
        return await super()._handle(request)


def resource_config() -> AgentMcpResourceConfig:
    return AgentMcpResourceConfig(
        name=SERVER_NAME,
        description="Test Manager MCP server",
        folder_path=FOLDER_PATH,
        slug=SERVER_SLUG,
        available_tools=[
            AgentMcpTool(
                name=TOOL_NAME,
                description="Read the logs of a test execution",
                input_schema=INPUT_SCHEMA,
                output_schema=OUTPUT_SCHEMA,
            )
        ],
    )


async def mcp_tool(client: McpClient) -> BaseTool:
    tools = await create_mcp_tools(resource_config(), client)
    assert len(tools) == 1
    return tools[0]


def read_logs(tool: BaseTool) -> ToolCall:
    """The model's call of the tool, as its tool node passes it on."""
    return tool_call(name=tool.name, args={"executionId": "e-1"}, id="c1")


@pytest.fixture(autouse=True)
def _reset_flags() -> Any:
    FeatureFlags.reset_flags()
    yield
    FeatureFlags.reset_flags()


def assert_short_schema_error(content: Any, detail: str) -> None:
    """The model is told what broke and where, without the schema itself."""
    assert isinstance(content, str)
    assert SERVER_SLUG in content
    assert TOOL_NAME in content
    assert "output schema" in content
    assert detail in content
    assert SCHEMA_PADDING not in content
    assert "Failed validating" not in content
    assert len(content) < 1000


async def test_a_result_that_breaks_the_output_schema_is_a_tool_error() -> None:
    endpoint = SchemaBreakingServer(NULL_TEST_CASE)

    async with serve(endpoint.build_app()) as url:
        with patched_sdk(url):
            client = McpClient(config=resource_config(), protocol_mode="legacy")
            try:
                tool = await mcp_tool(client)
                message = await tool.ainvoke(read_logs(tool))
            finally:
                await client.dispose()

    assert endpoint.tool_calls == 1
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.tool_call_id == "c1"
    assert_short_schema_error(
        message.content, "None is not of type 'object' (at $.data[0].testCase)"
    )


async def test_a_result_without_structured_content_is_a_tool_error() -> None:
    endpoint = SchemaBreakingServer(OMITTED)

    async with serve(endpoint.build_app()) as url:
        with patched_sdk(url):
            client = McpClient(config=resource_config(), protocol_mode="legacy")
            try:
                tool = await mcp_tool(client)
                message = await tool.ainvoke(read_logs(tool))
            finally:
                await client.dispose()

    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert_short_schema_error(
        message.content,
        f"Tool {TOOL_NAME} has an output schema but did not return structured content",
    )


async def test_a_result_that_fits_the_output_schema_is_returned() -> None:
    endpoint = SchemaBreakingServer(
        {"data": [{"id": "log-1", "testCase": {"name": "Login"}}]}
    )

    async with serve(endpoint.build_app()) as url:
        with patched_sdk(url):
            client = McpClient(config=resource_config(), protocol_mode="legacy")
            try:
                tool = await mcp_tool(client)
                message = await tool.ainvoke(read_logs(tool))
            finally:
                await client.dispose()

    assert isinstance(message, ToolMessage)
    assert message.status == "success"


# --- a standard (autonomous) low-code agent: the whole agent graph ----------------


class _StubChatAnthropic(ChatAnthropic):
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


class _Answer(BaseModel):
    answer: str


@pytest.mark.parametrize(
    "suspension_off",
    [False, True],
    ids=["durable-call-path", "plain-call-path"],
)
async def test_a_standard_agent_carries_on_after_a_schema_breaking_result(
    suspension_off: bool,
) -> None:
    """The run is not ended: the model sees the tool error and finishes.

    A standard agent has no error handler around its tool nodes (only a
    conversational one does), so before PC-5792 this run failed with
    AGENT_RUNTIME.UNEXPECTED_ERROR. Inside a graph the MCP tool takes the
    durable path while task suspension is on and the plain one when the
    kill switch is thrown; both are covered.
    """
    if suspension_off:
        FeatureFlags.configure_flags({SUSPENSION_KILL_SWITCH: True})
    endpoint = SchemaBreakingServer(NULL_TEST_CASE)

    async with serve(endpoint.build_app()) as url:
        with patched_sdk(url):
            client = McpClient(config=resource_config(), protocol_mode="legacy")
            try:
                tools = await create_mcp_tools(resource_config(), client)
                tool = tools[0]
                model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
                model.model_details = {}
                model.bind_tools = Mock(return_value=model)
                model.ainvoke = AsyncMock(
                    side_effect=[
                        AIMessage(
                            content="",
                            tool_calls=[
                                create_tool_call(
                                    name=tool.name,
                                    args={"executionId": "e-1"},
                                    id="c1",
                                )
                            ],
                        ),
                        AIMessage(
                            content="",
                            tool_calls=[
                                create_tool_call(
                                    name="end_execution",
                                    args={"answer": "logs unavailable"},
                                    id="c2",
                                )
                            ],
                        ),
                    ]
                )
                graph: Any = create_agent(
                    model,
                    tools,
                    [SystemMessage(content="Read the logs of execution e-1.")],
                    output_schema=_Answer,
                    config=AgentGraphConfig(is_conversational=False),
                ).compile(checkpointer=MemorySaver())

                final = await graph.ainvoke(
                    {}, {"configurable": {"thread_id": "pc-5792"}}
                )
            finally:
                await client.dispose()

    assert final == {"answer": "logs unavailable"}
    assert endpoint.tool_calls == 1
    shown = model.ainvoke.await_args_list[1].args[0][-1]
    assert isinstance(shown, ToolMessage)
    assert shown.status == "error"
    assert shown.tool_call_id == "c1"
    assert_short_schema_error(
        shown.content, "None is not of type 'object' (at $.data[0].testCase)"
    )
