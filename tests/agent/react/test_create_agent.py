"""Tests for create_agent function in agent.py module."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrockConverse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langchain_core.runnables.graph import Edge
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphInterrupt
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field
from uipath.agent.models.agent import (
    AgentIntegrationToolParameter,
    AgentIntegrationToolProperties,
    AgentIntegrationToolResourceConfig,
    AgentInternalAnalyzeFilesToolProperties,
    AgentInternalToolResourceConfig,
    AgentInternalToolType,
)
from uipath.llm_client import UiPathAPIError
from uipath.platform.connections import Connection
from uipath.platform.errors import EnrichedException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.multimodal import FileInfo
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.init_node import create_init_node
from uipath_langchain.agent.react.router import create_route_agent
from uipath_langchain.agent.react.router_conversational import (
    create_route_agent_conversational,
)
from uipath_langchain.agent.react.terminate_node import create_terminate_node
from uipath_langchain.agent.react.tools.tools import create_flow_control_tools
from uipath_langchain.agent.react.types import (
    AgentGraphConfig,
    AgentGraphNode,
)
from uipath_langchain.agent.tools.integration_tool import create_integration_tool
from uipath_langchain.agent.tools.internal_tools.analyze_files_tool import (
    create_analyze_file_tool,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime


def _make_mock_model() -> MagicMock:
    """Create a mock chat model."""
    model = MagicMock(spec=BaseChatModel)
    return model


def _make_mock_tool(name: str = "test_tool") -> Mock:
    """Create a mock BaseTool."""
    tool = Mock(spec=BaseTool)
    tool.name = name
    return tool


# Patch targets (all internal functions called by create_agent)
_PATCH_BASE = "uipath_langchain.agent.react.agent"
_PATCHES = {
    "create_init_node": {
        "target": f"{_PATCH_BASE}.create_init_node",
        "wraps": create_init_node,
    },
    "create_terminate_node": {
        "target": f"{_PATCH_BASE}.create_terminate_node",
        "wraps": create_terminate_node,
    },
    "create_flow_control_tools": {
        "target": f"{_PATCH_BASE}.create_flow_control_tools",
        "wraps": create_flow_control_tools,
    },
    "create_route_agent": {
        "target": f"{_PATCH_BASE}.create_route_agent",
        "wraps": create_route_agent,
    },
    "create_route_agent_conversational": {
        "target": f"{_PATCH_BASE}.create_route_agent_conversational",
        "wraps": create_route_agent_conversational,
    },
}


def _patch(name, **overrides):
    kwargs = {**_PATCHES[name], **overrides}
    target = kwargs.pop("target")
    return patch(target, **kwargs)


mock_tool_a_name = "mock_tool_a"
mock_tool_b_name = "mock_tool_b"


class TestCreateAgent:
    """Test that create_agent wires up nodes/edges correctly with default config."""

    @pytest.fixture
    def mock_model(self):
        return _make_mock_model()

    @pytest.fixture
    def mock_tool_a(self):
        return _make_mock_tool(mock_tool_a_name)

    @pytest.fixture
    def mock_tool_b(self):
        return _make_mock_tool(mock_tool_b_name)

    @pytest.fixture
    def messages(self):
        return [SystemMessage(content="You are a helpful assistant.")]

    def test_user_tool_named_like_recovery_node_does_not_collide(
        self, mock_model: MagicMock, messages: list[SystemMessage]
    ) -> None:
        """Should build the graph when a user tool is named unknown-tool."""
        assert AgentGraphNode.UNKNOWN_TOOL.value != sanitize_tool_name(
            AgentGraphNode.UNKNOWN_TOOL.value
        )
        result: StateGraph[Any] = create_agent(
            mock_model, [_make_mock_tool("unknown-tool")], messages
        )
        graph = result.compile().get_graph()
        assert "unknown-tool" in graph.nodes
        assert AgentGraphNode.UNKNOWN_TOOL in graph.nodes

    def test_user_tool_named_like_recovery_node_is_rejected(
        self, mock_model: MagicMock, messages: list[SystemMessage]
    ) -> None:
        """Should raise a startup error when a user tool uses the reserved node name."""
        with pytest.raises(AgentStartupError) as exc_info:
            create_agent(
                mock_model,
                [_make_mock_tool(AgentGraphNode.UNKNOWN_TOOL.value)],
                messages,
            )

        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_TOOL_CONFIG
        )

    @_patch("create_route_agent_conversational")
    @_patch("create_route_agent")
    @_patch("create_flow_control_tools")
    @_patch("create_init_node")
    @_patch("create_terminate_node")
    def test_autonomous_agent_with_tools(
        self,
        mock_create_terminate_node,
        mock_create_init_node,
        mock_create_flow_control_tools,
        mock_route_agent,
        mock_route_agent_conversational,
        mock_model,
        mock_tool_a,
        mock_tool_b,
        messages,
    ):
        """Should return a StateGraph instance."""
        result: StateGraph[Any] = create_agent(
            mock_model, [mock_tool_a, mock_tool_b], messages
        )
        graph = result.compile().get_graph()
        assert set(graph.nodes.keys()) == set(
            [
                "__start__",
                "__end__",
                mock_tool_a_name,
                mock_tool_b_name,
                AgentGraphNode.TERMINATE,
                AgentGraphNode.AGENT,
                AgentGraphNode.INIT,
                AgentGraphNode.UNKNOWN_TOOL,
                AgentGraphNode.DEFER_CONTROL_TOOL,
            ]
        )
        assert set(graph.edges) == set(
            [
                Edge("__start__", AgentGraphNode.INIT),
                Edge(
                    AgentGraphNode.AGENT,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    mock_tool_a_name,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    mock_tool_b_name,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.AGENT,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.UNKNOWN_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.TERMINATE,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    mock_tool_a_name,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    mock_tool_b_name,
                    conditional=True,
                ),
                Edge(AgentGraphNode.INIT, AgentGraphNode.AGENT),
                Edge(AgentGraphNode.TERMINATE, "__end__"),
                Edge(AgentGraphNode.AGENT, mock_tool_a_name, conditional=True),
                Edge(AgentGraphNode.AGENT, mock_tool_b_name, conditional=True),
                Edge(AgentGraphNode.AGENT, AgentGraphNode.TERMINATE, conditional=True),
                Edge(AgentGraphNode.AGENT, AgentGraphNode.AGENT, conditional=True),
                Edge(mock_tool_a_name, AgentGraphNode.TERMINATE, conditional=True),
                Edge(mock_tool_a_name, AgentGraphNode.AGENT, conditional=True),
                Edge(mock_tool_a_name, mock_tool_a_name, conditional=True),
                Edge(mock_tool_a_name, mock_tool_b_name, conditional=True),
                Edge(mock_tool_b_name, AgentGraphNode.TERMINATE, conditional=True),
                Edge(mock_tool_b_name, AgentGraphNode.AGENT, conditional=True),
                Edge(mock_tool_b_name, mock_tool_a_name, conditional=True),
                Edge(mock_tool_b_name, mock_tool_b_name, conditional=True),
                Edge(
                    AgentGraphNode.AGENT, AgentGraphNode.UNKNOWN_TOOL, conditional=True
                ),
                Edge(mock_tool_a_name, AgentGraphNode.UNKNOWN_TOOL, conditional=True),
                Edge(mock_tool_b_name, AgentGraphNode.UNKNOWN_TOOL, conditional=True),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL, AgentGraphNode.AGENT, conditional=True
                ),
                Edge(AgentGraphNode.UNKNOWN_TOOL, mock_tool_a_name, conditional=True),
                Edge(AgentGraphNode.UNKNOWN_TOOL, mock_tool_b_name, conditional=True),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.UNKNOWN_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.TERMINATE,
                    conditional=True,
                ),
            ]
        )
        mock_route_agent.assert_called_once()
        mock_route_agent_conversational.assert_not_called()
        mock_create_flow_control_tools.assert_called_once()
        mock_create_init_node.assert_called_once_with(
            messages,
            None,  # input schema
            False,  # is_conversational
            None,  # client_side_tools
        )
        mock_create_terminate_node.assert_called_once_with(
            None,  # output schema
            False,  # is_conversational
        )

    @_patch("create_route_agent_conversational")
    @_patch("create_route_agent")
    @_patch("create_flow_control_tools")
    def test_autonomous_agent_without_tools(
        self,
        mock_create_flow_control_tools,
        mock_route_agent,
        mock_route_agent_conversational,
        mock_model,
        messages,
    ):
        """Should return a StateGraph instance."""
        result: StateGraph[Any] = create_agent(mock_model, [], messages)
        graph = result.compile().get_graph()
        assert set(graph.nodes.keys()) == set(
            [
                "__start__",
                "__end__",
                AgentGraphNode.TERMINATE,
                AgentGraphNode.AGENT,
                AgentGraphNode.INIT,
                AgentGraphNode.UNKNOWN_TOOL,
                AgentGraphNode.DEFER_CONTROL_TOOL,
            ]
        )
        assert set(graph.edges) == set(
            [
                Edge("__start__", AgentGraphNode.INIT),
                Edge(
                    AgentGraphNode.AGENT,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.AGENT,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.UNKNOWN_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.DEFER_CONTROL_TOOL,
                    AgentGraphNode.TERMINATE,
                    conditional=True,
                ),
                Edge(AgentGraphNode.INIT, AgentGraphNode.AGENT),
                Edge(AgentGraphNode.TERMINATE, "__end__"),
                Edge(AgentGraphNode.AGENT, AgentGraphNode.TERMINATE, conditional=True),
                Edge(AgentGraphNode.AGENT, AgentGraphNode.AGENT, conditional=True),
                Edge(
                    AgentGraphNode.AGENT, AgentGraphNode.UNKNOWN_TOOL, conditional=True
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL, AgentGraphNode.AGENT, conditional=True
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.UNKNOWN_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.TERMINATE,
                    conditional=True,
                ),
            ]
        )
        mock_route_agent.assert_called_once()
        mock_route_agent_conversational.assert_not_called()
        mock_create_flow_control_tools.assert_called_once()

    @_patch("create_route_agent_conversational")
    @_patch("create_route_agent")
    @_patch("create_flow_control_tools")
    @_patch("create_init_node")
    @_patch("create_terminate_node")
    def test_conversational_agent_with_tools(
        self,
        mock_create_terminate_node,
        mock_create_init_node,
        mock_create_flow_control_tools,
        mock_route_agent,
        mock_route_agent_conversational,
        mock_model,
        mock_tool_a,
        messages,
    ):
        """Should return a StateGraph instance."""
        result: StateGraph[Any] = create_agent(
            mock_model,
            [mock_tool_a],
            messages,
            config=AgentGraphConfig(is_conversational=True),
        )
        graph = result.compile().get_graph()
        assert set(graph.nodes.keys()) == set(
            [
                "__start__",
                "__end__",
                mock_tool_a_name,
                AgentGraphNode.TERMINATE,
                AgentGraphNode.AGENT,
                AgentGraphNode.INIT,
                AgentGraphNode.UNKNOWN_TOOL,
            ]
        )
        assert set(graph.edges) == set(
            [
                Edge("__start__", AgentGraphNode.INIT),
                Edge(AgentGraphNode.INIT, AgentGraphNode.AGENT),
                Edge(AgentGraphNode.TERMINATE, "__end__"),
                Edge(AgentGraphNode.AGENT, mock_tool_a_name, conditional=True),
                Edge(AgentGraphNode.AGENT, AgentGraphNode.TERMINATE, conditional=True),
                Edge(mock_tool_a_name, AgentGraphNode.TERMINATE, conditional=True),
                Edge(mock_tool_a_name, mock_tool_a_name, conditional=True),
                Edge(mock_tool_a_name, AgentGraphNode.AGENT, conditional=True),
                Edge(
                    AgentGraphNode.AGENT, AgentGraphNode.UNKNOWN_TOOL, conditional=True
                ),
                Edge(mock_tool_a_name, AgentGraphNode.UNKNOWN_TOOL, conditional=True),
                Edge(AgentGraphNode.UNKNOWN_TOOL, mock_tool_a_name, conditional=True),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.UNKNOWN_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.TERMINATE,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL, AgentGraphNode.AGENT, conditional=True
                ),
            ]
        )
        mock_route_agent.assert_not_called()
        mock_route_agent_conversational.assert_called_once()
        mock_create_flow_control_tools.assert_not_called()
        mock_create_init_node.assert_called_once_with(
            messages,
            None,  # input schema
            True,  # is_conversational
            None,  # client_side_tools
        )
        mock_create_terminate_node.assert_called_once_with(
            None,  # output schema
            True,  # is_conversational
        )

    @_patch("create_route_agent_conversational")
    @_patch("create_route_agent")
    @_patch("create_flow_control_tools")
    def test_conversational_agent_without_tools(
        self,
        mock_create_flow_control_tools,
        mock_route_agent,
        mock_route_agent_conversational,
        mock_model,
        messages,
    ):
        """Should return a StateGraph instance."""
        result: StateGraph[Any] = create_agent(
            mock_model,
            [],
            messages,
            config=AgentGraphConfig(is_conversational=True),
        )
        graph = result.compile().get_graph()
        assert set(graph.nodes.keys()) == set(
            [
                "__start__",
                "__end__",
                AgentGraphNode.TERMINATE,
                AgentGraphNode.AGENT,
                AgentGraphNode.INIT,
                AgentGraphNode.UNKNOWN_TOOL,
            ]
        )
        assert set(graph.edges) == set(
            [
                Edge("__start__", AgentGraphNode.INIT),
                Edge(AgentGraphNode.INIT, AgentGraphNode.AGENT),
                Edge(AgentGraphNode.TERMINATE, "__end__"),
                Edge(AgentGraphNode.AGENT, AgentGraphNode.TERMINATE, conditional=True),
                Edge(
                    AgentGraphNode.AGENT, AgentGraphNode.UNKNOWN_TOOL, conditional=True
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.UNKNOWN_TOOL,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL,
                    AgentGraphNode.TERMINATE,
                    conditional=True,
                ),
                Edge(
                    AgentGraphNode.UNKNOWN_TOOL, AgentGraphNode.AGENT, conditional=True
                ),
            ]
        )
        mock_route_agent.assert_not_called()
        mock_route_agent_conversational.assert_called_once()
        mock_create_flow_control_tools.assert_not_called()


class _ConversationalOutputSchemaWithCustomFields(BaseModel):
    """A conversational agent's `outputSchema` that exercises the new node."""

    uipath__agent_response_messages: list[Any] = Field(default_factory=list)
    handoff_target: str = "none"
    ready_for_handoff: bool = False


class _ConversationalOutputSchemaNoCustomFields(BaseModel):
    uipath__agent_response_messages: list[Any] = Field(default_factory=list)


class TestCreateAgentGenerateConversationalOutput:
    """Topology assertions for the GENERATE_CONVERSATIONAL_OUTPUT node."""

    @pytest.fixture
    def mock_model(self):
        return _make_mock_model()

    @pytest.fixture
    def mock_tool_a(self):
        return _make_mock_tool(mock_tool_a_name)

    @pytest.fixture
    def messages(self):
        return [SystemMessage(content="You are a helpful assistant.")]

    def test_node_added_when_conversational_with_custom_output(
        self, mock_model, mock_tool_a, messages
    ):
        result: StateGraph[Any] = create_agent(
            mock_model,
            [mock_tool_a],
            messages,
            output_schema=_ConversationalOutputSchemaWithCustomFields,
            config=AgentGraphConfig(is_conversational=True),
        )
        graph = result.compile().get_graph()
        assert AgentGraphNode.GENERATE_CONVERSATIONAL_OUTPUT in graph.nodes
        assert Edge(
            AgentGraphNode.GENERATE_CONVERSATIONAL_OUTPUT,
            AgentGraphNode.TERMINATE,
        ) in set(graph.edges)

    def test_node_absent_when_conversational_without_custom_output(
        self, mock_model, mock_tool_a, messages
    ):
        result: StateGraph[Any] = create_agent(
            mock_model,
            [mock_tool_a],
            messages,
            output_schema=_ConversationalOutputSchemaNoCustomFields,
            config=AgentGraphConfig(is_conversational=True),
        )
        graph = result.compile().get_graph()
        assert AgentGraphNode.GENERATE_CONVERSATIONAL_OUTPUT not in graph.nodes

    def test_node_absent_for_autonomous_agents(self, mock_model, mock_tool_a, messages):
        """Even when output_schema has custom fields, autonomous agents do not
        get the new node — it is conversational-only."""
        result: StateGraph[Any] = create_agent(
            mock_model,
            [mock_tool_a],
            messages,
            output_schema=_ConversationalOutputSchemaWithCustomFields,
            config=AgentGraphConfig(is_conversational=False),
        )
        graph = result.compile().get_graph()
        assert AgentGraphNode.GENERATE_CONVERSATIONAL_OUTPUT not in graph.nodes


class _AnswerOutput(BaseModel):
    answer: str


class _StubChatAnthropic(ChatAnthropic):
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


class TestCreateAgentPicksTheLlmNode:
    """The compiled graph runs the LLM node the factory picks for the model."""

    @staticmethod
    async def _tool_choice(model_details: dict[str, Any]) -> Any:
        model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
        model.model_details = model_details
        model.bind_tools = Mock(return_value=model)
        model.ainvoke = AsyncMock(
            return_value=AIMessage(
                content="",
                tool_calls=[
                    create_tool_call(
                        name="end_execution", args={"answer": "Lisbon"}, id="c1"
                    )
                ],
            )
        )
        graph: Any = create_agent(
            model,
            [],
            [SystemMessage(content="system")],
            output_schema=_AnswerOutput,
        ).compile()

        assert await graph.ainvoke({}) == {"answer": "Lisbon"}
        return model.bind_tools.call_args.kwargs["tool_choice"]

    @pytest.mark.asyncio
    async def test_models_that_reject_forcing_run_on_auto(self) -> None:
        assert await self._tool_choice({"shouldSkipForcedToolChoice": True}) == "auto"

    @pytest.mark.asyncio
    async def test_other_models_are_forced(self) -> None:
        assert await self._tool_choice({}) == "any"


class _StubChatBedrockConverse(ChatBedrockConverse):
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


class TestCreateAgentPromptCaching:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("prompt_caching", [True, False])
    async def test_config_reaches_the_llm_call(self, prompt_caching: bool) -> None:
        model: Any = _StubChatBedrockConverse.model_construct(
            model_id="anthropic.claude-sonnet-4-5-20250929-v1:0"
        )
        model.bind_tools = Mock(return_value=model)
        model.ainvoke = AsyncMock(
            return_value=AIMessage(
                content="",
                tool_calls=[
                    create_tool_call(
                        name="end_execution", args={"answer": "Lisbon"}, id="c1"
                    )
                ],
            )
        )
        graph: Any = create_agent(
            model,
            [],
            [SystemMessage(content="system")],
            output_schema=_AnswerOutput,
            config=AgentGraphConfig(prompt_caching=prompt_caching),
        ).compile()

        await graph.ainvoke({})

        assert ("cache_control" in model.bind_tools.call_args.kwargs) is prompt_caching


@patch("uipath_langchain.agent.tools.integration_tool.UiPath")
async def test_autonomous_agent_retries_rejected_integration_call(
    mock_uipath_cls: MagicMock,
) -> None:
    resource = AgentIntegrationToolResourceConfig(
        name="Get Contact",
        description="Read a contact by ID",
        properties=AgentIntegrationToolProperties(
            method="GETBYID",
            object_name="contacts",
            tool_path="/contacts/{id}",
            tool_display_name="Get Contact",
            tool_description="Read a contact by ID",
            connection=Connection(id="1", name="Contacts", element_instance_id=1),
            parameters=[
                AgentIntegrationToolParameter(
                    name="id", type="string", field_location="path"
                )
            ],
        ),
        input_schema={
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    )
    tool = create_integration_tool(resource)
    request = httpx.Request(
        "GET",
        "https://cloud.uipath.com/test/elements_/v3/element/instances/1/contacts/missing",
    )
    rejection = "No contact matches the supplied ID."
    response = httpx.Response(404, json={"providerMessage": rejection}, request=request)
    error = EnrichedException(
        httpx.HTTPStatusError(rejection, request=request, response=response)
    )
    contact = {"id": "42", "name": "Ada"}
    invoke_activity = AsyncMock(side_effect=[error, contact])
    mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity

    model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
    model.model_details = {}
    model.bind_tools = Mock(return_value=model)
    model.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[create_tool_call(name=name, args=args, id=call_id)],
            )
            for name, args, call_id in (
                (tool.name, {"id": "missing"}, "c1"),
                (tool.name, {"id": "42"}, "c2"),
                ("end_execution", {"answer": "Ada"}, "c3"),
            )
        ]
    )
    graph: Any = create_agent(
        model,
        [tool],
        [SystemMessage(content="Find the contact.")],
        output_schema=_AnswerOutput,
        config=AgentGraphConfig(is_conversational=False),
    ).compile()

    assert await graph.ainvoke({}) == {"answer": "Ada"}
    assert [
        call.kwargs["activity_input"] for call in invoke_activity.await_args_list
    ] == [
        {"id": "missing"},
        {"id": "42"},
    ]
    error_message = model.ainvoke.await_args_list[1].args[0][-1]
    assert isinstance(error_message, ToolMessage)
    assert error_message.status == "error"
    assert error_message.tool_call_id == "c1"
    assert error_message.name == tool.name
    assert resource.name in error_message.content
    assert rejection in error_message.content

    contact_message = model.ainvoke.await_args_list[2].args[0][-1]
    assert isinstance(contact_message, ToolMessage)
    assert contact_message.status == "success"
    assert contact_message.tool_call_id == "c2"
    assert contact_message.name == tool.name
    assert contact_message.content == '{"id": "42", "name": "Ada"}'


class TestCreateAgentUnknownTool:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("called_name", "replayed_name"),
        [("slack_notifier", "slack_notifier"), ("Slack Notifier", "Slack_Notifier")],
    )
    async def test_model_gets_a_tool_error_and_the_run_continues(
        self, called_name: str, replayed_name: str
    ) -> None:
        model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
        model.model_details = {}
        model.bind_tools = Mock(return_value=model)
        model.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="",
                    tool_calls=[create_tool_call(name=called_name, args={}, id="c1")],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        create_tool_call(
                            name="end_execution", args={"answer": "Lisbon"}, id="c2"
                        )
                    ],
                ),
            ]
        )
        graph: Any = create_agent(
            model,
            [],
            [SystemMessage(content="system")],
            output_schema=_AnswerOutput,
        ).compile()

        assert await graph.ainvoke({}) == {"answer": "Lisbon"}
        *_, replayed_call, tool_message = model.ainvoke.call_args_list[1].args[0]
        assert isinstance(replayed_call, AIMessage)
        assert replayed_call.tool_calls[0]["name"] == replayed_name
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.tool_call_id == "c1"
        assert tool_message.name == replayed_name
        assert tool_message.status == "error"
        assert f"{replayed_name} is not a valid tool" in tool_message.content

    @pytest.mark.asyncio
    async def test_unadvertised_flow_control_next_to_end_execution_terminates(
        self,
    ) -> None:
        model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
        model.model_details = {}
        model.bind_tools = Mock(return_value=model)
        model.ainvoke = AsyncMock(
            return_value=AIMessage(
                content="",
                tool_calls=[
                    create_tool_call(
                        name="set_conversational_output", args={}, id="c1"
                    ),
                    create_tool_call(
                        name="end_execution", args={"answer": "Lisbon"}, id="c2"
                    ),
                ],
            )
        )
        graph: Any = create_agent(
            model,
            [],
            [SystemMessage(content="system")],
            output_schema=_AnswerOutput,
        ).compile()

        assert await graph.ainvoke({}) == {"answer": "Lisbon"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_name", "called_name", "replayed_name"),
        [
            ("get_weather", "get weather", "unknown_tool"),
            ("unknown_tool", "\u77e5\u8bc6\u5e93", "unknown_tool_2"),
        ],
    )
    async def test_name_colliding_with_a_given_tool_is_replayed_as_fallback(
        self, tool_name: str, called_name: str, replayed_name: str
    ) -> None:
        model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
        model.model_details = {}
        model.bind_tools = Mock(return_value=model)
        model.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(
                    content="",
                    tool_calls=[create_tool_call(name=called_name, args={}, id="c1")],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        create_tool_call(
                            name="end_execution", args={"answer": "Lisbon"}, id="c2"
                        )
                    ],
                ),
            ]
        )
        graph: Any = create_agent(
            model,
            [_make_mock_tool(tool_name)],
            [SystemMessage(content="system")],
            output_schema=_AnswerOutput,
        ).compile()

        assert await graph.ainvoke({}) == {"answer": "Lisbon"}
        *_, replayed_call, tool_message = model.ainvoke.call_args_list[1].args[0]
        assert isinstance(replayed_call, AIMessage)
        assert replayed_call.tool_calls[0]["name"] == replayed_name
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.name == replayed_name
        assert f"{replayed_name} is not a valid tool" in tool_message.content


def _analyze_files_tool(llm: Any) -> BaseTool:
    return create_analyze_file_tool(
        AgentInternalToolResourceConfig(
            name="analyze_files",
            description="Analyze files",
            input_schema={
                "type": "object",
                "properties": {
                    "analysisTask": {"type": "string"},
                    "attachments": {"type": "array", "items": {"type": "object"}},
                },
            },
            output_schema={"type": "object", "properties": {}},
            properties=AgentInternalAnalyzeFilesToolProperties(
                tool_type=AgentInternalToolType.ANALYZE_FILES
            ),
        ),
        llm,
    )


def _failing_tool(name: str, error: Exception) -> BaseTool:
    async def fail(task: str) -> str:
        raise error

    return StructuredTool.from_function(coroutine=fail, name=name, description=name)


def _file_error(category: UiPathErrorCategory) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.FILE_ERROR,
        title="Attachment is empty",
        detail="File 'report.pdf' has no content.",
        category=category,
    )


def _model_replying(*replies: AIMessage) -> Any:
    model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
    model.model_details = {}
    model.bind_tools = Mock(return_value=model)
    model.ainvoke = AsyncMock(side_effect=list(replies))
    return model


def _tool_call_reply(tool_name: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            create_tool_call(
                name=tool_name,
                args={
                    "analysisTask": "Summarize",
                    "attachments": [{"ID": "1"}],
                    "task": "x",
                },
                id="c1",
            )
        ],
    )


def _tool_then_answer_model(tool_name: str) -> Any:
    return _model_replying(
        _tool_call_reply(tool_name),
        AIMessage(
            content="",
            tool_calls=[
                create_tool_call(name="end_execution", args={"answer": "done"}, id="c2")
            ],
        ),
    )


class TestCreateAgentAnalyzeFilesUserErrors:
    @staticmethod
    def _graph(model: Any, tool: BaseTool, *, is_conversational: bool = False) -> Any:
        return create_agent(
            model,
            [tool],
            [SystemMessage(content="Analyze.")],
            output_schema=(
                _ConversationalOutputSchemaNoCustomFields
                if is_conversational
                else _AnswerOutput
            ),
            config=AgentGraphConfig(is_conversational=is_conversational),
        ).compile()

    @staticmethod
    def _patched_files(error: Exception | None = None) -> Any:
        return patch.multiple(
            "uipath_langchain.agent.tools.internal_tools.analyze_files_tool",
            _resolve_job_attachment_arguments=AsyncMock(
                return_value=[
                    FileInfo(
                        url="https://blob/report.pdf?sig=secret",
                        name="report.pdf",
                        mime_type="application/pdf",
                    )
                ]
            ),
            add_files_to_message=AsyncMock(
                side_effect=error, return_value=HumanMessage(content="Summarize")
            ),
            UiPath=Mock(),
        )

    @pytest.mark.asyncio
    async def test_autonomous_agent_returns_user_file_errors_to_the_model(
        self,
    ) -> None:
        tool = _analyze_files_tool(AsyncMock())
        model = _tool_then_answer_model(tool.name)

        with self._patched_files(_file_error(UiPathErrorCategory.USER)):
            assert await self._graph(model, tool).ainvoke({}) == {"answer": "done"}

        message = model.ainvoke.await_args_list[1].args[0][-1]
        assert isinstance(message, ToolMessage)
        assert message.status == "error"
        assert message.tool_call_id == "c1"
        assert message.content == (
            "Attachment is empty: File 'report.pdf' has no content."
        )
        assert "secret" not in message.content

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "category",
        [
            UiPathErrorCategory.SYSTEM,
            UiPathErrorCategory.DEPLOYMENT,
            UiPathErrorCategory.UNKNOWN,
        ],
    )
    async def test_autonomous_agent_still_faults_on_non_user_file_errors(
        self, category: UiPathErrorCategory
    ) -> None:
        tool = _analyze_files_tool(AsyncMock())
        graph = self._graph(_tool_then_answer_model(tool.name), tool)

        with (
            self._patched_files(_file_error(category)),
            pytest.raises(AgentRuntimeError) as exc_info,
        ):
            await graph.ainvoke({})

        assert exc_info.value.error_info.category == category

    @pytest.mark.asyncio
    async def test_autonomous_agent_returns_provider_rejection_of_files_to_the_model(
        self,
    ) -> None:
        request = httpx.Request("POST", "https://llm.example/chat")
        rejection = UiPathAPIError(
            "Bad Request",
            request=request,
            response=httpx.Response(400, request=request),
            body={"error": {"message": "invalid file"}},
        )
        llm = MagicMock()
        llm.model_copy.return_value.ainvoke = AsyncMock(side_effect=rejection)
        tool = _analyze_files_tool(llm)
        model = _tool_then_answer_model(tool.name)

        with self._patched_files():
            assert await self._graph(model, tool).ainvoke({}) == {"answer": "done"}

        message = model.ainvoke.await_args_list[1].args[0][-1]
        assert isinstance(message, ToolMessage)
        assert message.status == "error"
        assert str(message.content).startswith(
            "The model could not read the attached files: "
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (
                {"error": {"code": "content_filter", "message": "blocked"}},
                "The model provider's content filter blocked the request",
            ),
            (
                {"detail": "The deployment rejected the request."},
                "LLM provider rejected the request: The deployment rejected the request.",
            ),
        ],
    )
    async def test_autonomous_agent_returns_provider_bad_requests_to_the_model(
        self, body: dict[str, Any], expected: str
    ) -> None:
        request = httpx.Request("POST", "https://llm.example/chat")
        rejection = UiPathAPIError(
            "Bad Request",
            request=request,
            response=httpx.Response(400, request=request),
            body=body,
        )
        llm = MagicMock()
        llm.model_copy.return_value.ainvoke = AsyncMock(side_effect=rejection)
        tool = _analyze_files_tool(llm)
        model = _tool_then_answer_model(tool.name)

        with self._patched_files():
            assert await self._graph(model, tool).ainvoke({}) == {"answer": "done"}

        message = model.ainvoke.await_args_list[1].args[0][-1]
        assert isinstance(message, ToolMessage)
        assert message.status == "error"
        assert str(message.content).startswith(expected)

    @pytest.mark.asyncio
    async def test_autonomous_agent_keeps_the_analyze_files_tool_discoverable(
        self,
    ) -> None:
        tool = _analyze_files_tool(AsyncMock())
        graph = self._graph(_tool_then_answer_model(tool.name), tool)

        runtime = UiPathLangGraphRuntime(graph)

        assert tool.name in runtime.chat.registered_tool_names

    @pytest.mark.asyncio
    async def test_autonomous_agent_does_not_turn_an_interrupt_into_a_tool_message(
        self,
    ) -> None:
        tool = _analyze_files_tool(AsyncMock())
        model = _tool_then_answer_model(tool.name)

        with self._patched_files(GraphInterrupt()):
            result = await self._graph(model, tool).ainvoke({})

        assert result is None
        assert model.ainvoke.await_count == 1

    @pytest.mark.asyncio
    async def test_autonomous_agent_still_faults_on_other_user_errors_of_the_tool(
        self,
    ) -> None:
        tool = _analyze_files_tool(AsyncMock())
        error = AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
            title="Guardrail violation",
            detail="Blocked.",
            category=UiPathErrorCategory.USER,
        )

        with self._patched_files(error), pytest.raises(AgentRuntimeError):
            await self._graph(_tool_then_answer_model(tool.name), tool).ainvoke({})

    @pytest.mark.asyncio
    async def test_autonomous_agent_still_faults_when_another_tool_raises_a_user_error(
        self,
    ) -> None:
        tool = _failing_tool("other_tool", _file_error(UiPathErrorCategory.USER))

        with pytest.raises(AgentRuntimeError):
            await self._graph(_tool_then_answer_model("other_tool"), tool).ainvoke({})

    @pytest.mark.asyncio
    async def test_conversational_agent_returns_any_tool_error_to_the_model(
        self,
    ) -> None:
        tool = _failing_tool("other_tool", _file_error(UiPathErrorCategory.SYSTEM))
        model = _model_replying(
            _tool_call_reply("other_tool"), AIMessage(content="done")
        )

        await self._graph(model, tool, is_conversational=True).ainvoke({})

        message = model.ainvoke.await_args_list[1].args[0][-1]
        assert isinstance(message, ToolMessage)
        assert message.status == "error"
        assert "File 'report.pdf' has no content." in message.content
