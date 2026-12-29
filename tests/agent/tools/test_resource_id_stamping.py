"""Each tool records the agent.json resource it was built from.

A subagent's tool subset names resources by id, and one resource can build
several tools (an MCP server) or a tool whose name differs from the resource's
(an escalation), so the id is stamped where the resource is known.
"""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.tools import BaseTool, tool

from uipath_langchain.agent.tools import a2a, tool_factory
from uipath_langchain.agent.tools.a2a import (
    a2a_tool,
    conversational_agent_tool,
)
from uipath_langchain.agent.tools.mcp import create_mcp_tools_and_clients, mcp_tool


def _tool(name: str) -> BaseTool:
    @tool(name)
    def _stub() -> str:
        """Stub."""
        return ""

    return _stub


def _resource(resource_id: str | None, name: str = "res") -> Any:
    return SimpleNamespace(id=resource_id, name=name, is_enabled=True)


def _ids(tools: list[BaseTool]) -> dict[str, Any]:
    return {t.name: (t.metadata or {}).get("resource_id") for t in tools}


@pytest.mark.asyncio
async def test_tools_from_resources_carry_their_resource_id() -> None:
    single, first, second = _tool("single"), _tool("first"), _tool("second")
    built = {"r-single": single, "r-many": [first, second]}
    agent = SimpleNamespace(
        name="agent",
        is_conversational=False,
        resources=[_resource("r-single"), _resource("r-many")],
    )

    with (
        patch.object(tool_factory, "_is_user_token", return_value=False),
        patch.object(
            tool_factory,
            "_build_tool_for_resource",
            new=AsyncMock(side_effect=lambda resource, *a, **k: built[resource.id]),
        ),
    ):
        tools = await tool_factory.create_tools_from_resources(
            cast(Any, agent), MagicMock()
        )

    assert _ids(tools) == {"single": "r-single", "first": "r-many", "second": "r-many"}


@pytest.mark.asyncio
async def test_a_resource_without_an_id_stamps_nothing() -> None:
    agent = SimpleNamespace(
        name="agent", is_conversational=False, resources=[_resource(None)]
    )

    with (
        patch.object(tool_factory, "_is_user_token", return_value=False),
        patch.object(
            tool_factory,
            "_build_tool_for_resource",
            new=AsyncMock(return_value=_tool("plain")),
        ),
    ):
        tools = await tool_factory.create_tools_from_resources(
            cast(Any, agent), MagicMock()
        )

    assert "resource_id" not in (tools[0].metadata or {})


@pytest.mark.asyncio
async def test_every_tool_of_an_mcp_server_carries_the_server_resource_id() -> None:
    server = _resource("r-mcp", name="server")

    with (
        patch.object(mcp_tool, "McpClient", MagicMock()),
        patch.object(
            mcp_tool,
            "create_mcp_tools",
            new=AsyncMock(return_value=[_tool("search"), _tool("fetch")]),
        ),
    ):
        tools, _ = await create_mcp_tools_and_clients([cast(Any, server)])

    assert _ids(tools) == {"search": "r-mcp", "fetch": "r-mcp"}


def test_a2a_tools_carry_their_resource_id() -> None:
    remote = _resource("r-a2a", name="remote")
    remote.cached_agent_card = None

    with (
        patch.object(a2a_tool, "_build_metadata_card", return_value=MagicMock()),
        patch.object(a2a_tool, "A2aClient", MagicMock()),
        patch.object(a2a_tool, "_create_a2a_tool", return_value=_tool("remote_agent")),
    ):
        tools, _ = a2a.create_a2a_tools_and_clients([cast(Any, remote)])

    assert _ids(tools) == {"remote_agent": "r-a2a"}


def test_conversational_agent_tools_carry_their_resource_id() -> None:
    agent_resource = _resource("r-conv", name="helper")
    agent_resource.properties = SimpleNamespace(
        cached_agent_card=None, process_name="helper-process"
    )

    with (
        patch.object(
            conversational_agent_tool, "_build_agent_card", return_value=MagicMock()
        ),
        patch.object(
            conversational_agent_tool, "ConversationalAgentA2aClient", MagicMock()
        ),
        patch.object(
            conversational_agent_tool,
            "_create_conversational_agent_tool",
            return_value=_tool("helper_agent"),
        ),
    ):
        tools, _ = a2a.create_conversational_agent_tools_and_clients(
            [cast(Any, agent_resource)],
            is_conversational=False,
        )

    assert _ids(tools) == {"helper_agent": "r-conv"}
