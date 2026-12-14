"""A failed MCP reply keeps its HTTP status and body, over real HTTP.

The SDK transport turns a non-2xx reply that carries no JSON-RPC error into
``MCPError("Server returned an error response")``, dropping the status and the
body. AgentHub answers 502 "Error proxying request: Upstream unreachable (...)"
when the MCP server's own host could not be reached, and that is the only thing
that tells a customer's server being down from AgentHub failing (PC-5358).

Most of these tests put a gateway in front of a real MCP server that answers
chosen requests the way AgentHub does, and check what reaches the agent.
"""

import asyncio
import json
from typing import Any

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR
from uipath.agent.models.agent import AgentMcpTool, DynamicToolsConfig
from uipath.agent.models.agent import ToolsConfiguration as AgentToolsConfiguration
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentStartupError
from uipath_langchain.agent.tools.mcp.mcp_tool import build_mcp_tool, create_mcp_tools
from uipath_langchain.agent.tools.mcp.streamable_http import (
    HttpErrorResponse,
    McpHttpError,
    capture_http_errors,
)

from .real_server import (
    ASGIApp,
    Receive,
    Scope,
    Send,
    _buffer_body,
    _parse_json,
    build_sdk_app,
    connected_client,
    make_resource_config,
    serve,
)

UPSTREAM_UNREACHABLE = (
    b"Error proxying request: Upstream unreachable (SecureConnectionError)"
)


class FailingGateway:
    """Answers chosen JSON-RPC requests with a plain-text HTTP error.

    Stands in for AgentHub's Remote MCP proxy, which writes its own failures as
    ``text/plain`` with no JSON-RPC body.

    Args:
        app: The MCP server to forward every other request to.
        faults: ``(rpc method, tool name or None)`` -> ``(status, body)``. A
            ``None`` tool name matches every request of that method.
    """

    def __init__(
        self,
        app: ASGIApp,
        faults: dict[tuple[str, str | None], tuple[int, bytes]],
    ) -> None:
        self.app = app
        self.faults = faults

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        body, forward_receive = await _buffer_body(receive)
        payload = _parse_json(body)
        fault = self._fault_for(payload)
        if fault is None:
            await self.app(scope, forward_receive, send)
            return
        status, text = fault
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(text)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": text})

    def _fault_for(self, payload: Any) -> tuple[int, bytes] | None:
        if not isinstance(payload, dict):
            return None
        method = payload.get("method")
        if not isinstance(method, str):
            return None
        params = payload.get("params") or {}
        tool = params.get("name") if isinstance(params, dict) else None
        return self.faults.get((method, tool)) or self.faults.get((method, None))


def dynamic_resource_config() -> Any:
    config = make_resource_config()
    config.tools_configuration = AgentToolsConfiguration(
        discovery_mode=DynamicToolsConfig(allow_all=True)
    )
    return config


def add_tool() -> AgentMcpTool:
    return AgentMcpTool(
        name="add",
        description="Add two numbers",
        input_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )


def sdk_stand_in() -> MCPError:
    return MCPError(code=INTERNAL_ERROR, message="Server returned an error response")


class TestAttachTo:
    """Which errors get the captured reply."""

    def test_sdk_stand_in_gets_the_captured_reply(self) -> None:
        with capture_http_errors() as capture:
            capture.last = HttpErrorResponse(status_code=502, body="x")
            error = capture.attach_to(sdk_stand_in())

        assert isinstance(error, McpHttpError)
        assert error.response == HttpErrorResponse(status_code=502, body="x")

    def test_nothing_captured_leaves_the_error_alone(self) -> None:
        original = sdk_stand_in()
        with capture_http_errors() as capture:
            assert capture.attach_to(original) is original

    @pytest.mark.parametrize(
        "error",
        [
            MCPError(code=INTERNAL_ERROR, message="Tool crashed"),
            MCPError(code=-32602, message="Server returned an error response"),
        ],
    )
    def test_server_own_error_is_left_alone(self, error: MCPError) -> None:
        with capture_http_errors() as capture:
            capture.last = HttpErrorResponse(status_code=502, body="x")
            assert capture.attach_to(error) is error


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_mode", ["legacy", "modern", "auto"])
async def test_failed_reply_keeps_its_status_and_body(protocol_mode: str) -> None:
    gateway = FailingGateway(
        build_sdk_app(), {("tools/list", None): (502, UPSTREAM_UNREACHABLE)}
    )
    async with serve(gateway) as url:
        async with connected_client(url, protocol_mode=protocol_mode) as client:
            with pytest.raises(McpHttpError) as exc_info:
                await client.list_tools()

    error = exc_info.value
    # Still the SDK's error for anything that only knows MCPError.
    assert isinstance(error, MCPError)
    assert error.code == INTERNAL_ERROR
    assert error.message == "Server returned an error response"
    assert error.response.status_code == 502
    assert error.response.body == UPSTREAM_UNREACHABLE.decode()


@pytest.mark.asyncio
async def test_failed_negotiation_keeps_its_status_and_body() -> None:
    """A host that is down fails the handshake itself, before any listing."""
    gateway = FailingGateway(
        build_sdk_app(),
        {
            ("initialize", None): (502, UPSTREAM_UNREACHABLE),
            ("server/discover", None): (502, UPSTREAM_UNREACHABLE),
        },
    )
    async with serve(gateway) as url:
        async with connected_client(url, protocol_mode="legacy") as client:
            with pytest.raises(McpHttpError) as exc_info:
                await client.list_tools()

    assert exc_info.value.response.status_code == 502


@pytest.mark.asyncio
async def test_json_rpc_error_from_the_server_is_left_alone() -> None:
    """A server that says what went wrong is not re-described by its status."""
    raw = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "bad"}}
    ).encode()

    sdk_app = build_sdk_app()

    async def gateway(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await sdk_app(scope, receive, send)
            return
        body, forward = await _buffer_body(receive)
        payload = _parse_json(body)
        if isinstance(payload, dict) and payload.get("method") == "tools/list":
            await send(
                {
                    "type": "http.response.start",
                    "status": 400,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": raw})
            return
        await sdk_app(scope, forward, send)

    async with serve(gateway) as url:
        async with connected_client(url, protocol_mode="legacy") as client:
            with pytest.raises(MCPError) as exc_info:
                await client.list_tools()

    assert not isinstance(exc_info.value, McpHttpError)
    assert exc_info.value.message == "bad"


@pytest.mark.asyncio
async def test_concurrent_calls_each_keep_their_own_reply() -> None:
    """Two calls failing at once on one connection are not mixed up."""
    gateway = FailingGateway(
        build_sdk_app(),
        {
            ("tools/call", "add"): (502, UPSTREAM_UNREACHABLE),
            ("tools/call", "multiply"): (500, b"Internal Server Error"),
        },
    )
    async with serve(gateway) as url:
        async with connected_client(url, protocol_mode="legacy") as client:
            # Connect first, so both calls share one session.
            await client.list_tools()
            results = await asyncio.gather(
                client.call_tool("add", {"a": 1, "b": 2}),
                client.call_tool("multiply", {"a": 1, "b": 2}),
                return_exceptions=True,
            )

    add_error, multiply_error = results
    assert isinstance(add_error, McpHttpError)
    assert isinstance(multiply_error, McpHttpError)
    assert add_error.response.status_code == 502
    assert multiply_error.response.status_code == 500
    assert multiply_error.response.body == "Internal Server Error"


@pytest.mark.asyncio
async def test_upstream_unreachable_at_startup_is_a_deployment_error() -> None:
    gateway = FailingGateway(
        build_sdk_app(), {("tools/list", None): (502, UPSTREAM_UNREACHABLE)}
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            with pytest.raises(AgentStartupError) as exc_info:
                await create_mcp_tools(dynamic_resource_config(), client)

    info = exc_info.value.error_info
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.status == 502
    assert "could not be reached" in info.detail


@pytest.mark.asyncio
async def test_agenthub_own_failure_at_startup_stays_a_system_error() -> None:
    gateway = FailingGateway(
        build_sdk_app(), {("tools/list", None): (502, b"Error proxying request")}
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            with pytest.raises(AgentStartupError) as exc_info:
                await create_mcp_tools(dynamic_resource_config(), client)

    info = exc_info.value.error_info
    assert info.category == UiPathErrorCategory.SYSTEM
    assert info.status == 502
    assert "Server returned an error response" in info.detail


@pytest.mark.asyncio
async def test_upstream_unreachable_at_a_tool_call_is_a_deployment_error() -> None:
    gateway = FailingGateway(
        build_sdk_app(), {("tools/call", "add"): (502, UPSTREAM_UNREACHABLE)}
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            tool_fn = build_mcp_tool(add_tool(), client)
            with pytest.raises(AgentRuntimeError) as exc_info:
                await tool_fn(a=1, b=2)

    info = exc_info.value.error_info
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.status == 502
