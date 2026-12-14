"""A UiPath-hosted MCP server whose folder has no robot fails as DEPLOYMENT (PC-5723).

AgentHub starts a UiPath-hosted MCP server as an Orchestrator job on the first
request. When the server's folder has no usable robot, Orchestrator refuses the
job (409, code 1671, 1230 or 1251) and AgentHub answers the MCP POST with that
409 and a problem-details body naming the code. The SDK reduces the reply to
``MCPError("Server returned an error response")``, the same error a platform
failure gets, so the status and body are carried through the transport
(``McpHttpError``) and the refusal is told apart by them, never by the message.

These tests put a gateway in front of a real MCP server that answers chosen
requests the way AgentHub does, and check what reaches the agent.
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

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.tools.mcp.mcp_tool import (
    _folder_robot_refusal,
    _map_mcp_error,
    build_mcp_tool,
    create_mcp_tools,
)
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

PROBLEM_JSON = b"application/problem+json; charset=utf-8"


def agenthub_problem(
    codes: str | None = "1671",
    *,
    status: int = 409,
    error_code: Any = 10400,
) -> str:
    """AgentHub's GlobalExceptionHandler reply to an ``OrchestratorException``."""
    detail = "length=231; format=json"
    if codes is not None:
        detail += f"; codes={codes}"
    return json.dumps(
        {
            "type": "https://tools.ietf.org/html/rfc9110#section-15.5.10",
            "title": "Orchestrator API Error",
            "status": status,
            "detail": detail,
            "errorCode": error_code,
            "traceId": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        }
    )


class AgentHubGateway:
    """Answers chosen JSON-RPC requests with a non-JSON-RPC HTTP error.

    Args:
        app: The MCP server to forward every other request to.
        faults: ``(rpc method, tool name or None)`` -> ``(status, body)``. A
            ``None`` tool name matches every request of that method.
        content_type: The reply's content type.
    """

    def __init__(
        self,
        app: ASGIApp,
        faults: dict[tuple[str, str | None], tuple[int, str]],
        content_type: bytes = PROBLEM_JSON,
    ) -> None:
        self.app = app
        self.faults = faults
        self.content_type = content_type

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        body, forward_receive = await _buffer_body(receive)
        fault = self._fault_for(_parse_json(body))
        if fault is None:
            await self.app(scope, forward_receive, send)
            return
        status, text = fault
        raw = text.encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", self.content_type),
                    (b"content-length", str(len(raw)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": raw})

    def _fault_for(self, payload: Any) -> tuple[int, str] | None:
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


def http_error(status: int, body: str) -> McpHttpError:
    return McpHttpError(sdk_stand_in(), HttpErrorResponse(status, body))


class TestAttachTo:
    """Which errors get the captured reply."""

    def test_sdk_stand_in_gets_the_captured_reply(self) -> None:
        with capture_http_errors() as capture:
            capture.last = HttpErrorResponse(status_code=409, body="x")
            error = capture.attach_to(sdk_stand_in())

        assert isinstance(error, McpHttpError)
        assert error.response == HttpErrorResponse(status_code=409, body="x")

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
            capture.last = HttpErrorResponse(status_code=409, body="x")
            assert capture.attach_to(error) is error


class TestFolderRobotRefusal:
    """Which replies are a start-job refusal for want of a robot."""

    @pytest.mark.parametrize(
        ("codes", "expected"),
        [
            ("1671", "1671"),
            ("1230", "1230"),
            ("1251", "1251"),
            ("1100,1671", "1671"),
            (" 1251 ", "1251"),
        ],
    )
    def test_robot_codes_match(self, codes: str, expected: str) -> None:
        refusal = _folder_robot_refusal(http_error(409, agenthub_problem(codes)))

        assert refusal is not None
        assert refusal[0] == expected

    @pytest.mark.parametrize("error_code", [10400, "10400", "OrchestratorError"])
    def test_either_spelling_of_agenthub_error_code(self, error_code: Any) -> None:
        body = agenthub_problem("1671", error_code=error_code)
        assert _folder_robot_refusal(http_error(409, body)) is not None

    @pytest.mark.parametrize(
        "error",
        [
            # Not a reply the transport kept.
            sdk_stand_in(),
            # A platform failure that happens to carry the code.
            http_error(500, agenthub_problem("1671", status=500)),
            http_error(502, agenthub_problem("1671", status=502)),
            # Another Orchestrator conflict.
            http_error(409, agenthub_problem("1670")),
            http_error(409, agenthub_problem(None)),
            # AgentHub's own business conflict, not Orchestrator's.
            http_error(409, agenthub_problem("1671", error_code=10300)),
            # Not problem details.
            http_error(409, "Conflict"),
            http_error(409, ""),
            http_error(409, '"codes=1671"'),
            http_error(409, json.dumps({"errorCode": 10400, "detail": 1671})),
            # "codes=" only counts as AgentHub's summary field.
            http_error(
                409,
                json.dumps({"errorCode": 10400, "detail": "length=1; xcodes=1671"}),
            ),
        ],
    )
    def test_anything_else_does_not_match(self, error: MCPError) -> None:
        assert _folder_robot_refusal(error) is None


class TestMapMcpError:
    """The tool-call mapping, without HTTP."""

    def test_refusal_is_deployment_with_its_status(self) -> None:
        error = _map_mcp_error(
            http_error(409, agenthub_problem("1671")), "search", "kakao-map"
        )

        info = error.error_info
        assert info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.HTTP_ERROR
        )
        assert info.category == UiPathErrorCategory.DEPLOYMENT
        assert info.status == 409
        assert "kakao-map" in info.detail
        assert "search" in info.detail
        assert "1671" in info.detail
        assert "unattended robot" in info.detail

    @pytest.mark.parametrize(
        "error",
        [
            http_error(409, agenthub_problem("1670")),
            http_error(502, "Bad Gateway"),
            sdk_stand_in(),
        ],
    )
    def test_other_failures_stay_system(self, error: MCPError) -> None:
        info = _map_mcp_error(error, "search", "kakao-map").error_info

        assert info.category == UiPathErrorCategory.SYSTEM
        assert "Server returned an error response" in info.detail
        assert info.status == (
            error.response.status_code if isinstance(error, McpHttpError) else None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_mode", ["legacy", "modern", "auto"])
async def test_failed_reply_keeps_its_status_and_body(protocol_mode: str) -> None:
    problem = agenthub_problem("1671")
    gateway = AgentHubGateway(build_sdk_app(), {("tools/list", None): (409, problem)})
    async with serve(gateway) as url:
        async with connected_client(url, protocol_mode=protocol_mode) as client:
            with pytest.raises(McpHttpError) as exc_info:
                await client.list_tools()

    error = exc_info.value
    # Still the SDK's error for anything that only knows MCPError.
    assert isinstance(error, MCPError)
    assert error.code == INTERNAL_ERROR
    assert error.message == "Server returned an error response"
    assert error.response.status_code == 409
    assert error.response.body == problem


@pytest.mark.asyncio
async def test_plain_json_content_type_is_kept_too() -> None:
    """A problem body sent as application/json is not a JSON-RPC error either."""
    problem = agenthub_problem("1671")
    gateway = AgentHubGateway(
        build_sdk_app(),
        {("tools/list", None): (409, problem)},
        content_type=b"application/json; charset=utf-8",
    )
    async with serve(gateway) as url:
        async with connected_client(url, protocol_mode="legacy") as client:
            with pytest.raises(McpHttpError) as exc_info:
                await client.list_tools()

    assert exc_info.value.response.body == problem


@pytest.mark.asyncio
async def test_refused_handshake_is_a_deployment_error_at_startup() -> None:
    """AgentHub starts the server's job on the first request: the handshake."""
    problem = agenthub_problem("1671")
    gateway = AgentHubGateway(
        build_sdk_app(),
        {
            ("initialize", None): (409, problem),
            ("server/discover", None): (409, problem),
        },
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            with pytest.raises(AgentStartupError) as exc_info:
                await create_mcp_tools(dynamic_resource_config(), client)

    info = exc_info.value.error_info
    assert info.code == AgentStartupError.full_code(AgentStartupErrorCode.HTTP_ERROR)
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.status == 409
    assert "1671" in info.detail
    assert "unattended robot" in info.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["1230", "1251"])
async def test_refused_listing_is_a_deployment_error_at_startup(code: str) -> None:
    gateway = AgentHubGateway(
        build_sdk_app(), {("tools/list", None): (409, agenthub_problem(code))}
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            with pytest.raises(AgentStartupError) as exc_info:
                await create_mcp_tools(dynamic_resource_config(), client)

    info = exc_info.value.error_info
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert code in info.detail


@pytest.mark.asyncio
async def test_other_orchestrator_conflict_at_startup_stays_a_system_error() -> None:
    gateway = AgentHubGateway(
        build_sdk_app(), {("tools/list", None): (409, agenthub_problem("1670"))}
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            with pytest.raises(AgentStartupError) as exc_info:
                await create_mcp_tools(dynamic_resource_config(), client)

    info = exc_info.value.error_info
    assert info.category == UiPathErrorCategory.SYSTEM
    assert info.status == 409
    assert "Server returned an error response" in info.detail


@pytest.mark.asyncio
async def test_refused_tool_call_is_a_deployment_error() -> None:
    """The source run: cached tools, so the first request is the tool call."""
    gateway = AgentHubGateway(
        build_sdk_app(), {("tools/call", "add"): (409, agenthub_problem("1671"))}
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            tool_fn = build_mcp_tool(add_tool(), client)
            with pytest.raises(AgentRuntimeError) as exc_info:
                await tool_fn(a=1, b=2)

    info = exc_info.value.error_info
    assert info.code == AgentRuntimeError.full_code(AgentRuntimeErrorCode.HTTP_ERROR)
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.status == 409
    assert isinstance(exc_info.value.__cause__, McpHttpError)


@pytest.mark.asyncio
async def test_platform_failure_at_a_tool_call_stays_a_system_error() -> None:
    gateway = AgentHubGateway(
        build_sdk_app(),
        {("tools/call", "add"): (500, "Internal Server Error")},
        content_type=b"text/plain; charset=utf-8",
    )
    async with serve(gateway) as url:
        async with connected_client(url) as client:
            tool_fn = build_mcp_tool(add_tool(), client)
            with pytest.raises(AgentRuntimeError) as exc_info:
                await tool_fn(a=1, b=2)

    info = exc_info.value.error_info
    assert info.category == UiPathErrorCategory.SYSTEM
    assert info.status == 500


@pytest.mark.asyncio
async def test_json_rpc_error_from_the_server_is_left_alone() -> None:
    """A server that says what went wrong is not re-described by its status."""
    raw = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "bad"}}
    )
    gateway = AgentHubGateway(
        build_sdk_app(),
        {("tools/list", None): (409, raw)},
        content_type=b"application/json",
    )
    async with serve(gateway) as url:
        async with connected_client(url, protocol_mode="legacy") as client:
            with pytest.raises(MCPError) as exc_info:
                await client.list_tools()

    assert not isinstance(exc_info.value, McpHttpError)
    assert exc_info.value.message == "bad"


@pytest.mark.asyncio
async def test_concurrent_calls_each_keep_their_own_reply() -> None:
    """Two calls failing at once on one connection are not mixed up."""
    gateway = AgentHubGateway(
        build_sdk_app(),
        {
            ("tools/call", "add"): (409, agenthub_problem("1671")),
            ("tools/call", "multiply"): (500, "Internal Server Error"),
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
    assert add_error.response.status_code == 409
    assert multiply_error.response.status_code == 500
    assert multiply_error.response.body == "Internal Server Error"
    assert _folder_robot_refusal(add_error) is not None
    assert _folder_robot_refusal(multiply_error) is None
