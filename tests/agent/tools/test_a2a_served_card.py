"""The Remote A2A tool picks its binding from the card AgentHub serves.

AgentHub serves ``{a2a_url}/.well-known/agent-card.json`` from its cache with
every interface pointing at AgentHub, and answers 400 when the agent has no
interface for the requested ``A2A-Version``.
"""

import json
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest
from a2a.client import ClientFactory
from a2a.types import AgentCard, AgentInterface
from uipath.agent.models.agent import AgentA2aResourceConfig

import uipath_langchain.agent.tools.a2a.a2a_tool as a2a_tool
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.tools.a2a.a2a_tool import (
    A2aClient,
    _select_interface,
    _send_a2a_message,
    create_a2a_tools_and_clients,
)

A2A_URL = "https://alpha.uipath.com/org/tenant/agenthub_/a2a/remote/folder-key/agent"
REST_URL = f"{A2A_URL}/rest"
CARD_URL = f"{A2A_URL}/.well-known/agent-card.json"

V1_JSONRPC = {"url": A2A_URL, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
V1_HTTP_JSON = {
    "url": REST_URL,
    "protocolBinding": "HTTP+JSON",
    "protocolVersion": "1.0",
}

# A Gemini Enterprise agent as AgentHub serves it today: A2A 0.3, HTTP+JSON
# only, with no version, no protocolVersion and no skill tags.
GOOGLE_CARD: dict[str, Any] = {
    "name": "Gemini Enterprise Core Assistant",
    "description": "The core assistant",
    "url": REST_URL,
    "preferredTransport": "HTTP+JSON",
    "capabilities": {},
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "skills": [{"id": "image_gen", "name": "Image Generation", "description": "x"}],
}


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        pytest.param(
            {"supportedInterfaces": [V1_JSONRPC]},
            (A2A_URL, "JSONRPC", "1.0"),
            id="1.0-jsonrpc",
        ),
        pytest.param({"url": A2A_URL}, (A2A_URL, "JSONRPC", "0.3"), id="0.3-url"),
        pytest.param(
            {"url": A2A_URL, "preferredTransport": "JSONRPC"},
            (A2A_URL, "JSONRPC", "0.3"),
            id="0.3-preferred-jsonrpc",
        ),
        pytest.param(
            {
                "url": REST_URL,
                "preferredTransport": "HTTP+JSON",
                "additionalInterfaces": [{"url": A2A_URL, "transport": "JSONRPC"}],
            },
            (A2A_URL, "JSONRPC", "0.3"),
            id="0.3-both",
        ),
        pytest.param(
            {"supportedInterfaces": [V1_HTTP_JSON, V1_JSONRPC]},
            (A2A_URL, "JSONRPC", "1.0"),
            id="1.0-both",
        ),
        pytest.param(
            {"url": A2A_URL, "supportedInterfaces": [V1_HTTP_JSON]},
            (A2A_URL, "JSONRPC", "0.3"),
            id="jsonrpc-0.3-beats-http-json-1.0",
        ),
        pytest.param(GOOGLE_CARD, (REST_URL, "HTTP+JSON", "0.3"), id="0.3-http-json"),
        pytest.param(
            {"additionalInterfaces": [{"url": REST_URL, "transport": "HTTP+JSON"}]},
            (REST_URL, "HTTP+JSON", "0.3"),
            id="0.3-additional-http-json",
        ),
        pytest.param(
            {"supportedInterfaces": [V1_HTTP_JSON]},
            (REST_URL, "HTTP+JSON", "1.0"),
            id="1.0-http-json",
        ),
    ],
)
def test_select_interface(card: dict[str, Any], expected: tuple[str, str, str]) -> None:
    interface = _select_interface(card, A2A_URL)

    assert interface is not None
    assert (
        interface.url,
        interface.protocol_binding,
        interface.protocol_version,
    ) == expected


@pytest.mark.parametrize(
    "card",
    [
        pytest.param({"name": "no interfaces"}, id="none"),
        pytest.param({"url": A2A_URL, "preferredTransport": "GRPC"}, id="grpc"),
        pytest.param(
            {"supportedInterfaces": [{**V1_JSONRPC, "protocolVersion": "1.0.bad"}]},
            id="bad-version",
        ),
        pytest.param({"url": A2A_URL, "protocolVersion": "0.2.5"}, id="0.2"),
        pytest.param(
            {**GOOGLE_CARD, "url": "https://agent.googleapis.com/v1/rest"},
            id="http-json-off-agenthub",
        ),
        pytest.param(None, id="not-json"),
        pytest.param([V1_JSONRPC], id="not-an-object"),
    ],
)
def test_select_interface_finds_none(card: Any) -> None:
    assert _select_interface(card, A2A_URL) is None


class _Transport(httpx.MockTransport):
    """Records requests and whether the client using it was closed."""

    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self.closed = False

        def _record(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return handler(request)

        super().__init__(_record)

    async def aclose(self) -> None:
        self.closed = True


def _served_card(
    by_version: dict[str, httpx.Response],
) -> Callable[[httpx.Request], httpx.Response]:
    """Answer the card GET per A2A-Version, 400 for a version not listed."""

    def _handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == CARD_URL
        version = request.headers.get("A2A-Version", "")
        return by_version.get(version, httpx.Response(400, text="no endpoint"))

    return _handle


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[_Transport, dict[str, Any]]:
    """Point the client at AgentHub through a mock transport; capture the factory."""
    import uipath.platform as uipath_platform

    async def _retrieve(**_: Any) -> SimpleNamespace:
        return SimpleNamespace(a2a_url=A2A_URL)

    sdk = SimpleNamespace(
        remote_a2a=SimpleNamespace(retrieve_async=_retrieve),
        _config=SimpleNamespace(secret="robot-token"),
    )
    monkeypatch.setattr(uipath_platform, "UiPath", lambda: sdk)
    monkeypatch.setattr(a2a_tool, "get_execution_folder_path", lambda: "Shared")
    transport = _Transport(handler)
    monkeypatch.setattr(
        a2a_tool,
        "get_httpx_client_kwargs",
        lambda **kwargs: {"headers": kwargs["headers"], "transport": transport},
    )

    captured: dict[str, Any] = {}
    real_create = ClientFactory.create

    def _create(self: ClientFactory, card: AgentCard) -> Any:
        captured["card"] = card
        captured["bindings"] = list(self._config.supported_protocol_bindings)
        return real_create(self, card)

    monkeypatch.setattr(ClientFactory, "create", _create)
    return transport, captured


def _only_interface(captured: dict[str, Any]) -> AgentInterface:
    interfaces = list(captured["card"].supported_interfaces)
    assert len(interfaces) == 1
    return interfaces[0]


async def test_probe_reads_the_served_card_with_the_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = {"supportedInterfaces": [V1_JSONRPC]}
    transport, captured = _wire(
        monkeypatch, _served_card({"1.0": httpx.Response(200, json=card)})
    )
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")

    await client.get()

    [request] = transport.requests
    assert str(request.url) == CARD_URL
    assert request.headers["Authorization"] == "Bearer robot-token"
    assert request.headers["A2A-Version"] == "1.0"
    interface = _only_interface(captured)
    assert (interface.url, interface.protocol_binding, interface.protocol_version) == (
        A2A_URL,
        "JSONRPC",
        "1.0",
    )
    assert captured["bindings"] == ["JSONRPC"]
    await client.dispose()


async def test_probe_asks_for_0_3_when_agenthub_has_no_1_0_interface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport, captured = _wire(
        monkeypatch, _served_card({"0.3": httpx.Response(200, json=GOOGLE_CARD)})
    )
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")

    await client.get()

    assert [r.headers["A2A-Version"] for r in transport.requests] == ["1.0", "0.3"]
    interface = _only_interface(captured)
    assert (interface.url, interface.protocol_binding, interface.protocol_version) == (
        REST_URL,
        "HTTP+JSON",
        "0.3",
    )
    assert captured["bindings"] == ["HTTP+JSON"]
    await client.dispose()


@pytest.mark.parametrize(
    ("by_version", "status", "message"),
    [
        pytest.param(
            {"1.0": httpx.Response(404, text="Agent card not cached.")},
            404,
            "Agent card not cached.",
            id="not-found",
        ),
        pytest.param(
            {"0.3": httpx.Response(503, text="unavailable")},
            503,
            "unavailable",
            id="0.3-unavailable",
        ),
        pytest.param({}, 400, "no endpoint", id="no-version"),
    ],
)
async def test_probe_failure_raises_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
    by_version: dict[str, httpx.Response],
    status: int,
    message: str,
) -> None:
    transport, captured = _wire(monkeypatch, _served_card(by_version))
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")

    with pytest.raises(AgentRuntimeError) as raised:
        await client.get()

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.HTTP_ERROR
    )
    assert raised.value.error_info.status == status
    assert message in raised.value.error_info.detail
    assert "card" not in captured
    assert transport.closed


async def test_probe_network_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def _refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    transport, captured = _wire(monkeypatch, _refuse)
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")

    with pytest.raises(AgentRuntimeError, match="connection refused"):
        await client.get()

    assert "card" not in captured
    assert transport.closed


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(httpx.Response(200, text="<html>"), id="not-json"),
        pytest.param(
            httpx.Response(200, json={"url": A2A_URL, "preferredTransport": "GRPC"}),
            id="grpc-only",
        ),
    ],
)
async def test_card_without_a_usable_interface_raises(
    monkeypatch: pytest.MonkeyPatch, response: httpx.Response
) -> None:
    transport, captured = _wire(monkeypatch, _served_card({"1.0": response}))
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")

    with pytest.raises(AgentRuntimeError, match="no JSON-RPC or HTTP\\+JSON") as raised:
        await client.get()

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.A2A_NO_COMPATIBLE_INTERFACE
    )
    assert "card" not in captured
    assert transport.closed


async def test_client_sends_0_3_http_json_message_through_agenthub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[httpx.Request] = []
    card_server = _served_card({"0.3": httpx.Response(200, json=GOOGLE_CARD)})

    def _handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return card_server(request)
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "message": {
                    "messageId": "reply-1",
                    "contextId": "ctx-1",
                    "role": "ROLE_AGENT",
                    "content": [{"text": "pong"}],
                }
            },
        )

    _wire(monkeypatch, _handle)
    resource = AgentA2aResourceConfig(
        id="resource-id",
        name="agent",
        description="Gemini",
        is_enabled=True,
        slug="agent",
        folder_path="Shared",
        cached_agent_card=GOOGLE_CARD,
    )
    tools, clients = create_a2a_tools_and_clients([resource])

    result = await _send_a2a_message(
        await clients[0].get(),
        "agent",
        message="ping",
        task_id=None,
        context_id=None,
    )

    assert result == ("pong", "completed", None, "ctx-1")
    [request] = sent
    assert request.method == "POST"
    assert str(request.url) == f"{REST_URL}/v1/message:send"
    assert request.headers["A2A-Version"] == "0.3"
    assert request.headers["Authorization"] == "Bearer robot-token"
    body = json.loads(request.content)
    assert body["request"]["content"] == [{"text": "ping"}]
    assert "Image Generation" in tools[0].description
    await clients[0].dispose()
