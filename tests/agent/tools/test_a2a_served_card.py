"""The Remote A2A tool picks its binding from the card AgentHub serves.

AgentHub serves ``{a2a_url}/.well-known/agent-card.json`` from its cache with
every interface pointing at AgentHub, and answers 400 when the agent has no
interface for the requested ``A2A-Version``.
"""

import json
from concurrent.futures import Future
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, Callable, Iterator, TypedDict
from unittest.mock import AsyncMock

import httpx
import pytest
from a2a.client import ClientCallContext, ClientFactory
from a2a.client.errors import A2AClientError, A2AClientTimeoutError
from a2a.helpers import new_text_message
from a2a.types import AgentCard, AgentInterface, GetTaskRequest, SendMessageRequest
from a2a.utils.errors import A2AError, MethodNotFoundError, TaskNotFoundError
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from uipath.agent.models.agent import AgentA2aResourceConfig
from uipath.platform.common._job_access_token import install_job_access_token

import uipath_langchain.agent.tools.a2a.a2a_tool as a2a_tool
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.tools.a2a._agent_card import select_interface
from uipath_langchain.agent.tools.a2a.a2a_tool import (
    A2aClient,
    _send_a2a_message,
    create_a2a_tools_and_clients,
)
from uipath_langchain.agent.tools.a2a.long_running import A2aPollSettings

A2A_URL = "https://alpha.uipath.com/org/tenant/agenthub_/a2a/remote/folder-key/agent"
REST_URL = f"{A2A_URL}/rest"
CARD_URL = f"{A2A_URL}/.well-known/agent-card.json"

V1_JSONRPC = {"url": A2A_URL, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
V1_HTTP_JSON = {
    "url": REST_URL,
    "protocolBinding": "HTTP+JSON",
    "protocolVersion": "1.0",
}
V03_JSONRPC = {**V1_JSONRPC, "protocolVersion": "0.3"}
V03_HTTP_JSON = {**V1_HTTP_JSON, "protocolVersion": "0.3"}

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
            {"supportedInterfaces": [V03_JSONRPC]},
            (A2A_URL, "JSONRPC", "0.3"),
            id="0.3-supported-jsonrpc",
        ),
        pytest.param(
            {"supportedInterfaces": [V03_HTTP_JSON]},
            (REST_URL, "HTTP+JSON", "0.3"),
            id="0.3-supported-http-json",
        ),
        pytest.param(
            {"supportedInterfaces": [V1_HTTP_JSON, V03_JSONRPC]},
            (A2A_URL, "JSONRPC", "0.3"),
            id="supported-jsonrpc-0.3-beats-http-json-1.0",
        ),
        pytest.param(
            {"supportedInterfaces": [V03_HTTP_JSON, V1_HTTP_JSON]},
            (REST_URL, "HTTP+JSON", "1.0"),
            id="supported-http-json-prefers-1.0",
        ),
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
    interface = select_interface(card, A2A_URL)

    assert interface is not None
    actual = (interface.url, interface.protocol_binding, interface.protocol_version)
    assert actual == expected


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
        pytest.param(
            {
                "supportedInterfaces": [
                    {**V03_HTTP_JSON, "url": "https://other.example/rest"}
                ]
            },
            id="0.3-supported-http-json-off-agenthub",
        ),
        pytest.param(None, id="not-json"),
        pytest.param([V1_JSONRPC], id="not-an-object"),
    ],
)
def test_select_interface_finds_none(card: Any) -> None:
    assert select_interface(card, A2A_URL) is None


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
    *,
    token: str = "robot-token",
) -> tuple[_Transport, dict[str, Any]]:
    """Point the client at AgentHub through a mock transport; capture the factory."""
    import uipath.platform as uipath_platform

    async def _retrieve(**_: Any) -> SimpleNamespace:
        return SimpleNamespace(a2a_url=A2A_URL)

    sdk = SimpleNamespace(
        remote_a2a=SimpleNamespace(retrieve_async=_retrieve),
        _config=SimpleNamespace(base_url="https://alpha.uipath.com/org/tenant"),
    )
    monkeypatch.setattr(uipath_platform, "UiPath", lambda: sdk)
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", token)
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


@pytest.mark.parametrize("failure", ["503", "timeout"])
async def test_discovery_retries_a_transient_get_once(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    versions: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        versions.append(request.headers["A2A-Version"])
        if len(versions) == 1:
            return httpx.Response(400)
        if len(versions) == 2:
            if failure == "timeout":
                raise httpx.ReadTimeout("too slow", request=request)
            return httpx.Response(503)
        return httpx.Response(200, json=GOOGLE_CARD)

    _, captured = _wire(monkeypatch, handle)
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
    try:
        await client.get()
        assert versions == ["1.0", "0.3", "0.3"]
        assert _only_interface(captured).url == REST_URL
    finally:
        await client.dispose()


async def test_repeated_discovery_failure_is_a_tool_error_without_a_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport, _ = _wire(monkeypatch, lambda _: httpx.Response(503))
    resource = AgentA2aResourceConfig(
        id="agent-id",
        name="agent",
        slug="agent",
        folder_path="Shared",
        description="Remote agent",
        cached_agent_card=GOOGLE_CARD,
    )
    tools, clients = create_a2a_tools_and_clients([resource])
    try:
        result = json.loads(await tools[0].ainvoke({"message": "hello"}))
        assert result["task_state"] == "error"
        assert "503" in result["agent_response"]
        assert [r.method for r in transport.requests] == ["GET", "GET"]
        assert transport.closed
    finally:
        await clients[0].dispose()


async def test_resume_rejects_an_off_origin_checkpoint_before_sending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport, _ = _wire(monkeypatch, lambda _: httpx.Response(200))
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
    try:
        with pytest.raises(ValueError, match="AgentHub"):
            await client.get({**V03_HTTP_JSON, "url": "https://other.example/rest"})
        assert not transport.requests
    finally:
        await client.dispose()


class _RunState(TypedDict, total=False):
    status: str
    text: str


@pytest.mark.parametrize("expired", [False, True], ids=["completed", "google-404"])
async def test_timer_resume_keeps_the_send_route_with_a_fresh_client(
    monkeypatch: pytest.MonkeyPatch, expired: bool
) -> None:
    working = {"id": "task1", "status": {"state": "TASK_STATE_WORKING"}}
    poll_url = f"{REST_URL}/v1/tasks/task1"
    settings = A2aPollSettings(initial_inline_wait=timedelta(0))

    def initial(request: httpx.Request) -> httpx.Response:
        if str(request.url) == CARD_URL:
            return httpx.Response(200, json={"supportedInterfaces": [V03_HTTP_JSON]})
        if request.method == "POST":
            return httpx.Response(200, json={"task": working})
        return httpx.Response(200, json=working)

    def resumed(request: httpx.Request) -> httpx.Response:
        # A new lookup would switch the running task to JSON-RPC.
        if str(request.url) == CARD_URL:
            return httpx.Response(200, json={"supportedInterfaces": [V1_JSONRPC]})
        if expired:
            return httpx.Response(
                404, json={"error": {"code": 404, "status": "NOT_FOUND"}}
            )
        return httpx.Response(
            200, json={"id": "task1", "status": {"state": "TASK_STATE_COMPLETED"}}
        )

    async def invoke(state: _RunState) -> _RunState:
        client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
        try:
            text, status, _, _ = await _send_a2a_message(
                client,
                "agent",
                message="run",
                task_id=None,
                context_id=None,
                poll_settings=settings,
            )
            return {"text": text, "status": status}
        finally:
            await client.dispose()

    builder = StateGraph(_RunState)
    builder.add_node("call", invoke)
    builder.add_edge(START, "call")
    builder.add_edge("call", END)
    graph = builder.compile(checkpointer=MemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "resume"}}
    first, _ = _wire(monkeypatch, initial)
    result = await graph.ainvoke({"status": "new"}, config)
    interrupt = result["__interrupt__"][0]
    assert [r.method for r in first.requests] == ["GET", "POST", "GET"]

    second, _ = _wire(monkeypatch, resumed, token="new-token")
    wake = {"resumeTime": interrupt.value.resume_time.isoformat()}
    final = await graph.ainvoke(Command(resume={interrupt.id: wake}), config)
    assert [(r.method, str(r.url)) for r in second.requests] == [("GET", poll_url)]
    assert second.requests[0].headers["Authorization"] == "Bearer new-token"
    assert second.requests[0].headers["A2A-Version"] == "0.3"
    assert first.closed
    assert second.closed
    if expired:
        assert final["status"] == "error"
        assert "agent received the message, but task task1" in final["text"]
    else:
        assert final["status"] == "completed"


@pytest.mark.parametrize(
    ("pin", "version"), [("0.3", "0.3"), ("0.3.0", "0.3"), ("1.0", "1.0")]
)
async def test_deprecated_protocol_version_restricts_a_blended_card(
    monkeypatch: pytest.MonkeyPatch, pin: str, version: str
) -> None:
    card = {"url": A2A_URL, "supportedInterfaces": [V1_JSONRPC]}
    transport, captured = _wire(
        monkeypatch, _served_card({version: httpx.Response(200, json=card)})
    )
    with pytest.warns(DeprecationWarning, match="protocol_version"):
        client = A2aClient(AgentCard(name="Agent"), "agent", protocol_version=pin)
    try:
        await client.get()
        assert _only_interface(captured).protocol_version == version
        assert [r.headers["A2A-Version"] for r in transport.requests] == [version]
    finally:
        await client.dispose()


async def test_probe_reads_the_served_card_with_the_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = {"supportedInterfaces": [{**V1_JSONRPC, "tenant": "team"}]}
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
    assert interface.tenant == "team"
    assert captured["bindings"] == ["JSONRPC"]
    await client.dispose()


@pytest.fixture
def job_host() -> Iterator[None]:
    def request(scopes: str | None) -> Future[Any]:
        answer: Future[Any] = Future()
        answer.set_result("current-token")
        return answer

    uninstall = install_job_access_token(request)
    yield
    uninstall()


@pytest.mark.parametrize(
    "endpoint", [None, V1_HTTP_JSON], ids=["discovered", "restored"]
)
async def test_client_connects_with_the_current_token_of_the_job(
    monkeypatch: pytest.MonkeyPatch, job_host: None, endpoint: dict[str, Any] | None
) -> None:
    card = {"supportedInterfaces": [V1_JSONRPC]}
    _wire(
        monkeypatch,
        _served_card({"1.0": httpx.Response(200, json=card)}),
        token="starting-token",
    )
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
    try:
        await client.get(endpoint)
        assert client._http_client is not None
        assert client._http_client.headers["Authorization"] == "Bearer current-token"
    finally:
        await client.dispose()


async def test_call_after_a_failed_token_lookup_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = {"supportedInterfaces": [V03_HTTP_JSON]}
    reply = {
        "messageId": "reply-1",
        "role": "ROLE_AGENT",
        "content": [{"text": "pong"}],
    }

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=card)
        return httpx.Response(200, json={"message": reply})

    transport, _ = _wire(monkeypatch, handle)
    monkeypatch.setattr(
        a2a_tool,
        "get_access_token_async",
        AsyncMock(side_effect=[TimeoutError("no answer"), "current-token"]),
    )
    resource = AgentA2aResourceConfig(
        id="agent-id",
        name="agent",
        slug="agent",
        folder_path="Shared",
        description="Remote agent",
        cached_agent_card=GOOGLE_CARD,
    )
    tools, clients = create_a2a_tools_and_clients([resource])
    try:
        failed = json.loads(await tools[0].ainvoke({"message": "ping"}))
        assert failed == {"agent_response": "Error: no answer", "task_state": "error"}
        assert transport.requests == []

        answered = json.loads(await tools[0].ainvoke({"message": "ping"}))
        assert answered == {"agent_response": "pong", "task_state": "completed"}
        assert [(r.method, r.headers["Authorization"]) for r in transport.requests] == [
            ("GET", "Bearer current-token"),
            ("POST", "Bearer current-token"),
        ]
    finally:
        await clients[0].dispose()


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
    if status == 404:
        assert [r.method for r in transport.requests] == ["GET"]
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


@pytest.mark.parametrize(
    ("card_version", "card"),
    [
        pytest.param("0.3", GOOGLE_CARD, id="legacy-card"),
        pytest.param(
            "1.0", {"supportedInterfaces": [V03_HTTP_JSON]}, id="supported-only"
        ),
    ],
)
async def test_client_sends_0_3_http_json_message_through_agenthub(
    monkeypatch: pytest.MonkeyPatch, card_version: str, card: dict[str, Any]
) -> None:
    sent: list[httpx.Request] = []
    card_server = _served_card({card_version: httpx.Response(200, json=card)})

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
                    "content": [
                        {"text": "pong"},
                        {"file": {"fileWithBytes": "iVBORw0KGgo="}},
                    ],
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
    assert body["message"]["content"] == [{"text": "ping"}]
    assert body["message"]["messageId"]
    assert body["configuration"]["acceptedOutputModes"] == ["text"]
    assert "Image Generation" in tools[0].description
    await clients[0].dispose()


async def test_client_closes_http_pool_when_factory_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport, _ = _wire(
        monkeypatch, _served_card({"0.3": httpx.Response(200, json=GOOGLE_CARD)})
    )

    def _fail(self: ClientFactory, card: AgentCard) -> None:
        raise ValueError("factory failed")

    monkeypatch.setattr(ClientFactory, "create", _fail)
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
    with pytest.raises(ValueError, match="factory failed"):
        await client.get()
    assert transport.closed


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(
            {"history": [{"role": "ROLE_AGENT", "content": [{"text": "answer"}]}]},
            id="history-without-status-message",
        ),
        pytest.param(
            {
                "artifacts": [
                    {
                        "artifactId": "a1",
                        "parts": [
                            {"text": "answer"},
                            {"file": {"fileWithBytes": "iVBORw0KGgo="}},
                        ],
                    }
                ]
            },
            id="text-with-binary-attachment",
        ),
    ],
)
async def test_0_3_rest_poll_skips_previous_turn_and_reads_answer(
    monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any]
) -> None:
    card_server = _served_card({"0.3": httpx.Response(200, json=GOOGLE_CARD)})
    task = {"id": "task1", "contextId": "ctx1"}
    working = {"state": "TASK_STATE_WORKING", "timestamp": "2026-03-20T12:00:00Z"}
    previous = {
        "state": "TASK_STATE_INPUT_REQUIRED",
        "timestamp": "2026-03-20T11:58:00Z",
        "message": {"role": "ROLE_AGENT", "content": [{"text": "previous question"}]},
    }
    polls = iter(
        [
            {**task, "status": previous},
            {**task, "status": {"state": "TASK_STATE_COMPLETED"}, **answer},
        ]
    )

    def _handle(request: httpx.Request) -> httpx.Response:
        if str(request.url) == CARD_URL:
            return card_server(request)
        assert request.headers["A2A-Version"] == "0.3"
        assert request.headers["Authorization"] == "Bearer robot-token"
        if request.method == "POST":
            message = json.loads(request.content)["message"]
            assert message["taskId"] == "task1"
            assert message["contextId"] == "ctx1"
            return httpx.Response(200, json={"task": {**task, "status": working}})
        assert str(request.url) == f"{REST_URL}/v1/tasks/task1"
        return httpx.Response(200, json=next(polls))

    transport, _ = _wire(monkeypatch, _handle)
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
    try:
        result = await _send_a2a_message(
            await client.get(),
            "agent",
            message="continue",
            task_id="task1",
            context_id="ctx1",
            poll_settings=A2aPollSettings(inline_poll_interval=timedelta(0)),
        )
    finally:
        await client.dispose()

    assert result == ("answer", "completed", "task1", "ctx1")
    calls = [r.method for r in transport.requests if str(r.url) != CARD_URL]
    assert calls == ["POST", "GET", "GET"]


async def _poll_legacy_task(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[httpx.Request], httpx.Response],
    context: ClientCallContext | None = None,
) -> None:
    card_server = _served_card({"0.3": httpx.Response(200, json=GOOGLE_CARD)})

    def handle(request: httpx.Request) -> httpx.Response:
        if str(request.url) == CARD_URL:
            return card_server(request)
        return respond(request)

    _wire(monkeypatch, handle)
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
    try:
        connected = await client.get()
        await connected.get_task(
            GetTaskRequest(id="a/b?c", history_length=0), context=context
        )
    finally:
        await client.dispose()


async def test_rest_poll_preserves_call_options_and_encodes_task_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{REST_URL}/v1/tasks/a%2Fb%3Fc?historyLength=0"
        assert request.headers["Authorization"] == "Bearer robot-token"
        assert request.headers["A2A-Version"] == "0.3"
        assert request.headers["A2A-Extensions"] == "urn:example"
        assert request.headers["X-A2A-Extensions"] == "urn:example"
        assert request.extensions["timeout"]["read"] == 2.5
        return httpx.Response(
            200, json={"id": "a/b?c", "status": {"state": "TASK_STATE_COMPLETED"}}
        )

    context = ClientCallContext(
        timeout=2.5, service_parameters={"A2A-Extensions": "urn:example"}
    )
    await _poll_legacy_task(monkeypatch, respond, context)
    assert context.service_parameters == {"A2A-Extensions": "urn:example"}


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (404, {"type": "TaskNotFoundError", "message": "gone"}, TaskNotFoundError),
        (404, {}, TaskNotFoundError),
        (404, {"error": {"code": 404, "status": "NOT_FOUND"}}, TaskNotFoundError),
        (404, {"type": "MethodNotFoundError"}, MethodNotFoundError),
        (503, {"message": "unavailable"}, A2AClientError),
        (503, ["unavailable"], A2AClientError),
    ],
)
async def test_rest_poll_preserves_error_type_and_http_cause(
    monkeypatch: pytest.MonkeyPatch, status: int, body: object, expected: type[A2AError]
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    with pytest.raises(expected) as caught:
        await _poll_legacy_task(monkeypatch, respond)

    # Long-running calls use the original status to decide whether to retry.
    cause = caught.value.__cause__
    assert isinstance(cause, httpx.HTTPStatusError)
    assert cause.response.status_code == status


async def test_untyped_404_on_send_is_not_a_lost_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if str(request.url) == CARD_URL:
            return httpx.Response(200, json=GOOGLE_CARD)
        return httpx.Response(404, json={"error": {"code": 404, "status": "NOT_FOUND"}})

    transport, _ = _wire(monkeypatch, handle)
    client = A2aClient(AgentCard(name="Agent"), resource_name="agent")
    try:
        connected = await client.get()
        request = SendMessageRequest(message=new_text_message("hello"))
        send = connected.send_message(request)
        with pytest.raises(MethodNotFoundError):
            await anext(send)
        assert [r.method for r in transport.requests] == ["GET", "POST"]
    finally:
        await client.dispose()


async def test_rest_poll_maps_http_timeout_to_sdk_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(A2AClientTimeoutError):
        await _poll_legacy_task(monkeypatch, timeout)
