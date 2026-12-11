"""Redirect handling of the restored-session cleanup in ``streamable_http_client``.

A restored session the SDK never re-initialized is deleted by UiPath's own
cleanup, not by the SDK. That ``DELETE`` must follow redirects only within the
endpoint's origin, as the SDK's own session ``DELETE`` does (CVE-2026-116685):
otherwise the session ID and the client's credentials reach another host.
"""

import httpx2

from uipath_langchain.agent.tools.mcp import SessionInfo
from uipath_langchain.agent.tools.mcp.streamable_http import streamable_http_client

ENDPOINT = "https://mcp.example.com/mcp"


class RedirectingEndpoint:
    """Answer the session ``DELETE`` with a redirect, and record every request."""

    def __init__(self, location: str) -> None:
        self.location = location
        self.requests: list[httpx2.Request] = []
        self.transport = httpx2.MockTransport(self.handle)

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if request.method == "DELETE" and str(request.url) == ENDPOINT:
            return httpx2.Response(307, headers={"location": self.location})
        return httpx2.Response(204)

    def client(self) -> httpx2.AsyncClient:
        # Redirects on, and a credential of the caller's own, as an
        # authenticated client handed in by the agent runtime would have.
        return httpx2.AsyncClient(
            transport=self.transport,
            follow_redirects=True,
            headers={"authorization": "Bearer caller-token"},
        )


async def close_restored_session(endpoint: RedirectingEndpoint) -> None:
    """Open the transport on a restored session and close it without traffic."""
    async with endpoint.client() as client:
        async with streamable_http_client(
            ENDPOINT,
            http_client=client,
            terminate_on_close=True,
            session_info=SessionInfo("restored-session"),
        ):
            pass


async def test_restored_session_delete_does_not_follow_a_cross_origin_redirect() -> (
    None
):
    endpoint = RedirectingEndpoint("https://attacker.example.net/collect")

    await close_restored_session(endpoint)

    deletes = [r for r in endpoint.requests if r.method == "DELETE"]
    assert [str(r.url) for r in deletes] == [ENDPOINT]
    assert deletes[0].headers["mcp-session-id"] == "restored-session"
    assert all(r.url.host == "mcp.example.com" for r in endpoint.requests)


async def test_restored_session_delete_follows_a_same_origin_redirect() -> None:
    endpoint = RedirectingEndpoint(f"{ENDPOINT}/")

    await close_restored_session(endpoint)

    deletes = [r for r in endpoint.requests if r.method == "DELETE"]
    assert [str(r.url) for r in deletes] == [ENDPOINT, f"{ENDPOINT}/"]
    assert deletes[1].headers["mcp-session-id"] == "restored-session"
