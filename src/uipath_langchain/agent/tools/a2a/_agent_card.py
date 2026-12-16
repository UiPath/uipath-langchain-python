"""Discover the A2A binding on AgentHub before sending a message."""

from collections.abc import Iterator
from typing import Any
from urllib.parse import urlparse

import httpx
from a2a.types import AgentInterface
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode

JSONRPC = "JSONRPC"
HTTP_JSON = "HTTP+JSON"


async def resolve_interface(
    http_client: httpx.AsyncClient,
    a2a_url: str,
    resource_name: str,
    protocol_version: str | None = None,
) -> AgentInterface:
    """Pick the interface to call from the agent card AgentHub serves.

    AgentHub answers the card from its cache, with every interface pointing at
    AgentHub, but only for an A2A version the agent has an interface for: any
    other version gets a 400. An agent without a 1.0 interface therefore takes
    a second request, for 0.3.
    """
    card_url = f"{a2a_url.rstrip('/')}/.well-known/agent-card.json"
    if protocol_version is not None:
        protocol_version = _major_minor(protocol_version)
        if protocol_version not in {"1.0", "0.3"}:
            raise ValueError("protocol_version must be A2A 1.0 or 0.3")
    response = await _fetch_card(http_client, card_url, resource_name, protocol_version)
    if not response.is_success:
        raise _card_error(
            resource_name,
            f"GET {card_url} returned {response.status_code}: {response.text[:500]}",
            response.status_code,
        )

    try:
        card = response.json()
    except ValueError:
        card = None
    interface = select_interface(card, a2a_url, protocol_version)
    if interface is None:
        requested = protocol_version or "1.0 or 0.3"
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.A2A_NO_COMPATIBLE_INTERFACE,
            title=f"Remote A2A agent '{resource_name}' cannot be called",
            detail=(
                f"The agent card AgentHub serves at {card_url} advertises no "
                f"JSON-RPC or HTTP+JSON interface for A2A {requested}."
            ),
            category=UiPathErrorCategory.DEPLOYMENT,
        )
    return interface


async def _fetch_card(
    http_client: httpx.AsyncClient,
    card_url: str,
    resource_name: str,
    protocol_version: str | None,
) -> httpx.Response:
    """Fall back on HTTP 400 only when the caller did not pin the version."""
    version = protocol_version or "1.0"
    # Share one retry across both versions. Only the card GET is safe to repeat.
    retry_available = True
    while True:
        try:
            response = await http_client.get(
                card_url, headers={"A2A-Version": version}, timeout=10.0
            )
        except httpx.HTTPError as e:
            if retry_available and isinstance(e, httpx.TransportError):
                retry_available = False
                continue
            raise _card_error(resource_name, f"GET {card_url} failed: {e}", None) from e
        if (
            response.status_code == 400
            and version == "1.0"
            and protocol_version is None
        ):
            version = "0.3"
            continue
        transient = response.status_code == 408 or response.is_server_error
        if not retry_available or not transient:
            return response
        retry_available = False


def _card_error(
    resource_name: str, detail: str, status: int | None
) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.HTTP_ERROR,
        title=f"Could not read the agent card of remote A2A agent '{resource_name}'",
        detail=detail,
        category=(
            UiPathErrorCategory.SYSTEM
            if status is None or status >= 500
            else UiPathErrorCategory.DEPLOYMENT
        ),
        status=status,
    )


def select_interface(
    card: Any, a2a_url: str, protocol_version: str | None = None
) -> AgentInterface | None:
    """Prefer JSON-RPC, then HTTP+JSON. Within each binding prefer 1.0 over 0.3."""
    if not isinstance(card, dict):
        return None

    for interface in _candidates(card):
        if (
            protocol_version is not None
            and interface.protocol_version != protocol_version
        ):
            continue
        if interface.protocol_binding == JSONRPC:
            interface.url = a2a_url
            return interface
        # The HTTP client sends the robot's bearer token to this URL.
        if _same_origin(interface.url, a2a_url):
            return interface
    return None


def restore_interface(endpoint: dict[str, Any], base_url: str) -> AgentInterface:
    """Revalidate the saved route before giving it the current job's bearer token."""
    url = endpoint.get("url")
    if (
        not isinstance(url, str)
        or not _is_http_endpoint(url)
        or not _same_origin(url, base_url)
    ):
        raise ValueError("Saved A2A endpoint is outside the current AgentHub origin")
    interface = select_interface({"supportedInterfaces": [endpoint]}, url)
    if interface is None:
        raise ValueError("Saved A2A interface has an unsupported binding or version")
    return interface


def _candidates(card: dict[str, Any]) -> Iterator[AgentInterface]:
    for binding in (JSONRPC, HTTP_JSON):
        for version in ("1.0", "0.3"):
            interface = _supported_interface(card, binding, version)
            if interface is None:
                continue
            # Only JSON-RPC 1.0 carries the tenant in params. AgentHub adds it for REST.
            tenant = (
                interface.get("tenant")
                if binding == JSONRPC and version == "1.0"
                else None
            )
            yield AgentInterface(
                url=interface["url"],
                protocol_binding=binding,
                protocol_version=version,
                tenant=tenant if isinstance(tenant, str) else "",
            )
        legacy = _legacy_url(card, binding)
        if legacy:
            yield AgentInterface(
                url=legacy, protocol_binding=binding, protocol_version="0.3"
            )


def select_protocol_version(cached_card: dict[str, Any] | None) -> str | None:
    """The conversational tool uses only the cached JSON-RPC endpoints."""
    if not isinstance(cached_card, dict):
        return None
    if _supported_interface(cached_card, JSONRPC, "1.0"):
        return "1.0"
    if _legacy_url(cached_card, JSONRPC, include_additional=False):
        return "0.3"
    return None


def _supported_interface(
    card: dict[str, Any], binding: str, version: str
) -> dict[str, Any] | None:
    interfaces = card.get("supportedInterfaces")
    if not isinstance(interfaces, list):
        return None
    for interface in interfaces:
        if (
            isinstance(interface, dict)
            and _is_http_endpoint(interface.get("url"))
            and _is_binding(interface.get("protocolBinding"), binding)
            and _major_minor(interface.get("protocolVersion")) == version
        ):
            return interface
    return None


def _legacy_url(
    card: dict[str, Any], binding: str, *, include_additional: bool = True
) -> str | None:
    if _major_minor(card.get("protocolVersion", "0.3.0")) != "0.3":
        return None
    if _is_http_endpoint(card.get("url")) and _is_binding(
        card.get("preferredTransport", JSONRPC), binding
    ):
        return card["url"]
    additional = card.get("additionalInterfaces")
    if include_additional and isinstance(additional, list):
        for interface in additional:
            if (
                isinstance(interface, dict)
                and _is_http_endpoint(interface.get("url"))
                and _is_binding(interface.get("transport"), binding)
            ):
                return interface["url"]
    return None


def _same_origin(url: str, other: str) -> bool:
    a, b = urlparse(url), urlparse(other)
    return (a.scheme.lower(), a.netloc.lower()) == (b.scheme.lower(), b.netloc.lower())


def _is_http_endpoint(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlparse(value)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _is_binding(value: Any, binding: str) -> bool:
    return isinstance(value, str) and value.strip().upper() == binding


def _major_minor(value: Any) -> str | None:
    """Compare two to four numeric components the same way as AgentHub."""
    if not isinstance(value, str):
        return None
    parts = value.strip().split(".")
    if not 2 <= len(parts) <= 4 or not all(
        part.isascii() and part.isdigit() and len(part) <= 10 for part in parts
    ):
        return None
    return f"{int(parts[0])}.{int(parts[1])}"
