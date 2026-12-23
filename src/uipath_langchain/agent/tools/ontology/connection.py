"""Reaching one deployed ontology on the Ontology service, the first time a tool is used.

``main``'s checks, reused as they are: the id is a safe path segment, the SDK
exposes the Ontology client, and the ontology is ``DEPLOYED``. One more: the
client must read an object's view (``get_object_async``), which the graph is
built from; an older ``uipath-platform`` without it fails with a message that
says to upgrade, not with an ``AttributeError`` in the middle of a run.
"""

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from uipath.runtime.errors import UiPathErrorCategory

from ...exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from ..datafabric_tool.ontology.ontology_service_client import (
    OntologyServiceClient,
    ensure_deployed,
    ontology_label,
    resolve_ontology_client,
    validate_ontology_id,
)
from .core import OntologyGraphSource


@dataclass(frozen=True)
class OntologyConnection:
    """One deployed ontology and the client that reads it."""

    client: OntologyServiceClient
    graph_source: OntologyGraphSource
    ontology_id: str
    label: str
    description: str = ""


#: How a query reaches its ontology; called once, on first use.
Connect = Callable[[], Awaitable[OntologyConnection]]


async def connect_with_sdk(sdk: Any, ontology_id: str | None) -> OntologyConnection:
    """Check ``ontology_id`` and reach it through ``sdk.ontology``."""
    checked_id = validate_ontology_id(ontology_id)
    client = resolve_ontology_client(sdk)
    if not callable(getattr(client, "get_object_async", None)):
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.ONTOLOGY_SERVICE_UNAVAILABLE,
            title="The Ontology service client cannot read objects",
            detail=(
                "The installed uipath-platform has no OntologyService.get_object_async, "
                "which the ontology tools build their graph from. Upgrade "
                "uipath-platform to a version that includes it."
            ),
            category=UiPathErrorCategory.DEPLOYMENT,
        )
    details = await client.get_async(checked_id)
    ensure_deployed(details, checked_id)
    return OntologyConnection(
        client=client,
        graph_source=client,  # type: ignore[arg-type]  # get_object_async checked above
        ontology_id=checked_id,
        label=ontology_label(details, checked_id),
        description=details.description or "",
    )
