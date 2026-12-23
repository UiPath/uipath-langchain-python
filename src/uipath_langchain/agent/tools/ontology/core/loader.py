"""Reads one ontology from the Ontology service into an :class:`OntologyGraph`.

The listing (``GET /graph``) names objects and links but no properties, so each
object's view is read too, a bounded number at a time. The client is a protocol:
``uipath.platform``'s ``OntologyService`` satisfies it, and so does a test double.
"""

import asyncio
from typing import Any, Mapping, Protocol

from .graph import OntologyGraph

#: Object views read at once while the graph is built.
MAX_CONCURRENT_OBJECT_READS = 8


class OntologyGraphSource(Protocol):
    """The two reads a graph is built from."""

    async def get_graph_async(self, ontology_id: str) -> Mapping[str, Any]:
        """``GET /ontology/{id}/graph``: objects and links."""
        ...

    async def get_object_async(
        self, ontology_id: str, object_name: str
    ) -> Mapping[str, Any]:
        """``GET /ontology/{id}/graph/objects/{name}``: one object with its properties."""
        ...


async def load_ontology_graph(
    source: OntologyGraphSource, ontology_id: str, name: str | None = None
) -> OntologyGraph:
    """Read the ontology's graph and every object's view into one graph."""
    graph = await source.get_graph_async(ontology_id)
    names = [str(o["name"]) for o in graph.get("objects") or [] if o and o.get("name")]
    gate = asyncio.Semaphore(MAX_CONCURRENT_OBJECT_READS)

    async def view(object_name: str) -> Mapping[str, Any]:
        async with gate:
            return await source.get_object_async(ontology_id, object_name)

    views = await asyncio.gather(*(view(n) for n in names))
    return OntologyGraph.from_service(
        name or ontology_id, graph, dict(zip(names, views, strict=True))
    )
