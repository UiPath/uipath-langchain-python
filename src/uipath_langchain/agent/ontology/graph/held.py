"""The compiled graph held as a networkx multigraph: objects as nodes, relationships as edges
keyed by name, each carrying its cardinality and inverse."""

from __future__ import annotations

from itertools import pairwise

import networkx as nx  # type: ignore[import-untyped]
from uipath.platform.ontology import (
    OntologyGraphView,
    OntologyObjectView,
    OntologyPropertyView,
    OntologyRelationshipView,
)

MAX_HOPS = 4


class HeldOntology:
    """One ontology version, loaded once per session and asked in microseconds."""

    def __init__(self, answer: OntologyGraphView):
        self.answer = answer
        self.objects: dict[str, OntologyObjectView] = {
            o.name: o for o in answer.objects
        }
        self._graph = nx.MultiDiGraph()
        self._graph.add_nodes_from(self.objects)
        self._relationships: dict[tuple[str, str], OntologyRelationshipView] = {}
        for rel in answer.relationships:
            self._graph.add_edge(rel.source, rel.target, key=rel.name)
            self._relationships[(rel.source, rel.name)] = rel

    # ---- objects and fields ---------------------------------------------------------------------

    def object(self, name: str) -> OntologyObjectView | None:
        return self.objects.get(name)

    def properties(self, name: str) -> list[OntologyPropertyView]:
        obj = self.objects.get(name)
        return obj.properties if obj else []

    def property(self, obj: str, name: str) -> OntologyPropertyView | None:
        found = self.objects.get(obj)
        return found.property(name) if found else None

    # ---- relationships --------------------------------------------------------------------------

    def relationship(self, obj: str, name: str) -> OntologyRelationshipView | None:
        return self._relationships.get((obj, name))

    def relationships_from(self, obj: str) -> list[OntologyRelationshipView]:
        return [
            self._relationships[(obj, key)]
            for _, _, key in self._graph.out_edges(obj, keys=True)
        ]

    def relationships_into(self, obj: str) -> list[OntologyRelationshipView]:
        return [
            self._relationships[(source, key)]
            for source, _, key in self._graph.in_edges(obj, keys=True)
        ]

    def to_one(self, obj: str, name: str) -> bool:
        rel = self.relationship(obj, name)
        return bool(rel and rel.to_one)

    def target(self, obj: str, name: str) -> str | None:
        rel = self.relationship(obj, name)
        return rel.target if rel else None

    def path(self, start: str, end: str) -> list[str] | None:
        """The relationship names from ``start`` to ``end`` on the shortest connection, each
        followed in its own direction; None when nothing connects them within the hop limit."""
        try:
            nodes = nx.shortest_path(self._graph, start, end)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        if len(nodes) - 1 > MAX_HOPS:
            return None
        return [sorted(self._graph.get_edge_data(a, b))[0] for a, b in pairwise(nodes)]

    def nodes_on(self, start: str, end: str) -> list[str]:
        try:
            return list(nx.shortest_path(self._graph, start, end))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
