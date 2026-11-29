"""The neighbourhood an investigation reads: each record with everything one relationship away.

To-one related records come back as fields of the read, to-many relationships as lists; a
relationship that points at the object from an object it has none back to (an ontology that
declares no inverses) is read from the other side, filtered by the records' ids.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from uipath.platform.ontology import RecordsPage, RecordsQuery

from uipath_langchain.agent.ontology.graph.held import HeldOntology

STATE = re.compile(r"status|state|stage|type|category", re.I)


@dataclass(frozen=True)
class IncomingRead:
    object: str
    relationship: str
    select: list[str]

    def request(self, ids: list[str], limit: int = 100) -> RecordsQuery:
        return RecordsQuery(
            select=self.select,
            filter={self.relationship: {"in": ids}},
            page=RecordsPage(limit=limit),
        )


@dataclass(frozen=True)
class NeighbourhoodPlan:
    read: RecordsQuery
    incoming: list[IncomingRead] = field(default_factory=list)


class Neighbourhood:
    def __init__(
        self,
        ontology: HeldOntology,
        per_object: int = 10,
        per_related: int = 4,
        per_list: int = 8,
    ):
        self.ontology = ontology
        self.per_object = per_object
        self.per_related = per_related
        self.per_list = per_list

    def state(self, obj: str, limit: int) -> list[str]:
        """The fields that carry a record's state, most telling first: its key, status-like
        fields, coded fields, dates, amounts, names."""
        found = self.ontology.object(obj)
        if not found:
            return []
        ranked = sorted(
            found.properties,
            key=lambda p: (
                p.name != found.key,
                not STATE.search(p.name),
                not p.codes,
                p.kind not in ("date", "datetime"),
                p.kind != "number",
                "name" not in p.name.lower(),
            ),
        )
        return [p.name for p in ranked[:limit]]

    def plan(self, obj: str, prefer: set[str] | None = None) -> NeighbourhoodPlan:
        # Every relationship is named by field paths in the one select. The Ontology runtime writes
        # each path out as the request tree it stands for (FieldPaths, ontology-inference
        # query/records): a to-many path comes back as that relationship's list, so no expand
        # block is written.
        select = self.state(obj, self.per_object)
        reached = set()
        for rel in self.ontology.relationships_from(obj):
            width = self.per_related if rel.to_one else self.per_list
            select += [f"{rel.name}.{f}" for f in self.state(rel.target, width)]
            if not rel.to_one:
                reached.add(rel.target)
        incoming = [
            IncomingRead(
                rel.source, rel.name, [rel.name, *self.state(rel.source, self.per_list)]
            )
            for rel in self.ontology.relationships_into(obj)
            if rel.source != obj and rel.source not in reached and rel.to_one
        ]
        prefer = prefer or set()
        incoming.sort(key=lambda each: (each.object not in prefer, each.object))
        return NeighbourhoodPlan(RecordsQuery(select=select), incoming)
