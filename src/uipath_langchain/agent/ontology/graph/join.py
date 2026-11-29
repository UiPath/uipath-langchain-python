"""Joins planned from the ontology's relationships: the model names the fields it wants as
``Object.field`` (as the context lists them) and the planner writes each as a field path from
the object read, along the shortest relationship path. One request carries every join; the model
never composes a path or guesses a join field."""

from __future__ import annotations

from dataclasses import dataclass

from uipath.platform.ontology import Conditions, RecordsPage, RecordsQuery

from uipath_langchain.agent.ontology.graph.held import HeldOntology


class JoinError(ValueError):
    """A field the planner cannot reach from the object read."""


@dataclass(frozen=True)
class PlannedPath:
    path: str
    to_one: bool  # every step to-one: usable in sort and in an aggregate's groups


class JoinPlanner:
    def __init__(self, ontology: HeldOntology):
        self.ontology = ontology

    def path(self, root: str, qualified: str) -> PlannedPath:
        """``Object.field`` as a field path from ``root``: "Customer.customerName" from
        SalesOrder is "placedBy.customerName". A plain name, or one of ``root``'s own, is
        returned as written."""
        obj, _, field_name = qualified.rpartition(".")
        if not obj or obj == root or obj not in self.ontology.objects:
            return PlannedPath(qualified if obj != root else field_name, True)
        steps = self.ontology.path(root, obj)
        if steps is None:
            raise JoinError(f"No relationship path leads from {root} to {obj}.")
        to_one, current = True, root
        for step in steps:
            to_one = to_one and self.ontology.to_one(current, step)
            current = self.ontology.target(current, step) or current
        return PlannedPath(".".join([*steps, field_name]), to_one)

    def read(
        self,
        root: str,
        fields: list[str],
        conditions: Conditions | None = None,
        sort: list[str] | None = None,
        limit: int = 50,
    ) -> RecordsQuery:
        """One records request for ``root`` naming fields and conditions as ``Object.field``."""
        select = [self.path(root, f).path for f in fields]
        filter_ = {
            self.path(root, f).path: ops for f, ops in (conditions or {}).items()
        }
        ordered = []
        for s in sort or []:
            descending = s.startswith("-")
            planned = self.path(root, s.lstrip("-"))
            if not planned.to_one:
                raise JoinError(
                    f"'{s}' is reached through a to-many relationship; sort by a field of {root} or a to-one record."
                )
            ordered.append(("-" if descending else "") + planned.path)
        return RecordsQuery(
            select=select,
            filter=filter_,
            sort=ordered,
            page=RecordsPage(limit=min(limit, 200)),
        )
