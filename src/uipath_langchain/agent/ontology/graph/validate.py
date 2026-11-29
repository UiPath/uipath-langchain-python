"""Every name and operator of a request checked against the held ontology before it is sent: a
field that does not exist ("deliveryDate" on Shipment) or an operator that does not ("equals")
comes back at once with what does exist, instead of a round trip to the service."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Iterable

from uipath.platform.ontology import (
    Conditions,
    FilterOperator,
    RecordsAggregateQuery,
    RecordsCountQuery,
    RecordsQuery,
)

from uipath_langchain.agent.ontology.graph.held import HeldOntology
from uipath_langchain.agent.ontology.text import words


@dataclass(frozen=True)
class Problem:
    where: str
    message: str


class RequestValidator:
    def __init__(self, ontology: HeldOntology):
        self.ontology = ontology

    # ---- requests ---------------------------------------------------------------------------

    def check(
        self,
        obj: str,
        request: RecordsQuery | RecordsCountQuery | RecordsAggregateQuery,
    ) -> list[Problem]:
        problems = self._conditions(obj, request.conditions())
        if isinstance(request, RecordsQuery):
            problems += self._paths(obj, request.select, relationship_ok=True)
            problems += self._paths(
                obj, (s.lstrip("-") for s in request.sort), to_one_only=True
            )
        if isinstance(request, RecordsAggregateQuery):
            problems += self._paths(obj, request.group_by, to_one_only=True)
            for name, measure in request.measures.items():
                problems += self._paths(obj, measure.values(), to_one_only=True)
                problems += [
                    Problem(
                        f"measures/{name}",
                        f"'{agg}' is not a measure. Measures: count, sum, avg, min, max.",
                    )
                    for agg in measure
                    if agg not in ("count", "sum", "avg", "min", "max")
                ]
        return problems

    def _conditions(self, obj: str, groups: Iterable[Conditions]) -> list[Problem]:
        problems = []
        for group in groups:
            for field_path, operators in group.items():
                problems += self._paths(obj, [field_path], relationship_ok=True)
                for op in (
                    operators
                    if isinstance(operators, dict)
                    else ["(not an operator map)"]
                ):
                    if op not in FilterOperator.names():
                        problems.append(
                            Problem(
                                f"filter/{field_path}",
                                f"'{op}' on '{field_path}' is not an operator. Operators: {', '.join(sorted(FilterOperator.names()))}.",
                            )
                        )
        return problems

    def _paths(
        self,
        obj: str,
        paths: Iterable[str],
        to_one_only: bool = False,
        relationship_ok: bool = False,
    ) -> list[Problem]:
        out = []
        for p in paths:
            message = self.check_path(
                obj, p, to_one_only=to_one_only, relationship_ok=relationship_ok
            )
            if message:
                out.append(Problem(p, message))
        return out

    # ---- one path -----------------------------------------------------------------------------

    def check_path(
        self,
        obj: str,
        path: str,
        to_one_only: bool = False,
        relationship_ok: bool = False,
    ) -> str | None:
        """Why ``path`` names nothing on ``obj``, or None: each step a relationship of the object
        reached so far, the last a field of it (or the relationship itself where allowed)."""
        if obj not in self.ontology.objects:
            return f"No object '{obj}'. Objects: {', '.join(closest(obj, self.ontology.objects))}."
        current = obj
        steps = path.split(".")
        for i, step in enumerate(steps):
            last = i == len(steps) - 1
            fields = [p.name for p in self.ontology.properties(current)]
            if last and step in fields:
                return None
            rel = self.ontology.relationship(current, step)
            if rel:
                if to_one_only and not rel.to_one:
                    return f"'{step}' leads to many {rel.target} records; here only to-one relationships can be followed."
                if last:
                    if relationship_ok:
                        return None
                    names = [p.name for p in self.ontology.properties(rel.target)]
                    return f"'{path}' ends at the relationship '{step}'; name one of {rel.target}'s fields: {', '.join(closest(step, names, 8))}."
                current = rel.target
                continue
            return f"'{step}' is not a field or relationship of {current}. Did you mean: {', '.join(self.suggest(current, step))}?"
        return None

    def suggest(self, obj: str, name: str) -> list[str]:
        """What ``name`` probably meant on ``obj``: fields whose name, label or synonyms share its
        words ("deliveryDate": eta), the field path to a related record's field when the words
        name that record ("payer_name": DENIED_BY_PAYER.name), then the closest spellings."""
        asked = set(words(name))
        rels = self.ontology.relationships_from(obj)

        def meant(o: str, wanted: set[str]) -> list[str]:
            return [
                p.name
                for p in self.ontology.properties(o)
                if wanted
                & {w for text in (p.name, p.label, *p.synonyms) for w in words(text)}
            ]

        related = [
            f"{r.name}.{field_name}"
            for r in rels
            if r.to_one and asked & set(words(r.target) + words(r.name))
            for field_name in (
                meant(r.target, asked - set(words(r.target) + words(r.name)))
                or [
                    p.name
                    for p in self.ontology.properties(r.target)
                    if "name" in p.name.lower()
                ]
            )[:2]
        ]
        known = [p.name for p in self.ontology.properties(obj)] + [r.name for r in rels]
        return list(
            dict.fromkeys(meant(obj, asked)[:3] + related[:2] + closest(name, known))
        )[:5]


def closest(name: str, known: Iterable[str], n: int = 5) -> list[str]:
    names = list(known)
    close = difflib.get_close_matches(name, names, n=n, cutoff=0.4)
    close += [k for k in names if name.lower() in k.lower() and k not in close]
    return close[:n] or names[:n]
