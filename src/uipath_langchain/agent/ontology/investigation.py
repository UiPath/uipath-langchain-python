"""Investigations: why something happened, what is holding a record up, the state of one record.

Two strategies, tried in order by ``InvestigationFlow``:

- ``NeighbourhoodWalk`` reads the records the question names (its anchor) with everything one
  relationship away, in one joined request plus one read per incoming relationship, so each record
  is explained from its own related records, not only the first that fits.
- ``HypothesisChecks`` runs when no anchor can be read: each explanation is checked by a bounded
  tool agent that returns a typed ``Check`` (verdict and evidence); one about a single record stops
  at the first the data supports.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field
from uipath.platform.ontology import RecordsPage, RecordsQuery, RecordsResult

from uipath_langchain.agent.ontology.client import OntologyClient, OntologyRefused
from uipath_langchain.agent.ontology.framing import Frame
from uipath_langchain.agent.ontology.graph.held import HeldOntology
from uipath_langchain.agent.ontology.graph.validate import RequestValidator
from uipath_langchain.agent.ontology.graph.walk import Neighbourhood

MAX_INCOMING = 6
MAX_HYPOTHESES = 3
ANCHOR_LIMIT = 50


class Evidence(BaseModel):
    """The records an investigation read: the anchor's records with their to-one and to-many
    neighbours, the records that point at them, and the meanings of every code involved."""

    object: str
    records: list[dict[str, Any]] = Field(default_factory=list)
    related: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    codes: dict[str, dict[str, str]] = Field(default_factory=dict)

    def ids(self) -> list[str]:
        return [r["$id"] for r in self.records if "$id" in r]


class NeighbourhoodWalk:
    def __init__(
        self,
        client: OntologyClient,
        ontology: HeldOntology,
        neighbourhood: Neighbourhood | None = None,
        validator: RequestValidator | None = None,
        max_incoming: int = MAX_INCOMING,
    ):
        self.client = client
        self.ontology = ontology
        self.neighbourhood = neighbourhood or Neighbourhood(ontology)
        self.validator = validator or RequestValidator(ontology)
        self.max_incoming = max_incoming

    def can_walk(self, frame: Frame) -> bool:
        return bool(frame.anchor and frame.anchor.object in self.ontology.objects)

    async def gather(
        self, frame: Frame, prefer: set[str] | None = None
    ) -> Evidence | None:
        """The anchor's records and their neighbourhood; None when they cannot be read."""
        if not self.can_walk(frame):
            return None
        assert frame.anchor is not None
        obj = frame.anchor.object
        plan = self.neighbourhood.plan(obj, prefer)
        read = await self._anchor(obj, plan.read, frame)
        if read is None or not read.data:
            return None
        evidence = Evidence(
            object=obj, records=[r.model_dump(by_alias=True) for r in read.data]
        )
        incoming = plan.incoming[: self.max_incoming]
        for each in incoming:
            try:
                related = await self.client.read(
                    each.object, each.request(evidence.ids())
                )
            except OntologyRefused:
                continue  # the refusal is in the trace; the other neighbours still explain the record
            if related.data:
                evidence.related[f"{each.object} by {each.relationship}"] = [
                    r.model_dump(by_alias=True) for r in related.data
                ]
        involved = {obj, *(e.object for e in incoming)}
        involved |= {
            t for t in (self.ontology.target(obj, rel) for rel in plan.read.expand) if t
        }
        involved |= {
            t
            for t in (
                self.ontology.target(obj, s.split(".")[0])
                for s in plan.read.select
                if "." in s
            )
            if t
        }
        evidence.codes = {
            f"{o}.{p.name}": p.codes
            for o in sorted(involved)
            for p in self.ontology.properties(o)
            if p.codes
        }
        return evidence

    async def _anchor(
        self, obj: str, base: RecordsQuery, frame: Frame
    ) -> RecordsResult | None:
        """The anchor read by its filter; when that finds nothing and the question names a record,
        once more by the object's key (the filter may have named another identifier)."""
        assert frame.anchor is not None
        attempts = []
        if frame.anchor.filter:
            attempts.append(frame.anchor.filter)
        key = (self.ontology.object(obj) or None) and self.ontology.objects[obj].key
        if frame.named_record and key:
            attempts.append({key: {"eq": str(frame.named_record)}})
        for conditions in attempts:
            request = base.model_copy(
                update={"filter": conditions, "page": RecordsPage(limit=ANCHOR_LIMIT)}
            )
            problems = self.validator.check(obj, request)
            if problems:
                # The anchor names something the ontology does not hold: a wrong request.
                self.client.caught(
                    obj, request.body(), " ".join(p.message for p in problems)
                )
                continue
            try:
                answer = await self.client.read(obj, request)
            except OntologyRefused:
                continue
            if answer.data:
                return answer
        return None


# ---- explanations checked one by one -------------------------------------------------------------


class Verdict(StrEnum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    UNKNOWN = "unknown"


class Check(BaseModel):
    """One explanation checked against the data."""

    explanation: str = Field(description="The explanation checked.")
    verdict: Verdict = Field(
        description="supported, refuted or unknown, by what the data shows."
    )
    evidence: str = Field(
        description="For each record concerned, the records and values that decide it."
    )


#: (question, explanation) -> the typed check; a tool agent with ``Check`` as its response format.
Checker = Callable[[str, str], Awaitable[Check]]


class HypothesisChecks:
    def __init__(self, checker: Checker, max_hypotheses: int = MAX_HYPOTHESES):
        self.checker = checker
        self.max_hypotheses = max_hypotheses

    async def check(self, question: str, frame: Frame) -> list[Check]:
        ledger: list[Check] = []
        for hypothesis in frame.hypotheses[: self.max_hypotheses]:
            try:
                checked = await self.checker(question, hypothesis)
            except (
                Exception
            ) as error:  # a check that ran out of steps is unknown, not fatal
                checked = Check(
                    explanation=hypothesis,
                    verdict=Verdict.UNKNOWN,
                    evidence=f"The check stopped: {type(error).__name__}.",
                )
            ledger.append(checked)
            if checked.verdict is Verdict.SUPPORTED and not frame.each_record:
                break
        return ledger
