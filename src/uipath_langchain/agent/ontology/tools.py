"""The agent's tools: each one a typed argument model, checked against the held ontology before it
is sent, sent through ``OntologyClient``, answered as compact JSON a model reads.

The argument models are the tools' schemas (LangChain ``StructuredTool``), so the model builds every
request from the tool's own schema and a wrong name never leaves the process. Behaviour that adjusts
a request is a small class in a list: an ``AggregateAdjuster`` changes an aggregate before it is
sent (amounts grouped by currency), an ``EmptyReadRetry`` writes a second read when the first found
nothing (a name spelled differently from the source). A new one is a new class in the list.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field
from uipath.platform.ontology import (
    TEXT_MATCHES,
    Conditions,
    RecordsAggregateQuery,
    RecordsCountQuery,
    RecordsPage,
    RecordsQuery,
)

from uipath_langchain.agent.ontology.client import OntologyClient, OntologyRefused
from uipath_langchain.agent.ontology.graph.held import HeldOntology
from uipath_langchain.agent.ontology.graph.join import JoinError, JoinPlanner
from uipath_langchain.agent.ontology.graph.terms import ContextBuilder
from uipath_langchain.agent.ontology.graph.validate import Problem, RequestValidator

MAX_ANSWER = 12_000

CONDITIONS = (
    "Conditions, all of which must hold: {field: {operator: value}}. A field is the object's own, a field "
    "path through its relationships ('placedBy.customerName'; through a to-many one kept when a related "
    "record matches), or a relationship itself. Operators: eq, ne, gt, gte, lt, lte, in, nin (lists), "
    "contains, startsWith, endsWith (text), isNull (true/false); on a relationship: eq or in (the related "
    "record's $id or key), isEmpty (true: none related, false: some)."
)
ALTERNATIVES = "Alternatives: kept when any ONE of these condition sets holds, beside every condition in filter."


# ---- the tools' arguments ------------------------------------------------------------------------


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FindArguments(_Arguments):
    question_text: str = Field(description="The words to look up in the ontology.")


class DescribeArguments(_Arguments):
    object_name: str = Field(description="The object to describe.")


class ReadArguments(_Arguments):
    """Read records of one object; joins as field paths."""

    object_name: str = Field(description="The object read (e.g. SalesOrder).")
    select: list[str] = Field(
        default_factory=list,
        description="Its fields, or field paths ('placedBy.customerName'; a to-many path returns a list). Empty: every own field.",
    )
    filter: Conditions = Field(default_factory=dict, description=CONDITIONS)
    any_of: list[Conditions] = Field(default_factory=list, description=ALTERNATIVES)
    sort: list[str] = Field(
        default_factory=list,
        description="Fields or to-one field paths; '-' for descending.",
    )
    limit: int = Field(50, description="At most this many records, up to 200.")

    def request(self) -> RecordsQuery:
        return RecordsQuery(
            select=self.select,
            filter=self.filter,
            any_of=self.any_of,
            sort=self.sort,
            page=RecordsPage(limit=min(self.limit, 200)),
        )


class PlanReadArguments(_Arguments):
    """Read records of one object naming every field as Object.field; the joins are planned for you."""

    object_name: str = Field(
        description="The object read: the one whose records the answer lists."
    )
    fields: list[str] = Field(
        description="Fields as Object.field, the way the context names them (Customer.customerName)."
    )
    conditions: Conditions = Field(
        default_factory=dict,
        description="{Object.field: {operator: value}}. " + CONDITIONS,
    )
    sort: list[str] = Field(
        default_factory=list,
        description="Object.field, '-' for descending; to-one records only.",
    )
    limit: int = Field(50, description="At most this many records, up to 200.")


class CountArguments(_Arguments):
    """How many records of one object match."""

    object_name: str = Field(description="The object counted.")
    filter: Conditions = Field(default_factory=dict, description=CONDITIONS)
    any_of: list[Conditions] = Field(default_factory=list, description=ALTERNATIVES)

    def request(self) -> RecordsCountQuery:
        return RecordsCountQuery(filter=self.filter, any_of=self.any_of)


class AggregateArguments(_Arguments):
    """Totals and groups of one object's records."""

    object_name: str = Field(description="The object whose records are reduced.")
    group_by: list[str] = Field(
        default_factory=list, description="Fields or to-one field paths; not amounts."
    )
    measures: dict[str, dict[str, str]] = Field(
        description="1 to 5, each {name: {aggregate: field}}; aggregate is count, sum, avg, min or max "
        "(describe_object lists each field's). Count records by the object's key."
    )
    filter: Conditions = Field(
        default_factory=dict, description=CONDITIONS + " To-one paths only."
    )
    any_of: list[Conditions] = Field(default_factory=list, description=ALTERNATIVES)
    limit: int = Field(50, description="At most this many groups, up to 200.")

    def request(self) -> RecordsAggregateQuery:
        return RecordsAggregateQuery(
            group_by=self.group_by,
            measures=self.measures,
            filter=self.filter,
            any_of=self.any_of,
            page=RecordsPage(limit=min(self.limit, 200)),
        )


class SqlArguments(_Arguments):
    """One SELECT over the objects, only when no other tool can say it."""

    statement: str = Field(
        description="Objects as tables; join a relationship (JOIN Customer c ON o.placedBy = c), never compare it "
        "with a value. COUNT(column) only; aliases on aggregates; no subqueries; a WHERE or a LIMIT."
    )


# ---- request adjustments -------------------------------------------------------------------------


class AggregateAdjuster(Protocol):
    def adjust(
        self, ontology: HeldOntology, object_name: str, request: RecordsAggregateQuery
    ) -> RecordsAggregateQuery: ...


class PerCurrencyGrouping:
    """An amount the ontology describes as in a currency is never added across currencies: the
    aggregate is grouped by the object's currency field too."""

    def adjust(
        self, ontology: HeldOntology, object_name: str, request: RecordsAggregateQuery
    ) -> RecordsAggregateQuery:
        properties = {p.name: p for p in ontology.properties(object_name)}
        currency = next(
            (name for name in properties if "currency" in name.lower()), None
        )
        if not currency or currency in request.group_by:
            return request
        summed = any(
            aggregate in ("sum", "avg")
            and "currenc" in _description(properties.get(field_name))
            for measure in request.measures.values()
            for aggregate, field_name in measure.items()
        )
        return (
            request.model_copy(update={"group_by": [*request.group_by, currency]})
            if summed
            else request
        )


def _description(found: Any) -> str:
    return ((found.description if found else None) or "").lower()


class EmptyReadRetry(Protocol):
    def retry(self, request: RecordsQuery) -> RecordsQuery | None: ...


class DistinctiveWordRetry:
    """A multi-word text match that found nothing, narrowed to its longest word as a contains: a
    name spelled differently from the source ("Miller Plumbing") is still found by the word both
    spell alike. No language's spelling rules; the source's accent-insensitive search is the real
    answer and this only stands in for it."""

    def retry(self, request: RecordsQuery) -> RecordsQuery | None:
        narrowed = {
            f: dict(self._narrowed(op, v) for op, v in ops.items())
            for f, ops in request.filter.items()
        }
        return (
            request.model_copy(update={"filter": narrowed})
            if narrowed != request.filter
            else None
        )

    @staticmethod
    def _narrowed(op: str, value: Any) -> tuple[str, Any]:
        if op in TEXT_MATCHES and isinstance(value, str):
            parts = [w for w in re.findall(r"\w+", value) if len(w) >= 4]
            if len(parts) > 1:
                return "contains", max(parts, key=len)
        return op, value


# ---- the toolkit ---------------------------------------------------------------------------------


class OntologyToolkit:
    """The tools over one ontology: two answered from the held graph, the rest one request each."""

    def __init__(
        self,
        client: OntologyClient,
        ontology: HeldOntology,
        contexts: ContextBuilder,
        validator: RequestValidator | None = None,
        planner: JoinPlanner | None = None,
        adjusters: Sequence[AggregateAdjuster] = (PerCurrencyGrouping(),),
        retries: Sequence[EmptyReadRetry] = (DistinctiveWordRetry(),),
    ):
        self.client = client
        self.ontology = ontology
        self.contexts = contexts
        self.validator = validator or RequestValidator(ontology)
        self.planner = planner or JoinPlanner(ontology)
        self.adjusters = tuple(adjusters)
        self.retries = tuple(retries)

    def with_client(self, client: OntologyClient) -> "OntologyToolkit":
        """The same toolkit sending through ``client``: one per question, everything else shared."""
        return OntologyToolkit(
            client,
            self.ontology,
            self.contexts,
            self.validator,
            self.planner,
            self.adjusters,
            self.retries,
        )

    # ---- answered from the held graph -------------------------------------------------------

    async def find_in_ontology(self, question_text: str) -> str:
        return self.contexts.context(question_text).json_for_model()

    async def describe_object(self, object_name: str) -> str:
        found = self.ontology.object(object_name)
        if not found:
            return f"No object '{object_name}'. Objects: {', '.join(sorted(self.ontology.objects))}."
        view = found.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True)
        view["relationships"] = [
            r.model_dump(by_alias=True, exclude_none=True)
            for r in self.ontology.relationships_from(object_name)
        ]
        return compact(view)

    # ---- sent to the service ------------------------------------------------------------------

    async def read_records(self, **arguments: Any) -> str:
        parsed = ReadArguments(**arguments)
        return await self._read(parsed.object_name, parsed.request())

    async def plan_read(self, **arguments: Any) -> str:
        parsed = PlanReadArguments(**arguments)
        try:
            request = self.planner.read(
                parsed.object_name,
                parsed.fields,
                parsed.conditions,
                parsed.sort,
                parsed.limit,
            )
        except JoinError as error:
            self.client.caught(parsed.object_name, parsed.model_dump(), str(error))
            return f"Not sent: {error}"
        return await self._read(parsed.object_name, request)

    async def count_records(self, **arguments: Any) -> str:
        parsed = CountArguments(**arguments)
        request = parsed.request()
        return self._refused(
            parsed.object_name,
            request.body(),
            self.validator.check(parsed.object_name, request),
        ) or await self._sent(self.client.count(parsed.object_name, request))

    async def aggregate_records(self, **arguments: Any) -> str:
        parsed = AggregateArguments(**arguments)
        request = parsed.request()
        for adjuster in self.adjusters:
            request = adjuster.adjust(self.ontology, parsed.object_name, request)
        return self._refused(
            parsed.object_name,
            request.body(),
            self.validator.check(parsed.object_name, request),
        ) or await self._sent(self.client.aggregate(parsed.object_name, request))

    async def run_sql(self, statement: str) -> str:
        return await self._sent(self.client.sql(statement))

    async def _read(self, object_name: str, request: RecordsQuery) -> str:
        refused = self._refused(
            object_name, request.body(), self.validator.check(object_name, request)
        )
        if refused:
            return refused
        try:
            answer = await self.client.read(object_name, request)
            for retry in self.retries:
                if answer.data:
                    break
                second = retry.retry(request)
                if second is not None:
                    answer = await self.client.read(object_name, second)
        except OntologyRefused as refusal:
            return refused_text(refusal)
        return compact(answer.model_dump(by_alias=True, exclude_none=True))

    async def _sent(self, call: Any) -> str:
        try:
            answer = await call
        except OntologyRefused as refusal:
            return refused_text(refusal)
        return compact(answer.model_dump(by_alias=True, exclude_none=True))

    def _refused(
        self, object_name: str, body: dict[str, Any], problems: list[Problem]
    ) -> str | None:
        """The model's answer for a request the check stopped, reported as a wrong request."""
        if not problems:
            return None
        detail = " ".join(p.message for p in problems)
        self.client.caught(object_name, body, detail)
        return "Not sent; correct these from the ontology: " + detail

    # ---- as LangChain tools -------------------------------------------------------------------

    def tools(self) -> list[Any]:
        from langchain_core.tools import StructuredTool

        def tool(coroutine: Any, schema: type[BaseModel], description: str) -> Any:
            return StructuredTool.from_function(
                coroutine=coroutine,
                name=coroutine.__name__,
                description=description,
                args_schema=schema,
            )

        return [
            tool(
                self.find_in_ontology,
                FindArguments,
                "Find the part of the ontology a few words point to: objects, properties with codes, relationships "
                "with cardinality, and the paths between objects. Answered from the ontology you hold.",
            ),
            tool(
                self.describe_object,
                DescribeArguments,
                "One object in full: every property with its codes, filter operators and measures, and every "
                "relationship with its target and cardinality. Answered from the ontology you hold.",
            ),
            tool(self.plan_read, PlanReadArguments, PlanReadArguments.__doc__ or ""),
            tool(self.read_records, ReadArguments, ReadArguments.__doc__ or ""),
            tool(self.count_records, CountArguments, CountArguments.__doc__ or ""),
            tool(
                self.aggregate_records,
                AggregateArguments,
                AggregateArguments.__doc__ or "",
            ),
            tool(self.run_sql, SqlArguments, SqlArguments.__doc__ or ""),
        ]


def compact(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return text if len(text) <= MAX_ANSWER else text[:MAX_ANSWER] + "...(cut)"


def refused_text(refusal: OntologyRefused) -> str:
    return "Refused: " + compact(
        refusal.problem.model_dump(
            by_alias=True, exclude_none=True, exclude_defaults=True
        )
    )
