"""One ontology, read through uipath-platform's ``OntologyService``.

The service owns the routes, the typed requests and answers, sign-in and
``UIPATH_SERVICE_URL_ONTOLOGY``; this client binds it to one ontology and folder, turns a
refusal into ``OntologyRefused`` (the problem the agent corrects its next request from),
reports every request to an observer (what an evaluation's trace records), and keeps the
compiled graph on disk by version.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, TypeVar

from uipath.platform.errors import EnrichedException
from uipath.platform.ontology import (
    OntologyGraphView,
    OntologyProblem,
    OntologyService,
    RecordsAggregateQuery,
    RecordsQuery,
    RecordsResult,
    SqlResult,
)

Result = TypeVar("Result")

#: (request line, request body, accepted, refusal) for every request sent or stopped. The request
#: line is the method and the path under the ontology, ``POST records/SalesOrder``, as the Ontology
#: runtime's /ontology/{id}/ routes take it; the refusal is the service's whole problem as JSON.
Observer = Callable[[str, dict[str, Any], bool, str], None]


def records_line(object_name: str) -> str:
    return f"POST records/{object_name}"


def aggregate_line(object_name: str) -> str:
    return f"POST records/{object_name}/aggregate"


SQL_LINE = "POST sql"


class OntologyRefused(Exception):
    """The service refused a request; ``problem`` says why and what to write instead."""

    def __init__(self, label: str, problem: OntologyProblem):
        super().__init__(problem.detail or problem.code or "refused")
        self.label = label
        self.problem = problem


class OntologyClient:
    """One ontology's records, aggregates, SQL and compiled graph."""

    def __init__(
        self,
        service: OntologyService,
        ontology_id: str,
        folder_key: str | None = None,
        cache: Path | None = None,
        observer: Observer | None = None,
    ):
        self._service = service
        self._ontology = ontology_id
        self._folder_key = folder_key
        self._cache = cache
        self._observer = observer or (lambda *_: None)

    @classmethod
    def signed_in(
        cls, ontology_id: str, folder_key: str | None = None, cache: Path | None = None
    ) -> "OntologyClient":
        """A client over the UiPath SDK's signed-in ontology service."""
        from uipath.platform import UiPath

        return cls(UiPath().ontology, ontology_id, folder_key, cache)

    @property
    def ontology_id(self) -> str:
        return self._ontology

    def caught(self, line: str, body: dict[str, Any], detail: str) -> None:
        """Report a request the agent's own check stopped before it was sent: a name or an
        operator the ontology does not hold. It counts as a wrong request, never as a call."""
        self._observer(f"checked/{line}", body, False, detail)

    def observed(self, observer: Observer) -> "OntologyClient":
        """The same client reporting to ``observer``; the service is shared."""
        return OntologyClient(
            self._service, self._ontology, self._folder_key, self._cache, observer
        )

    async def read(
        self, object_name: str, query: RecordsQuery, trace: bool = False
    ) -> RecordsResult:
        return await self._sent(
            records_line(object_name),
            query.body(),
            self._service.read_records_async(
                self._ontology,
                object_name,
                query,
                trace=trace,
                folder_key=self._folder_key,
            ),
        )

    async def aggregate(
        self, object_name: str, query: RecordsAggregateQuery, trace: bool = False
    ) -> SqlResult:
        return await self._sent(
            aggregate_line(object_name),
            query.body(),
            self._service.aggregate_records_async(
                self._ontology,
                object_name,
                query,
                trace=trace,
                folder_key=self._folder_key,
            ),
        )

    async def sql(self, statement: str) -> SqlResult:
        return await self._sent(
            SQL_LINE,
            {"statement": statement},
            self._service.execute_sql_async(
                self._ontology, statement, folder_key=self._folder_key
            ),
        )

    async def graph(self) -> OntologyGraphView:
        """The compiled graph, kept on disk by its version when a cache is set: a later
        session sends the version and the service answers that nothing changed."""
        cached = self._cached()
        view = await self._service.get_graph_view_async(
            self._ontology,
            if_none_match=cached.etag if cached else None,
            folder_key=self._folder_key,
        )
        if view is None and cached is not None:
            return cached
        if view is None:
            raise OntologyRefused(
                "graph", OntologyProblem(detail="The graph was not sent", status=304)
            )
        if self._cache and view.etag:
            self._cache.mkdir(parents=True, exist_ok=True)
            self._cache_file().write_text(
                view.model_dump_json(by_alias=True), encoding="utf-8"
            )
        return view

    # ---- sending ---------------------------------------------------------------------------

    async def _sent(
        self, label: str, body: dict[str, Any], call: Awaitable[Result]
    ) -> Result:
        try:
            answer = await call
        except EnrichedException as error:
            problem = OntologyProblem.of(error)
            self._observer(
                label,
                body,
                False,
                problem.model_dump_json(by_alias=True, exclude_none=True),
            )
            raise OntologyRefused(label, problem) from error
        self._observer(label, body, True, "")
        return answer

    def _cache_file(self) -> Path:
        assert self._cache is not None
        return self._cache / f"{re.sub(r'[^A-Za-z0-9_-]', '_', self._ontology)}.json"

    def _cached(self) -> OntologyGraphView | None:
        if not self._cache or not self._cache_file().exists():
            return None
        return OntologyGraphView.model_validate(
            json.loads(self._cache_file().read_text(encoding="utf-8"))
        )
