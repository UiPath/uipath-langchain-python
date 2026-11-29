import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from uipath.platform.errors import EnrichedException
from uipath.platform.ontology import (
    OntologyGraphView,
    RecordsCount,
    RecordsResult,
    SqlResult,
)

from uipath_langchain.agent.ontology.client import OntologyClient
from uipath_langchain.agent.ontology.graph.held import HeldOntology

GRAPH = json.loads((Path(__file__).parent / "graph.json").read_text())


class FakeOntologyService:
    """Stands in for uipath-platform's OntologyService: answers each call from a list of
    (path fragment, status, body), first match wins and is used once; every call is kept as
    (method, path, body)."""

    def __init__(self, *answers: tuple[str, int, Any]):
        self.answers = list(answers)
        self.sent: list[tuple[str, str, dict[str, Any] | None]] = []

    def _answer(self, method: str, path: str, body: dict[str, Any] | None) -> Any:
        self.sent.append((method, path, body))
        for i, (fragment, status, answer) in enumerate(self.answers):
            if fragment in path:
                del self.answers[i]
                if status >= 400:
                    request = httpx.Request(method, f"https://local/{path}")
                    response = httpx.Response(status, json=answer, request=request)
                    raise EnrichedException(
                        httpx.HTTPStatusError(
                            "refused", request=request, response=response
                        )
                    )
                return answer
        return {"data": [], "page": {"returned": 0, "hasMore": False}}

    async def read_records_async(
        self, ontology_id, object_name, query, *, trace=False, folder_key=None
    ):
        return RecordsResult.model_validate(
            self._answer("POST", f"records/{object_name}", query.body())
        )

    async def count_records_async(
        self, ontology_id, object_name, query=None, *, folder_key=None
    ):
        return RecordsCount.model_validate(
            self._answer("POST", f"records/{object_name}/count", query.body())
        )

    async def aggregate_records_async(
        self, ontology_id, object_name, query, *, trace=False, folder_key=None
    ):
        return SqlResult.model_validate(
            self._answer("POST", f"records/{object_name}/aggregate", query.body())
        )

    async def execute_sql_async(
        self, ontology_id, statement, params=None, *, folder_key=None
    ):
        return SqlResult.model_validate(
            self._answer("POST", "sql", {"statement": statement})
        )

    async def get_graph_view_async(
        self, ontology_id, *, if_none_match=None, folder_key=None
    ):
        return OntologyGraphView.model_validate(self._answer("GET", "graph", None))


@pytest.fixture
def ontology() -> HeldOntology:
    return HeldOntology(OntologyGraphView.model_validate(GRAPH))


@pytest.fixture
def client_for():
    def make(
        *answers: tuple[str, int, Any],
    ) -> tuple[OntologyClient, FakeOntologyService]:
        service = FakeOntologyService(*answers)
        return OntologyClient(service, "shop"), service  # type: ignore[arg-type]

    return make
