"""The ontology tools: graph answers, code-built statements, and refusals as errors."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest
from langchain_core.tools import BaseTool

from uipath_langchain.agent.tools.ontology.core import (
    BusinessObject,
    Link,
    OntologyGraph,
    OntologyToolError,
    Property,
    load_ontology_graph,
)
from uipath_langchain.agent.tools.ontology.core.statements import (
    MAX_ROWS,
    link_statement,
    record_statement,
)
from uipath_langchain.agent.tools.ontology.subgraph_tools import create_ontology_tools

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "acme_insurance.json").read_text()
)


class FakeService:
    """The fixture as the Ontology service serves it, recording each statement."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, dict[str, Any] | None]] = []
        self.refusal: Exception | None = None

    async def get_graph_async(self, ontology_id: str) -> Mapping[str, Any]:
        return FIXTURE["graph"]

    async def get_object_async(
        self, ontology_id: str, object_name: str
    ) -> Mapping[str, Any]:
        await asyncio.sleep(0)
        return FIXTURE["objects"][object_name]

    async def execute_sql_async(
        self, ontology_id: str, statement: str, params: dict[str, Any] | None = None
    ) -> Any:
        self.statements.append((statement, params))
        if self.refusal:
            raise self.refusal
        return SimpleNamespace(
            rows=[{"id": 1}],
            row_count=1,
            columns=[],
            generated_sql=None,
            has_more=False,
        )


@pytest.fixture
async def acme() -> OntologyGraph:
    return await load_ontology_graph(FakeService(), "acme-id", "ACME Insurance")


@pytest.fixture
def service() -> FakeService:
    return FakeService()


@pytest.fixture
def tools(acme: OntologyGraph, service: FakeService) -> dict[str, BaseTool]:
    built = create_ontology_tools(acme, service, "acme-id", "ACME Insurance")  # type: ignore[arg-type]
    return {t.name: t for t in built}


def test_reads_a_record_by_its_key_with_the_value_bound(acme: OntologyGraph) -> None:
    statement = record_statement(acme, "policy", 7)
    assert statement.text == (
        "SELECT r.effectiveDate, r.expirationDate, r.id, r.policyNumber, r.statusCode "
        "FROM Policy r WHERE r.id = :id LIMIT 1"
    )
    assert statement.parameters == {"id": 7}


def test_names_a_record_by_every_property_of_a_composite_key(
    acme: OntologyGraph,
) -> None:
    statement = record_statement(
        acme, "PolicyRole", {"roleCode": "PH", "policyId": 1, "partyId": 2}
    )
    assert (
        "WHERE r.policyId = :policyId AND r.partyId = :partyId AND r.roleCode = :roleCode"
        in statement.text
    )
    assert statement.parameters == {"policyId": 1, "partyId": 2, "roleCode": "PH"}


def test_walks_a_link_from_the_side_that_declares_it(acme: OntologyGraph) -> None:
    statement = link_statement(acme, "Claim", 1, "arisingFrom")
    assert (
        "FROM Claim s JOIN Occurrence f ON s.arisingFrom = f WHERE s.id = :id LIMIT 50"
        in statement.text
    )
    assert statement.text.startswith("SELECT f.")


def test_walks_a_link_back_from_the_object_it_points_at(acme: OntologyGraph) -> None:
    statement = link_statement(acme, "Policy", 1, "onPolicy", limit=10)
    assert (
        "FROM Policy s JOIN PolicyRole f ON f.onPolicy = s WHERE s.id = :id LIMIT 10"
        in statement.text
    )


def test_caps_a_link_walk_at_the_service_limit(acme: OntologyGraph) -> None:
    assert (
        f"LIMIT {MAX_ROWS}"
        in link_statement(acme, "Policy", 1, "onPolicy", 10_000).text
    )


async def test_describes_an_object_from_the_graph_alone(
    tools: dict[str, BaseTool], service: FakeService
) -> None:
    text = await tools["describe_object"].ainvoke({"object_name": "Policy"})
    assert text.startswith("OBJECT Policy (key id)")
    assert service.statements == []


async def test_finds_a_path_with_its_join(tools: dict[str, BaseTool]) -> None:
    text = await tools["find_path"].ainvoke(
        {"from_object": "Claim", "to_object": "Policy"}
    )
    assert "JOIN Policy p ON c2.coversPolicy = p" in text


async def test_plans_one_from_clause_joining_every_object(
    tools: dict[str, BaseTool],
) -> None:
    text = await tools["plan_joins"].ainvoke(
        {"objects": ["Claim", "Policy", "Coverage"]}
    )
    clause = text.split("\n\n")[-1].splitlines()
    assert clause[0] == "FROM Claim c"
    assert all(line.startswith("JOIN ") for line in clause[1:])
    assert sum(" Policy " in line for line in clause) == 1
    assert sum(" Coverage " in line for line in clause) == 1


async def test_plan_joins_answers_an_unknown_object_as_an_error(
    tools: dict[str, BaseTool],
) -> None:
    answer = await tools["plan_joins"].ainvoke({"objects": ["Claim", "Polcy"]})
    assert "error" in answer and "Polcy" in answer["error"]


async def test_lists_the_neighbourhood_of_an_object(tools: dict[str, BaseTool]) -> None:
    text = await tools["neighbourhood"].ainvoke({"object_name": "Policy"})
    assert text.startswith(
        "Objects within 1 link(s) of Policy: Coverage, Policy, PolicyAmount, PolicyRole"
    )
    assert "- PolicyRole.onPolicy → Policy ON PolicyRole.onPolicy = Policy" in text


async def test_sends_a_code_built_statement_with_its_parameters(
    tools: dict[str, BaseTool], service: FakeService
) -> None:
    answer = await tools["walk_link"].ainvoke(
        {"object_name": "Policy", "key": "1", "link": "onPolicy"}
    )
    statement, parameters = service.statements[0]
    assert "ON f.onPolicy = s" in statement and parameters == {"id": "1"}
    assert answer["records"] == [{"id": 1}]


async def test_answers_an_unknown_link_with_the_links_the_object_has(
    tools: dict[str, BaseTool], service: FakeService
) -> None:
    answer = await tools["walk_link"].ainvoke(
        {"object_name": "Policy", "key": "1", "link": "heldBy"}
    )
    assert answer == {
        "error": "Policy has no link called 'heldBy'. "
        "Its links are: coversPolicy, onPolicy, statedOn."
    }
    assert service.statements == []


async def test_answers_a_single_value_for_a_composite_key_with_its_properties(
    tools: dict[str, BaseTool],
) -> None:
    answer = await tools["explore_record"].ainvoke(
        {"object_name": "PolicyRole", "key": "1"}
    )
    assert "keyed by policyId, partyId, roleCode together" in answer["error"]


async def test_answers_an_unknown_object_with_the_closest_name(
    tools: dict[str, BaseTool],
) -> None:
    answer = await tools["describe_object"].ainvoke({"object_name": "Polcy"})
    assert "Did you mean Policy" in answer["error"]


async def test_returns_the_runtime_refusal_for_a_retry(
    tools: dict[str, BaseTool], service: FakeService
) -> None:
    service.refusal = RuntimeError("only a SELECT can be answered here")
    answer = await tools["explore_record"].ainvoke({"object_name": "Policy", "key": 1})
    assert answer["error"] == "only a SELECT can be answered here"


def test_offers_the_tools_in_the_order_a_model_should_reach_for_them(
    tools: dict[str, BaseTool],
) -> None:
    assert list(tools) == [
        "describe_object",
        "find_path",
        "plan_joins",
        "neighbourhood",
        "explore_record",
        "walk_link",
        "execute_sql",
    ]


def test_refuses_a_link_name_two_objects_point_with_and_takes_it_qualified() -> None:
    graph = OntologyGraph(
        "two",
        [
            BusinessObject("Hub", key=("id",), properties=(Property("id", "int"),)),
            BusinessObject("A", key=("id",), properties=(Property("id", "int"),)),
            BusinessObject("B", key=("id",), properties=(Property("id", "int"),)),
        ],
        [Link("partOf", "A", "Hub"), Link("partOf", "B", "Hub")],
    )
    with pytest.raises(OntologyToolError, match="A.partOf, B.partOf"):
        link_statement(graph, "Hub", 1, "partOf")
    assert "FROM Hub s JOIN B f" in link_statement(graph, "Hub", 1, "B.partOf").text
