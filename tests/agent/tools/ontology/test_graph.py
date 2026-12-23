"""The ontology graph, read from the ACME Insurance ontology as the service serves it."""

import ast
import asyncio
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

import uipath_langchain.agent.tools.ontology.core as core
from uipath_langchain.agent.tools.ontology.core import (
    BusinessObject,
    Link,
    NoPathError,
    OntologyGraph,
    UnknownObjectError,
    load_ontology_graph,
)
from uipath_langchain.agent.tools.ontology.core.loader import (
    MAX_CONCURRENT_OBJECT_READS,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "acme_insurance.json").read_text()
)


class FixtureSource:
    """Serves the fixture as the Ontology service would, counting reads in flight."""

    def __init__(self) -> None:
        self.in_flight = 0
        self.most_in_flight = 0

    async def get_graph_async(self, ontology_id: str) -> Mapping[str, Any]:
        return FIXTURE["graph"]

    async def get_object_async(
        self, ontology_id: str, object_name: str
    ) -> Mapping[str, Any]:
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        await asyncio.sleep(0)
        self.in_flight -= 1
        return FIXTURE["objects"][object_name]


@pytest.fixture
async def acme() -> OntologyGraph:
    return await load_ontology_graph(FixtureSource(), "acme-id", "ACME Insurance")


async def test_loads_every_object_with_its_properties(acme: OntologyGraph) -> None:
    assert len(acme.objects) == 21
    policy = acme.object("Policy")
    assert policy.key == ("id",)
    assert policy.property("policyNumber") is not None
    assert policy.description and policy.description.startswith("A contract")


async def test_loads_every_link_with_its_join_columns(acme: OntologyGraph) -> None:
    assert len(acme.links) == 23
    on_policy = next(k for k in acme.links if k.name == "onPolicy")
    assert (on_policy.source, on_policy.target) == ("PolicyRole", "Policy")
    assert on_policy.join_condition("r", "p") == "r.onPolicy = p"
    assert on_policy.key_pair() == "PolicyRole.policyId = Policy.id"


async def test_reads_property_types_as_sql_sees_them(acme: OntologyGraph) -> None:
    effective = acme.object("Policy").property("effectiveDate")
    assert effective is not None and effective.type == "string"


async def test_finds_an_object_whatever_its_case(acme: OntologyGraph) -> None:
    assert acme.object("policyrole").name == "PolicyRole"


async def test_refuses_an_unknown_object_naming_the_closest(
    acme: OntologyGraph,
) -> None:
    with pytest.raises(UnknownObjectError) as refused:
        acme.object("Polcy")
    assert refused.value.suggestions[0] == "Policy"
    assert "Did you mean Policy" in str(refused.value)


async def test_lists_the_links_of_an_object_from_both_sides(
    acme: OntologyGraph,
) -> None:
    names = {link.name for link in acme.links_of("Policy")}
    assert names == {"coversPolicy", "statedOn", "onPolicy"}


async def test_walks_from_a_claim_to_its_policy_through_its_coverage(
    acme: OntologyGraph,
) -> None:
    steps = acme.path("Claim", "Policy")
    assert [s.link.name for s in steps] == [
        "coversClaim",
        "underCoverage",
        "coversPolicy",
    ]
    assert steps[0].start == "Claim" and steps[-1].end == "Policy"
    assert all(a.end == b.start for a, b in zip(steps, steps[1:], strict=False))
    assert [s.forward for s in steps] == [False, True, True]


async def test_gives_the_same_path_whatever_order_links_are_listed(
    acme: OntologyGraph,
) -> None:
    reversed_graph = OntologyGraph("ACME", acme.objects, reversed(acme.links))
    assert reversed_graph.path("Claim", "Policy") == acme.path("Claim", "Policy")


async def test_joins_three_objects_with_each_hop_from_one_already_joined(
    acme: OntologyGraph,
) -> None:
    steps = acme.join_tree(["Claim", "Policy", "Coverage"])
    joined = {"Claim"}
    for step in steps:
        assert step.start in joined and step.end not in joined
        joined.add(step.end)
    assert {"Claim", "Policy", "Coverage"} <= joined
    assert steps == acme.join_tree(["claim", "Policy", "Coverage", "Claim"])


def test_keeps_two_same_named_links_that_run_opposite_ways() -> None:
    graph = OntologyGraph(
        "pair",
        [BusinessObject("A"), BusinessObject("B")],
        [Link("relatedTo", "A", "B"), Link("relatedTo", "B", "A")],
    )
    paths = graph.paths("A", "B", limit=5)
    assert sorted(p[0].link.source for p in paths) == ["A", "B"]


async def test_a_join_tree_of_one_object_has_no_hops(acme: OntologyGraph) -> None:
    assert acme.join_tree(["Policy"]) == ()


def test_refuses_a_join_tree_no_link_completes() -> None:
    graph = OntologyGraph("split", [BusinessObject("A"), BusinessObject("B")], links=[])
    with pytest.raises(NoPathError):
        graph.join_tree(["A", "B"])


async def test_the_path_from_an_object_to_itself_is_empty(
    acme: OntologyGraph,
) -> None:
    assert acme.path("Policy", "Policy") == ()


def test_refuses_a_path_between_objects_no_link_connects() -> None:
    graph = OntologyGraph(
        "two",
        [BusinessObject("Invoice"), BusinessObject("Supplier"), BusinessObject("Memo")],
        [Link("billedBy", "Invoice", "Supplier")],
    )
    with pytest.raises(NoPathError):
        graph.path("Invoice", "Memo")


def test_walks_a_link_that_states_no_key_columns() -> None:
    graph = OntologyGraph(
        "two",
        [BusinessObject("Invoice"), BusinessObject("Supplier")],
        [Link("billedBy", "Invoice", "Supplier")],
    )
    assert [s.link.name for s in graph.path("Supplier", "Invoice")] == ["billedBy"]


def test_drops_a_link_to_an_object_the_ontology_does_not_list() -> None:
    graph = OntologyGraph(
        "one", [BusinessObject("Invoice")], [Link("billedBy", "Invoice", "Supplier")]
    )
    assert graph.links == ()


async def test_names_the_objects_near_the_ones_asked_about(
    acme: OntologyGraph,
) -> None:
    near = acme.neighbourhood(["Policy"], depth=1)
    assert set(near) == {"Policy", "Coverage", "PolicyAmount", "PolicyRole"}


async def test_reads_object_views_a_bounded_number_at_a_time() -> None:
    source = FixtureSource()
    await load_ontology_graph(source, "acme-id")
    assert 1 <= source.most_in_flight <= MAX_CONCURRENT_OBJECT_READS


def test_the_core_imports_no_langchain() -> None:
    for module in Path(core.__file__).parent.glob("*.py"):
        tree = ast.parse(module.read_text())
        imported = [
            name
            for node in ast.walk(tree)
            for name in (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
        ]
        assert not [
            n
            for n in imported
            if n.split(".")[0] in ("langchain", "langchain_core", "langgraph")
        ], module.name
