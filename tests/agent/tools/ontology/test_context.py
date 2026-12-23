"""The context drawn from the graph: whole when small, focused on the question when not."""

import asyncio
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from uipath_langchain.agent.tools.ontology.core import (
    OntologyGraph,
    describe_object,
    load_ontology_graph,
    objects_named_in,
    ontology_context,
    render_paths,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "acme_insurance.json").read_text()
)


class FixtureSource:
    async def get_graph_async(self, ontology_id: str) -> Mapping[str, Any]:
        return FIXTURE["graph"]

    async def get_object_async(
        self, ontology_id: str, object_name: str
    ) -> Mapping[str, Any]:
        await asyncio.sleep(0)
        return FIXTURE["objects"][object_name]


@pytest.fixture
async def acme() -> OntologyGraph:
    return await load_ontology_graph(FixtureSource(), "acme-id", "ACME Insurance")


async def test_sends_a_small_ontology_whole(acme: OntologyGraph) -> None:
    context = ontology_context(acme, "anything")
    assert not context.is_focused
    assert len(context.objects_in_full) == 21
    assert "- Policy (key id): A contract of insurance" in context.text
    assert (
        "  - effectiveDate: string — The date the policy's protection begins"
        in context.text
    )
    assert (
        "PolicyRole.onPolicy → Policy [zero or one] ON PolicyRole.onPolicy = Policy"
        in context.text
    )


async def test_focuses_a_large_ontology_on_the_objects_the_question_names(
    acme: OntologyGraph,
) -> None:
    whole = ontology_context(acme, "")
    context = ontology_context(
        acme, "What is the loss ratio of each policy?", max_chars=5_000
    )
    assert context.is_focused
    assert "Policy" in context.objects_in_full
    assert {"Coverage", "PolicyRole", "PolicyAmount"} <= set(context.objects_in_full)
    assert "Catastrophe" in context.objects_by_name_only
    assert (
        "## Other objects (read one with describe_object before using it)"
        in context.text
    )
    assert len(context.text) < len(whole.text)


async def test_a_focused_context_shows_only_links_among_objects_in_full(
    acme: OntologyGraph,
) -> None:
    context = ontology_context(acme, "policy", max_chars=1_000)
    shown = set(context.objects_in_full)
    for line in context.text.splitlines():
        if " → " in line:
            source = line[2:].split(".", 1)[0]
            target = line.split(" → ", 1)[1].split(" ", 1)[0]
            assert {source, target} <= shown, line


async def test_lists_column_names_only_when_definitions_do_not_fit(
    acme: OntologyGraph,
) -> None:
    detailed = ontology_context(acme, "")
    context = ontology_context(acme, "", max_chars=len(detailed.text) - 1)
    assert not context.is_focused
    assert (
        "columns: " in context.text and " — " not in context.text.split("## Links")[0]
    )


async def test_finds_objects_by_name_synonym_and_column(acme: OntologyGraph) -> None:
    assert {"Claim", "Policy"} <= set(
        objects_named_in(acme, "claims under policy 3100")
    )
    assert "Policy" in objects_named_in(acme, "the policy number of each contract")


async def test_names_no_object_for_a_question_about_nothing_in_it(
    acme: OntologyGraph,
) -> None:
    assert objects_named_in(acme, "what is the weather today?") == ()


async def test_describes_one_object_with_its_column_definitions(
    acme: OntologyGraph,
) -> None:
    text = describe_object(acme, "policy")
    assert text.startswith("OBJECT Policy (key id)")
    assert "- effectiveDate: string — The date the policy's protection begins" in text
    assert "Links:" in text and "PolicyRole.onPolicy → Policy" in text


async def test_offers_each_equally_short_path_with_its_join(
    acme: OntologyGraph,
) -> None:
    paths = acme.paths("Claim", "Policy")
    assert len(paths) == 2
    text = render_paths(paths)
    assert "Path 1: Claim -[coversClaim (reverse)]-> ClaimCoverage" in text
    assert (
        "FROM Claim c\n"
        "JOIN ClaimCoverage cc ON cc.coversClaim = c\n"
        "JOIN Coverage c2 ON cc.underCoverage = c2\n"
        "JOIN Policy p ON c2.coversPolicy = p"
    ) in text
    assert "Path 2: Claim -[forInsuredObject]-> InsuredObject" in text


async def test_says_no_join_is_needed_within_one_object(acme: OntologyGraph) -> None:
    assert render_paths(acme.paths("Policy", "Policy")) == (
        "Both are the same object: no join is needed."
    )
