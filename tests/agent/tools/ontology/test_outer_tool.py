"""The outer tool: the user's words from the agent's state, the connection checks, the flag."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from uipath.agent.models.agent import AgentContextResourceConfig
from uipath.core.feature_flags import FeatureFlags

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.context_tool import create_context_tool
from uipath_langchain.agent.tools.ontology.answer import OntologyAnswer, RecordedRows
from uipath_langchain.agent.tools.ontology.connection import connect_with_sdk
from uipath_langchain.agent.tools.ontology.outer_tool import (
    ONTOLOGY_GRAPH_TOOLS_FF,
    OntologyQueryTool,
    build_ontology_query_tool,
    create_ontology_query_tool,
)
from uipath_langchain.agent.tools.tool_node import create_tool_node


class RecordingQuery:
    """Stands in for OntologyQuerySubgraph, recording what reached the query sub-graph."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def submitted(
        self, agent_request: str, user_question: str | None = None
    ) -> OntologyAnswer:
        self.calls.append((agent_request, user_question))
        rows = RecordedRows(("policyNumber",), ({"policyNumber": "P-1"},), 1)
        return OntologyAnswer("cannot_answer", "answered", rows, "SELECT 1")


def _state(user: str, request: str) -> AgentGraphState:
    return AgentGraphState(
        messages=[
            HumanMessage("an earlier question"),
            AIMessage("an earlier answer"),
            HumanMessage(user),
            AIMessage(
                "",
                tool_calls=[
                    {"name": "query_ontology", "args": {"request": request}, "id": "c1"}
                ],
            ),
        ]
    )


async def test_passes_the_users_last_message_to_the_inner_layer() -> None:
    query = RecordingQuery()
    tool = build_ontology_query_tool(query, name="query_ontology", description="d")  # type: ignore[arg-type]
    node = create_tool_node([tool])["query_ontology"]
    out = await node._afunc(
        _state("How many claims per policy?", "claims per policy with holder")
    )
    assert query.calls == [
        ("claims per policy with holder", "How many claims per policy?")
    ]
    message = out["messages"][0]  # type: ignore[index]
    assert isinstance(message, ToolMessage)
    assert str(message.content).startswith("answered")
    assert message.artifact == {
        "status": "cannot_answer",
        "answer": "answered",
        "statement": "SELECT 1",
        "statements": ["SELECT 1"],
        "columns": ["policyNumber"],
        "rows": [{"policyNumber": "P-1"}],
        "rowCount": 1,
        "notes": [],
    }


async def test_answers_from_the_request_alone_outside_the_uipath_tool_node() -> None:
    query = RecordingQuery()
    tool = build_ontology_query_tool(query, name="q", description="d")  # type: ignore[arg-type]
    assert str(await tool.ainvoke({"request": "count policies"})).startswith("answered")
    assert query.calls == [("count policies", None)]


def test_the_coded_tool_asks_the_model_for_one_request() -> None:
    tool = create_ontology_query_tool(
        llm=MagicMock(), name="policies", description="ACME data", ontology_id="acme"
    )
    assert isinstance(tool, OntologyQueryTool)
    assert list(tool.args) == ["request"]


def _sdk(client: Any) -> Any:
    return SimpleNamespace(ontology=client)


def _client(state: str = "DEPLOYED", with_objects: bool = True) -> Any:
    client = SimpleNamespace(
        get_async=AsyncMock(
            return_value=SimpleNamespace(
                id="acme",
                name="acme",
                display_name="ACME Insurance",
                description="Insurance",
                folder_id=None,
                state=state,
            )
        )
    )
    if with_objects:
        client.get_object_async = AsyncMock()
    return client


async def test_connects_to_a_deployed_ontology_by_its_display_name() -> None:
    connection = await connect_with_sdk(_sdk(_client()), "acme")
    assert (connection.ontology_id, connection.label) == ("acme", "ACME Insurance")
    assert connection.description == "Insurance"


async def test_refuses_a_client_that_cannot_read_objects() -> None:
    with pytest.raises(AgentRuntimeError) as refused:
        await connect_with_sdk(_sdk(_client(with_objects=False)), "acme")
    assert "Upgrade uipath-platform" in str(refused.value.error_info.detail)


async def test_refuses_an_ontology_that_is_not_deployed() -> None:
    with pytest.raises(AgentRuntimeError):
        await connect_with_sdk(_sdk(_client(state="DRAFT")), "acme")


async def test_refuses_an_id_that_could_escape_its_path() -> None:
    with pytest.raises(AgentRuntimeError):
        await connect_with_sdk(_sdk(_client()), "../acme")


def _resource() -> AgentContextResourceConfig:
    return AgentContextResourceConfig.model_validate(
        {
            "$resourceType": "context",
            "name": "Orders",
            "description": "orders",
            "contextType": "datafabricontology",
            "ontologySet": [{"id": "onto-1", "name": "nxorders", "folderId": "f-1"}],
        }
    )


@pytest.mark.parametrize(
    "graph_tools_on, expected",
    [(True, "ontology_graph"), (False, "datafabric_ontology_sql")],
)
def test_the_low_code_context_uses_these_tools_only_behind_their_flag(
    monkeypatch: pytest.MonkeyPatch, graph_tools_on: bool, expected: str
) -> None:
    monkeypatch.setattr(
        FeatureFlags,
        "is_flag_enabled",
        lambda name, default=False: (
            graph_tools_on if name == ONTOLOGY_GRAPH_TOOLS_FF else True
        ),
    )
    tool = create_context_tool(_resource(), llm=MagicMock())
    assert tool is not None and tool.metadata["tool_type"] == expected  # type: ignore[index]
