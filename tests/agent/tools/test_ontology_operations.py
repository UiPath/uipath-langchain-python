"""Tests for an ontology's operations as agent tools."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import uipath.platform as _uipath_platform
from langchain_core.messages import AIMessage
from uipath.agent.models.agent import AgentContextResourceConfig
from uipath.core.feature_flags import FeatureFlags
from uipath.platform.errors import EnrichedException
from uipath.platform.ontology import (
    OntologyOperation,
    OntologyOperationOutcomeUnknownError,
)

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentStartupError
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.ontology.ontology_operations import (
    create_ontology_operation_tools,
)
from uipath_langchain.agent.tools.tool_factory import (
    ONTOLOGY_OPERATION_TOOLS_FF,
    _build_tool_for_resource,
)
from uipath_langchain.agent.tools.tool_node import create_tool_node

ONTOLOGY_ID = "c0d9f850-ba58-443e-8c54-0bc4bd68f202"


def _operations(**kinds: str) -> list[OntologyOperation]:
    return [
        OntologyOperation(
            name=name,
            kind=kind,
            description=f"About {name}",
            input_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string", "boundProperties": ["Case.id"]}
                },
                "required": ["case_id"],
            },
        )
        for name, kind in kinds.items()
    ]


def _resource(agreed: list[dict[str, str]] | None = None) -> AgentContextResourceConfig:
    item: dict[str, Any] = {"id": ONTOLOGY_ID, "name": "cases", "folderId": "f1"}
    if agreed is not None:
        item["operations"] = agreed
    return AgentContextResourceConfig.model_validate(
        {
            "$resourceType": "context",
            "name": "Cases",
            "description": "",
            "contextType": "datafabricontology",
            "ontologySet": [item],
        }
    )


def _http_error(status: int, body: dict[str, Any]) -> EnrichedException:
    request = httpx.Request("POST", "https://x/ontology_/api/v1/ontology/o")
    response = httpx.Response(status, json=body, request=request)
    return EnrichedException(
        httpx.HTTPStatusError("failed", request=request, response=response)
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.list_operations_async = AsyncMock(
        return_value=_operations(listOpenCases="READ", holdCase="WRITE")
    )
    client.invoke_operation_async = AsyncMock(return_value={"rowsAffected": 1})
    monkeypatch.setattr(
        _uipath_platform, "UiPath", lambda: SimpleNamespace(ontology=client)
    )
    return client


@pytest.fixture(autouse=True)
def _reset_flags():
    FeatureFlags.reset_flags()
    yield
    FeatureFlags.reset_flags()


async def test_without_a_list_every_operation_is_a_tool(client: MagicMock) -> None:
    read, write = await create_ontology_operation_tools(_resource())

    assert (read.name, write.name) == ("listOpenCases", "holdCase")
    assert "changes data" not in read.description
    assert "changes data" in write.description
    assert write.args_schema == {
        "type": "object",
        "properties": {"case_id": {"type": "string"}},
        "required": ["case_id"],
    }


async def test_with_a_list_only_those_are_tools(client: MagicMock) -> None:
    tools = await create_ontology_operation_tools(
        _resource([{"name": "listOpenCases", "kind": "READ"}])
    )

    assert [tool.name for tool in tools] == ["listOpenCases"]


async def test_an_empty_list_gives_no_tools(client: MagicMock) -> None:
    assert await create_ontology_operation_tools(_resource([])) == []


@pytest.mark.parametrize(
    ("name", "agreed", "message"),
    [
        ("holdCase", "READ", "was READ when this agent was built. It is now WRITE"),
        ("listOpenCases", "WRITE", "was WRITE when this agent was built. It is now"),
        ("closeCase", "WRITE", "'closeCase' no longer exists"),
    ],
)
async def test_a_changed_operation_stops_the_agent(
    client: MagicMock, name: str, agreed: str, message: str
) -> None:
    with pytest.raises(AgentStartupError) as raised:
        await create_ontology_operation_tools(
            _resource([{"name": name, "kind": agreed}])
        )

    assert message in str(raised.value)


async def test_an_unknown_kind_is_never_a_tool(
    client: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    client.list_operations_async.return_value = _operations(
        listOpenCases="READ", purgeCases="ACTION"
    )

    tools = await create_ontology_operation_tools(_resource())

    assert [t.name for t in tools] == ["listOpenCases"]
    assert "purgeCases (ACTION)" in caplog.text

    # The only agreed operation is left out: no tools, not every tool.
    agreed = [{"name": "purgeCases", "kind": "ACTION"}]
    assert await create_ontology_operation_tools(_resource(agreed)) == []


@pytest.mark.parametrize(
    ("name", "read_only"), [("listOpenCases", True), ("holdCase", False)]
)
async def test_only_a_read_may_be_retried(
    client: MagicMock, name: str, read_only: bool
) -> None:
    tools = {t.name: t for t in await create_ontology_operation_tools(_resource())}

    await tools[name].ainvoke({"case_id": "42"})

    client.invoke_operation_async.assert_awaited_once_with(
        ONTOLOGY_ID, name, {"case_id": "42"}, read_only=read_only
    )


async def test_unknown_outcome_stops_an_autonomous_agent(client: MagicMock) -> None:
    client.invoke_operation_async.side_effect = OntologyOperationOutcomeUnknownError(
        "holdCase", "ReadTimeout"
    )
    tools = await create_ontology_operation_tools(_resource())
    node = create_tool_node(tools)["holdCase"]
    call = {"name": "holdCase", "args": {"case_id": "42"}, "id": "c1"}

    with pytest.raises(AgentRuntimeError) as raised:
        await node.ainvoke(
            AgentGraphState(messages=[AIMessage(content="", tool_calls=[call])])
        )

    assert "ONTOLOGY_OPERATION_OUTCOME_UNKNOWN" in str(raised.value.error_info.code)
    assert "Check the data" in str(raised.value)
    assert client.invoke_operation_async.await_count == 1


async def test_a_refusal_carries_the_services_reason(client: MagicMock) -> None:
    client.invoke_operation_async.side_effect = _http_error(
        422, {"title": "x", "status": 422, "detail": "Case {42} is already on hold"}
    )
    tools = await create_ontology_operation_tools(_resource())

    with pytest.raises(AgentRuntimeError, match=r"Case \{42\} is already on hold"):
        await tools[1].ainvoke({"case_id": "42"})


async def test_unreadable_operations_stop_the_agent(client: MagicMock) -> None:
    client.list_operations_async.side_effect = _http_error(
        404, {"title": "x", "status": 404, "detail": "No such ontology"}
    )

    with pytest.raises(AgentStartupError, match="No such ontology"):
        await create_ontology_operation_tools(_resource())


async def test_the_flag_is_off_by_default(client: MagicMock) -> None:
    assert await _build_tool_for_resource(_resource(), MagicMock()) is None
    client.list_operations_async.assert_not_awaited()


async def test_the_query_tools_flag_does_not_add_operations(client: MagicMock) -> None:
    FeatureFlags.configure_flags({"DataFabricOntologyEnabled": True})

    tool = await _build_tool_for_resource(_resource(), MagicMock())

    assert not isinstance(tool, list)
    client.list_operations_async.assert_not_awaited()


async def test_both_flags_give_the_query_tool_and_the_operations(
    client: MagicMock,
) -> None:
    FeatureFlags.configure_flags(
        {"DataFabricOntologyEnabled": True, ONTOLOGY_OPERATION_TOOLS_FF: True}
    )

    tools = await _build_tool_for_resource(_resource(), MagicMock())

    assert isinstance(tools, list)
    assert [tool.name for tool in tools] == ["Cases", "listOpenCases", "holdCase"]
