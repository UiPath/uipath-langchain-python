"""Tests for an ontology's operations as agent tools."""

import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import uipath.platform as _uipath_platform
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel
from uipath.agent.models.agent import AgentContextResourceConfig
from uipath.core.feature_flags import FeatureFlags
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import GuardrailScope
from uipath.platform.ontology import (
    OntologyOperation,
    OntologyOperationOutcomeUnknownError,
)

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentStartupError
from uipath_langchain.agent.react import AgentGraphConfig, create_agent
from uipath_langchain.agent.react.guardrails.guardrails_subgraph import (
    create_tools_guardrails_subgraph,
)
from uipath_langchain.agent.tools.ontology import ontology_operations
from uipath_langchain.agent.tools.ontology.ontology_operations import (
    create_ontology_operation_tools,
    operation_tool_name,
)
from uipath_langchain.agent.tools.tool_factory import (
    ONTOLOGY_OPERATION_TOOLS_FF,
    _build_tool_for_resource,
)
from uipath_langchain.agent.tools.tool_node import create_tool_node

ONTOLOGY_ID = "c0d9f850-ba58-443e-8c54-0bc4bd68f202"


READ_TOOL = "Cases-listOpenCases"
WRITE_TOOL = "Cases-holdCase"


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


def _resource(
    agreed: list[dict[str, str]] | None = None,
    *,
    name: str = "Cases",
    ontology_id: str = ONTOLOGY_ID,
) -> AgentContextResourceConfig:
    item: dict[str, Any] = {"id": ontology_id, "name": "cases", "folderId": "f1"}
    if agreed is not None:
        item["operations"] = agreed
    return AgentContextResourceConfig.model_validate(
        {
            "$resourceType": "context",
            "name": name,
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


class _Output(BaseModel):
    pass


def _model_that_calls(tool: str, *, ends_with: str | None = None) -> MagicMock:
    """A model that calls the tool once, then ends, by a tool call if one is named."""
    model = MagicMock()
    model.bind_tools.return_value = model
    call = {"name": tool, "args": {"case_id": "42"}, "id": "c1"}
    end = [{"name": ends_with, "args": {}, "id": "c2"}] if ends_with else []
    model.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content="", tool_calls=[call]),
            AIMessage(content="ok", tool_calls=end),
        ]
    )
    return model


async def _agent(
    model: Any, *, is_conversational: bool, agreed: list[dict[str, str]] | None = None
) -> Any:
    return create_agent(
        model=model,
        tools=await create_ontology_operation_tools(_resource(agreed)),
        messages=[HumanMessage("Hold case 42")],
        output_schema=_Output,
        config=AgentGraphConfig(is_conversational=is_conversational),
    ).compile()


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

    assert (read.name, write.name) == (READ_TOOL, WRITE_TOOL)
    assert "changes data" not in read.description
    assert "changes data" in write.description
    # As the service sends it, with its own ``boundProperties`` key.
    assert write.args_schema == _operations(holdCase="WRITE")[0].input_schema


async def test_the_model_is_told_which_objects_an_operation_uses(
    client: MagicMock,
) -> None:
    fields = {"name": "holdCase", "kind": "WRITE", "description": "Holds a case"}
    client.list_operations_async.return_value = [
        OntologyOperation.model_validate({**fields, "targets": targets})
        for targets in (["Case", "Hold"], [], None)
    ]

    named, empty, missing = await create_ontology_operation_tools(_resource())

    assert named.description == (
        "Holds a case\n\nOntology objects it uses: Case, Hold."
        "\n\nThis operation changes data."
    )
    unnamed = "Holds a case\n\nThis operation changes data."
    assert empty.description == missing.description == unnamed


async def test_an_evaluation_simulates_the_answer_the_service_describes(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = {"type": "object", "properties": {"rowsAffected": {"type": "integer"}}}
    fields = {"name": "holdCase", "kind": "WRITE"}
    client.list_operations_async.return_value = [
        OntologyOperation.model_validate({**fields, **described})
        for described in ({"output_schema": answer}, {"output_schema": None}, {})
    ]
    mockable = MagicMock(return_value=lambda function: function)
    monkeypatch.setattr(ontology_operations, "mockable", mockable)

    await create_ontology_operation_tools(_resource())

    unknown: dict[str, Any] = {"type": "object", "properties": {}}
    assert [call.kwargs["output_schema"] for call in mockable.call_args_list] == [
        answer,
        unknown,
        unknown,
    ]


async def test_with_a_list_only_those_are_tools(client: MagicMock) -> None:
    tools = await create_ontology_operation_tools(
        _resource([{"name": "listOpenCases", "kind": "READ"}])
    )

    assert [tool.name for tool in tools] == [READ_TOOL]


async def test_an_empty_list_gives_no_tools(client: MagicMock) -> None:
    assert await create_ontology_operation_tools(_resource([])) == []
    client.list_operations_async.assert_not_awaited()


CHANGED = pytest.mark.parametrize(
    ("name", "agreed", "message"),
    [
        ("holdCase", "READ", "was READ when this agent was built. It is now WRITE"),
        ("listOpenCases", "WRITE", "was WRITE when this agent was built. It is now"),
        ("closeCase", "WRITE", "It no longer exists"),
    ],
)


@CHANGED
async def test_a_changed_operation_fails_only_when_called(
    client: MagicMock,
    caplog: pytest.LogCaptureFixture,
    name: str,
    agreed: str,
    message: str,
) -> None:
    same = "listOpenCases" if name == "holdCase" else "holdCase"
    same_kind = "READ" if same == "listOpenCases" else "WRITE"
    saved = [{"name": name, "kind": agreed}, {"name": same, "kind": same_kind}]
    changed_tool = operation_tool_name("Cases", name)

    tools = {t.name: t for t in await create_ontology_operation_tools(_resource(saved))}

    assert set(tools) == {changed_tool, operation_tool_name("Cases", same)}
    assert changed_tool in caplog.text
    await tools[operation_tool_name("Cases", same)].ainvoke({"case_id": "42"})
    client.invoke_operation_async.assert_awaited_once()

    # An unattended run stops there, so it cannot end as a success.
    client.invoke_operation_async.reset_mock()
    graph = await _agent(
        _model_that_calls(changed_tool), is_conversational=False, agreed=saved
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await graph.ainvoke({})
    assert message in str(raised.value)
    client.invoke_operation_async.assert_not_awaited()


@CHANGED
async def test_a_chat_agent_tells_the_model_about_a_change(
    client: MagicMock, name: str, agreed: str, message: str
) -> None:
    model = _model_that_calls(operation_tool_name("Cases", name))
    graph = await _agent(
        model, is_conversational=True, agreed=[{"name": name, "kind": agreed}]
    )

    await graph.ainvoke({"messages": [HumanMessage("Hold case 42")]})

    assert message in str(model.ainvoke.await_args_list[1].args[0][-1].content)
    client.invoke_operation_async.assert_not_awaited()


async def test_an_unknown_kind_is_never_a_tool(
    client: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    client.list_operations_async.return_value = _operations(
        listOpenCases="READ", purgeCases="ACTION"
    )

    tools = await create_ontology_operation_tools(_resource())

    assert [t.name for t in tools] == [READ_TOOL]
    assert "purgeCases (ACTION)" in caplog.text

    # The only agreed operation is left out: no tools, not every tool.
    agreed = [{"name": "purgeCases", "kind": "ACTION"}]
    assert await create_ontology_operation_tools(_resource(agreed)) == []


@pytest.mark.parametrize(
    ("name", "kind"), [("listOpenCases", "READ"), ("holdCase", "WRITE")]
)
async def test_the_call_says_the_operations_kind(
    client: MagicMock, name: str, kind: str
) -> None:
    tools = {t.name: t for t in await create_ontology_operation_tools(_resource())}

    await tools[operation_tool_name("Cases", name)].ainvoke({"case_id": "42"})

    client.invoke_operation_async.assert_awaited_once_with(
        ONTOLOGY_ID, name, {"case_id": "42"}, kind=kind
    )


def _unknown_outcome(cause: Exception, reason: str) -> Exception:
    error = OntologyOperationOutcomeUnknownError("holdCase", reason)
    error.__cause__ = cause
    return error


UNKNOWN = pytest.mark.parametrize(
    ("cause", "reason", "relayed"),
    [
        (httpx.ReadTimeout("slow"), "ReadTimeout", "ReadTimeout"),
        (
            _http_error(500, {"title": "x", "status": 500, "detail": "Commit failed"}),
            "HTTP 500",
            "Commit failed",
        ),
    ],
)


@UNKNOWN
async def test_unknown_outcome_stops_an_autonomous_agent(
    client: MagicMock, cause: Exception, reason: str, relayed: str
) -> None:
    client.invoke_operation_async.side_effect = _unknown_outcome(cause, reason)
    model = _model_that_calls(WRITE_TOOL)
    graph = await _agent(model, is_conversational=False)

    with pytest.raises(AgentRuntimeError) as raised:
        await graph.ainvoke({})

    info = raised.value.error_info
    assert "ONTOLOGY_OPERATION_OUTCOME_UNKNOWN" in str(info.code)
    assert "not safe to retry" in info.detail
    assert relayed in info.detail
    assert client.invoke_operation_async.await_count == 1
    assert model.ainvoke.await_count == 1


@UNKNOWN
async def test_a_chat_agent_tells_the_model_about_an_unknown_outcome(
    client: MagicMock, cause: Exception, reason: str, relayed: str
) -> None:
    client.invoke_operation_async.side_effect = _unknown_outcome(cause, reason)
    model = _model_that_calls(WRITE_TOOL)
    graph = await _agent(model, is_conversational=True)

    await graph.ainvoke({})

    answer = model.ainvoke.await_args_list[1].args[0][-1]
    assert answer.status == "error"
    assert "not safe to retry" in answer.content
    assert relayed in answer.content
    assert client.invoke_operation_async.await_count == 1


@pytest.mark.parametrize("is_conversational", [True, False])
@pytest.mark.parametrize(
    ("status", "problem"),
    [
        (400, "unknown-parameter"),
        (404, "record-not-found"),
        (422, "script-failed"),
    ],
)
async def test_the_model_is_told_about_a_refusal_and_goes_on(
    client: MagicMock, status: int, problem: str, is_conversational: bool
) -> None:
    client.invoke_operation_async.side_effect = _http_error(
        status,
        {
            "type": f"/problems/{problem}",
            "title": "x",
            "status": status,
            "detail": "Case {42} is already on hold",
        },
    )
    # A chat agent ends with text, an autonomous one with a tool call.
    model = _model_that_calls(
        WRITE_TOOL, ends_with=None if is_conversational else "end_execution"
    )
    graph = await _agent(model, is_conversational=is_conversational)

    await graph.ainvoke({})

    answer = model.ainvoke.await_args_list[1].args[0][-1]
    assert (answer.status, answer.tool_call_id) == ("error", "c1")
    assert "holdCase" in answer.content
    assert "Case {42} is already on hold" in answer.content


@pytest.mark.parametrize(
    ("status", "problem"),
    [
        (401, "token-expired"),
        (403, "forbidden"),
        # Deleted while the agent runs: the agent is out of date, the call is not wrong.
        (404, "operation-not-found"),
        (404, "ontology-not-found"),
        (404, "route-not-found"),
        (429, "too-many-scripts"),
        (500, "internal-error"),
        (503, "scripts-busy"),
    ],
)
async def test_any_other_failure_stops_an_autonomous_agent(
    client: MagicMock, status: int, problem: str
) -> None:
    client.invoke_operation_async.side_effect = _http_error(
        status,
        {
            "type": f"/problems/{problem}",
            "title": "x",
            "status": status,
            "detail": "Not {now}",
        },
    )
    model = _model_that_calls(READ_TOOL)
    graph = await _agent(model, is_conversational=False)

    with pytest.raises(AgentRuntimeError, match=r"Not \{now\}"):
        await graph.ainvoke({})

    model.ainvoke.assert_awaited_once()


async def test_unreadable_operations_stop_the_agent(client: MagicMock) -> None:
    client.list_operations_async.side_effect = _http_error(
        404, {"title": "x", "status": 404, "detail": "No such ontology"}
    )

    with pytest.raises(AgentStartupError, match="No such ontology"):
        await create_ontology_operation_tools(_resource())


@pytest.mark.parametrize(
    "error", [httpx.ReadTimeout(""), httpx.ConnectError("refused"), ValueError("html")]
)
async def test_no_usable_answer_at_start_is_a_startup_error(
    client: MagicMock, error: Exception
) -> None:
    client.list_operations_async.side_effect = error

    with pytest.raises(AgentStartupError, match=type(error).__name__):
        await create_ontology_operation_tools(_resource())


@pytest.mark.parametrize(
    ("tool", "error"),
    [
        (READ_TOOL, httpx.ReadTimeout("")),
        (READ_TOOL, ValueError("html")),
        (WRITE_TOOL, httpx.ConnectTimeout("")),
    ],
)
async def test_a_chat_agent_tells_the_model_when_no_answer_came(
    client: MagicMock, tool: str, error: Exception
) -> None:
    client.invoke_operation_async.side_effect = error
    model = _model_that_calls(tool)
    graph = await _agent(model, is_conversational=True)

    await graph.ainvoke({})

    answer = model.ainvoke.await_args_list[1].args[0][-1]
    assert answer.status == "error"
    assert type(error).__name__ in answer.content
    assert ("Nothing was sent" in answer.content) is (tool == WRITE_TOOL)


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
    assert [tool.name for tool in tools] == ["Cases", READ_TOOL, WRITE_TOOL]
    assert "only when none of the tools" in tools[0].description


async def test_without_operations_the_query_tool_is_not_a_fallback(
    client: MagicMock,
) -> None:
    client.list_operations_async.return_value = []
    FeatureFlags.configure_flags(
        {"DataFabricOntologyEnabled": True, ONTOLOGY_OPERATION_TOOLS_FF: True}
    )

    tools = await _build_tool_for_resource(_resource(), MagicMock())

    assert isinstance(tools, list)
    assert [tool.name for tool in tools] == ["Cases"]
    assert "only when none of the tools" not in tools[0].description


async def test_two_ontologies_can_have_the_same_operation(client: MagicMock) -> None:
    other_id = "d1e9f850-ba58-443e-8c54-0bc4bd68f203"
    tools = [
        *await create_ontology_operation_tools(_resource()),
        *await create_ontology_operation_tools(
            _resource(name="Old Cases", ontology_id=other_id)
        ),
    ]
    model = _model_that_calls("Old_Cases-holdCase")
    graph: Any = create_agent(
        model=model,
        tools=tools,
        messages=[HumanMessage("Hold the old case 42")],
        output_schema=_Output,
        config=AgentGraphConfig(is_conversational=True),
    ).compile()

    await graph.ainvoke({})

    client.invoke_operation_async.assert_awaited_once_with(
        other_id, "holdCase", {"case_id": "42"}, kind="WRITE"
    )


@pytest.mark.parametrize(
    ("resource", "expected"),
    [
        ("tasks", "tasks-createTask"),
        ("2026 tasks", "ontology-2026_tasks-createTask"),
        ("タスク", "ontology-createTask"),
    ],
)
def test_the_ontology_comes_first_in_the_name(resource: str, expected: str) -> None:
    assert operation_tool_name(resource, "createTask") == expected


def test_long_names_stay_valid_and_distinct() -> None:
    resource = "Accounts payable and invoice exceptions for all regions"
    names = [
        operation_tool_name(resource + region, "recordTheDecisionOfTheReviewer" + end)
        for region in ("", " EMEA")
        for end in ("ForOneInvoice", "ForOneSupplier")
    ]

    assert len(set(names)) == 4
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) for name in names)


async def test_a_guardrail_finds_an_operation_by_its_own_name(
    client: MagicMock,
) -> None:
    nodes = create_tool_node(await create_ontology_operation_tools(_resource()))
    guardrail = MagicMock()
    guardrail.selector = SimpleNamespace(
        scopes=[GuardrailScope.TOOL], match_names=["holdCase"]
    )

    guarded = create_tools_guardrails_subgraph(nodes, [(guardrail, MagicMock())])

    assert guarded[WRITE_TOOL] is not nodes[WRITE_TOOL]
    assert guarded[READ_TOOL] is nodes[READ_TOOL]
