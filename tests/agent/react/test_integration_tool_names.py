"""Integration Service tool names through model binding and the ReAct graph."""

import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langchain_core.tools import BaseTool, StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from pytest_httpx import HTTPXMock
from uipath.agent.models.agent import (
    AgentBuiltInValidatorGuardrail,
    AgentIntegrationToolParameter,
    AgentIntegrationToolProperties,
    AgentIntegrationToolResourceConfig,
    AgentProcessToolProperties,
    AgentProcessToolResourceConfig,
    AgentToolType,
)
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.connections import Connection

from uipath_langchain.agent.advanced import build_advanced_agent_guardrails
from uipath_langchain.agent.exceptions import AgentStartupError, AgentStartupErrorCode
from uipath_langchain.agent.guardrails import build_guardrails_with_actions
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.guardrails.guardrails_subgraph import (
    create_tools_guardrails_subgraph,
)
from uipath_langchain.agent.tools.integration_tool import create_integration_tool
from uipath_langchain.agent.tools.process_tool import create_process_tool
from uipath_langchain.agent.tools.tool_node import create_tool_node
from uipath_langchain.governance.callbacks import GovernanceCallbackHandler

_DISPLAY_NAME = "2nd Salesforce Lookup"
_TOOL_NAME = "_2nd_Salesforce_Lookup"


class _LookupOutput(BaseModel):
    answer: str


class _StubChatGemini(ChatGoogleGenerativeAI):
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


def _lookup_guardrail(match_name: str) -> AgentBuiltInValidatorGuardrail:
    return AgentBuiltInValidatorGuardrail.model_validate(
        {
            "$guardrailType": "builtInValidator",
            "id": "lookup-guardrail",
            "name": "Check Salesforce lookup",
            "enabledForEvals": True,
            "validatorType": "byo",
            "byoValidatorName": "lookup_validator",
            "validatorParameters": [],
            "selector": {"scopes": ["Tool"], "matchNames": [match_name]},
            "action": {"$actionType": "block", "reason": "Blocked lookup"},
        }
    )


@pytest.fixture
def resource() -> AgentIntegrationToolResourceConfig:
    return AgentIntegrationToolResourceConfig(
        name=_DISPLAY_NAME,
        description="Find a Salesforce account.",
        input_schema={
            "type": "object",
            "properties": {
                "object": {"type": "string"},
                "query": {"type": "string"},
            },
            "required": ["object", "query"],
        },
        properties=AgentIntegrationToolProperties(
            method="GET",
            tool_path="/accounts/search",
            object_name="Account",
            tool_display_name="Find Accounts",
            tool_description="Find a Salesforce account.",
            connection=Connection(
                id="salesforce-connection", name="Salesforce", element_instance_id=12345
            ),
            parameters=[
                AgentIntegrationToolParameter(
                    name="object",
                    type="string",
                    field_location="query",
                    field_variant="static",
                    value="Account",
                ),
                AgentIntegrationToolParameter(
                    name="query", type="string", field_location="query"
                ),
            ],
        ),
    )


@pytest.fixture
def invoke_activity(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sdk = Mock()
    sdk.connections.invoke_activity_async = AsyncMock(return_value={"name": "Acme"})
    monkeypatch.setattr(
        "uipath_langchain.agent.tools.integration_tool.UiPath", lambda: sdk
    )
    return sdk.connections.invoke_activity_async


def test_vertex_declares_renamed_connector(
    resource: AgentIntegrationToolResourceConfig,
    invoke_activity: AsyncMock,
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "OK"}]},
                    "finishReason": "STOP",
                }
            ]
        }
    )
    tool = create_integration_tool(resource)
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", api_key="test-key", vertexai=True, max_retries=0
    )

    model.bind_tools([tool]).invoke("Find Acme")

    request = httpx_mock.get_request()
    assert request is not None
    assert request.url.path.endswith(":generateContent")
    [declaration] = json.loads(request.content)["tools"][0]["functionDeclarations"]
    assert declaration["name"] == _TOOL_NAME
    assert tool.metadata is not None
    assert tool.metadata["display_name"] == _DISPLAY_NAME
    invoke_activity.assert_not_awaited()


async def test_renamed_connector_round_trip_through_graph(
    resource: AgentIntegrationToolResourceConfig,
    invoke_activity: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = create_integration_tool(resource)
    guardrail = _lookup_guardrail(_DISPLAY_NAME)
    guardrails = build_guardrails_with_actions([guardrail], [tool])
    evaluate_guardrail = Mock(
        return_value=GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED, reason="clean"
        )
    )
    monkeypatch.setattr(
        "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
        lambda: Mock(guardrails=Mock(evaluate_guardrail=evaluate_guardrail)),
    )

    model: Any = _StubChatGemini.model_construct(model="gemini-2.5-flash")
    model.bind_tools = Mock(return_value=model)
    model.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    create_tool_call(
                        name=_TOOL_NAME, args={"query": "Acme"}, id="lookup-call"
                    )
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    create_tool_call(
                        name="end_execution", args={"answer": "Found Acme"}, id="done"
                    )
                ],
            ),
        ]
    )
    graph: Any = create_agent(
        model,
        [tool],
        [SystemMessage(content="Use Salesforce."), HumanMessage(content="Find Acme")],
        output_schema=_LookupOutput,
        guardrails=guardrails,
    ).compile()

    evaluator = Mock()
    governance = GovernanceCallbackHandler(evaluator, "agent", "session")
    assert await graph.ainvoke({}, {"callbacks": [governance]}) == {
        "answer": "Found Acme"
    }
    for event in (evaluator.evaluate_tool_call, evaluator.evaluate_after_tool):
        assert [call.kwargs["tool_name"] for call in event.call_args_list] == [
            _TOOL_NAME
        ]

    bound_tools = model.bind_tools.call_args_list[0].args[0]
    assert _TOOL_NAME in [bound_tool.name for bound_tool in bound_tools]
    invoke_activity.assert_awaited_once()
    assert invoke_activity.await_args is not None
    assert invoke_activity.await_args.kwargs["connection_id"] == "salesforce-connection"
    assert invoke_activity.await_args.kwargs["activity_input"] == {
        "object": "Account",
        "query": "Acme",
    }
    assert evaluate_guardrail.call_count == 2
    before, after = evaluate_guardrail.call_args_list
    assert before.args[1] is guardrail
    assert json.loads(before.args[0]) == {"object": "Account", "query": "Acme"}
    assert after.args[1] is guardrail
    assert json.loads(after.args[0]) == {"name": "Acme"}
    messages = model.ainvoke.await_args_list[1].args[0]
    [reply] = [message for message in messages if isinstance(message, ToolMessage)]
    assert (reply.name, reply.tool_call_id, reply.status) == (
        _TOOL_NAME,
        "lookup-call",
        "success",
    )


def test_renamed_connector_collision_is_rejected_at_startup(
    resource: AgentIntegrationToolResourceConfig, invoke_activity: AsyncMock
) -> None:
    tools = [
        create_integration_tool(resource),
        create_integration_tool(
            resource.model_copy(update={"name": f"_{_DISPLAY_NAME}"})
        ),
    ]
    model = _StubChatGemini.model_construct(model="gemini-2.5-flash")

    messages = [SystemMessage(content="Use Salesforce.")]

    with pytest.raises(AgentStartupError) as exc_info:
        create_agent(model, tools, messages)

    assert exc_info.value.error_info.code == AgentStartupError.full_code(
        AgentStartupErrorCode.INVALID_TOOL_CONFIG
    )
    assert _TOOL_NAME in exc_info.value.error_info.detail
    invoke_activity.assert_not_awaited()


@pytest.mark.parametrize(
    "names,selector,expected",
    [
        (("2nd_lookup", "_2nd_lookup"), "2nd_lookup", {"2nd_lookup"}),
        (("2nd_lookup", "_2nd_lookup"), "2nd lookup", {"_2nd_lookup"}),
        (("2nd_lookup", "other_lookup"), "2nd lookup", {"2nd_lookup"}),
        (("-lookup_tool", "other_lookup"), "-lookup tool", {"-lookup_tool"}),
        (("read.invoice", "readinvoice"), "readinvoice", {"readinvoice"}),
    ],
)
def test_tool_guardrail_selector_wraps_matching_tools(
    names: tuple[str, str], selector: str, expected: set[str]
) -> None:
    def lookup(query: str) -> str:
        """Return the query."""
        return query

    tools: list[BaseTool] = [
        StructuredTool.from_function(lookup, name=name) for name in names
    ]
    nodes = create_tool_node(tools)
    guardrails = build_guardrails_with_actions([_lookup_guardrail(selector)], tools)

    guarded = create_tools_guardrails_subgraph(nodes, guardrails)

    assert {name for name in nodes if guarded[name] is not nodes[name]} == expected


@pytest.mark.parametrize(
    "selector,expected",
    [
        ("2nd lookup", "_2nd_lookup"),
        ("_2nd_lookup", "_2nd_lookup"),
        ("2nd_lookup", "2nd_lookup"),
        ("mcp-sales_mcp-tool-2nd_lookup", "mcp-sales_mcp-tool-2nd_lookup"),
    ],
)
def test_guardrail_targets_only_the_selected_registered_tool(
    selector: str,
    expected: str,
    resource: AgentIntegrationToolResourceConfig,
    invoke_activity: AsyncMock,
) -> None:
    legacy = StructuredTool.from_function(
        lambda query: query, name="2nd_lookup", description="Legacy"
    )
    mcp = legacy.model_copy(
        update={
            "name": "mcp-sales_mcp-tool-2nd_lookup",
            "metadata": {"display_name": "2nd_lookup", "tool_type": "mcp"},
        }
    )
    connector = create_integration_tool(
        resource.model_copy(update={"name": "2nd lookup"})
    )
    tools: list[BaseTool] = [legacy, mcp, connector]
    nodes = create_tool_node(tools)
    guardrails = build_guardrails_with_actions([_lookup_guardrail(selector)], tools)
    guarded = create_tools_guardrails_subgraph(nodes, guardrails)
    advanced = build_advanced_agent_guardrails(
        [_lookup_guardrail(selector)], tools, for_evals=True
    )

    assert {name for name in nodes if guarded[name] is not nodes[name]} == {expected}
    assert advanced.checked_tools == {expected}
    invoke_activity.assert_not_awaited()


@pytest.mark.parametrize("selector", ["Send Email", "SendMail"])
def test_registered_process_name_precedes_another_tools_display_label(
    selector: str,
) -> None:
    tools: list[BaseTool] = [
        create_process_tool(
            AgentProcessToolResourceConfig(
                type=AgentToolType.PROCESS,
                name=name,
                description="Send a notification.",
                input_schema={"type": "object", "properties": {}},
                output_schema={"type": "object", "properties": {}},
                properties=AgentProcessToolProperties(
                    process_name=process, folder_path="/Shared"
                ),
            )
        )
        for name, process in [("Notify", "Send Email"), ("Send Email", "SendMail")]
    ]
    nodes = create_tool_node(tools)
    guardrails = build_guardrails_with_actions([_lookup_guardrail(selector)], tools)
    guarded = create_tools_guardrails_subgraph(nodes, guardrails)
    advanced = build_advanced_agent_guardrails([_lookup_guardrail(selector)], tools)

    assert {name for name in nodes if guarded[name] is not nodes[name]} == {
        "Send_Email"
    }
    assert advanced.checked_tools == {"Send_Email"}
