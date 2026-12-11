"""Provider request regressions for a premature end_execution in a tool batch."""

import base64
import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr
from pytest_httpx import HTTPXMock
from uipath.agent.models.agent import AgentIntegrationToolResourceConfig

from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.react.types import AgentGraphConfig
from uipath_langchain.agent.tools.integration_tool import create_integration_tool
from uipath_langchain.chat.vertex import UiPathChatGoogleGenerativeAI

from ..attachments.fake_orchestrator import patch_orchestrator
from .test_output_files_node import ATTACHMENT_ID, output_schema, ticket

_CONNECTOR = "List_records"
_END = "end_execution"
_RESULT = {"records": ["Invoice 42"]}
_SIGNATURE = base64.b64encode(b"gemini signature for the first call").decode()
_SKIP_SIGNATURE = base64.b64encode(b"skip_thought_signature_validator").decode()


class Output(BaseModel):
    summary: str


@pytest.fixture
def connector(monkeypatch: pytest.MonkeyPatch) -> tuple[BaseTool, AsyncMock]:
    activity = AsyncMock(return_value=_RESULT)
    sdk = Mock()
    sdk.connections.invoke_activity_async = activity
    monkeypatch.setattr(
        "uipath_langchain.agent.tools.integration_tool.UiPath", lambda: sdk
    )
    resource = AgentIntegrationToolResourceConfig.model_validate(
        {
            "$resourceType": "tool",
            "type": "Integration",
            "name": _CONNECTOR,
            "description": "List records.",
            "properties": {
                "method": "POST",
                "toolPath": "/records",
                "objectName": "records",
                "toolDisplayName": "List records",
                "toolDescription": "List records.",
                "connection": {
                    "id": "test-connection",
                    "name": "Records connector",
                    "elementInstanceId": 123,
                },
                "parameters": [
                    {
                        "name": "mode",
                        "type": "string",
                        "value": "configured",
                        "fieldLocation": "body",
                        "fieldVariant": "static",
                    },
                    {"name": "query", "type": "string", "fieldLocation": "body"},
                ],
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["model", "configured"]},
                    "query": {"type": "string"},
                },
                "required": ["mode", "query"],
            },
        }
    )
    tool = create_integration_tool(resource)
    assert tool.name == _CONNECTOR
    return tool, activity


@pytest.fixture(params=[True, False], ids=["end-first", "connector-first"])
def batch(request: pytest.FixtureRequest) -> list[tuple[str, dict[str, Any]]]:
    calls = [
        (_END, {"summary": "Premature output"}),
        (_CONNECTOR, {"query": "invoices", "mode": "model"}),
    ]
    return calls if request.param else calls[::-1]


def _vertex_reply(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}
        ],
    }


async def test_gemini_replays_signed_batch(
    monkeypatch: pytest.MonkeyPatch,
    httpx_mock: HTTPXMock,
    batch: list[tuple[str, dict[str, Any]]],
    connector: tuple[BaseTool, AsyncMock],
) -> None:
    monkeypatch.setenv(
        "UIPATH_ACCESS_TOKEN",
        "eyJhbGciOiAiSFMyNTYiLCAidHlwIjogIkpXVCJ9."
        "eyJzdWIiOiAidGVzdCIsICJpc3MiOiAidGVzdCJ9.signature",
    )
    monkeypatch.setenv("UIPATH_URL", "https://example.com/org/tenant/orchestrator_/")
    monkeypatch.setenv("UIPATH_TENANT_ID", "tenant")
    monkeypatch.setenv("UIPATH_ORGANIZATION_ID", "org")
    monkeypatch.setenv("UIPATH_LLM_SERVICE", "agenthub")
    tool, activity = connector

    # Only the standalone call should reach output-file verification. It
    # supplies the attachment whose real filename is resolved at termination.
    orchestrator = patch_orchestrator(
        monkeypatch, existing={ATTACHMENT_ID: "verified.md"}, linked=[ATTACHMENT_ID]
    )
    final_output = {"summary": "Final output", "report": ticket()}
    original_parts: list[dict[str, Any]] = [
        {"functionCall": {"name": name, "args": args}} for name, args in batch
    ]
    original_parts[0]["thoughtSignature"] = _SIGNATURE
    httpx_mock.add_response(json=_vertex_reply(original_parts))
    httpx_mock.add_response(
        json=_vertex_reply(
            [
                {
                    "functionCall": {"name": _END, "args": final_output},
                    "thoughtSignature": _SIGNATURE,
                }
            ]
        )
    )
    agent: Any = create_agent(
        UiPathChatGoogleGenerativeAI(
            model_name="gemini-3.1-pro-preview", model_details={}, max_retries=0
        ),
        [tool],
        [HumanMessage(content="List the invoices.")],
        output_schema=create_model(output_schema()),
        config=AgentGraphConfig(output_files_enabled=True),
    ).compile()

    result = await agent.ainvoke({})

    requests = httpx_mock.get_requests()
    assert len(requests) == 2
    assert "gemini-3.1-pro-preview" in requests[1].url.path
    contents = json.loads(requests[1].content)["contents"]
    call_parts = [
        part for item in contents for part in item["parts"] if "functionCall" in part
    ]
    expected_parts = [
        {
            **part,
            "functionCall": {
                "name": _CONNECTOR,
                "args": {"query": "invoices", "mode": "configured"},
            },
        }
        if part["functionCall"]["name"] == _CONNECTOR
        else part
        for part in original_parts
    ]
    assert call_parts == expected_parts
    assert _SKIP_SIGNATURE not in json.dumps(contents)
    assert "skip_thought_signature_validator" not in json.dumps(contents)

    responses = [
        part["functionResponse"]
        for item in contents
        for part in item["parts"]
        if "functionResponse" in part
    ]
    assert [response["name"] for response in responses] == [name for name, _ in batch]
    responses_by_name = {
        response["name"]: response["response"] for response in responses
    }
    assert "Deferred:" in json.dumps(responses_by_name[_END])
    assert responses_by_name[_CONNECTOR] == _RESULT
    activity.assert_awaited_once()
    assert activity.await_args is not None
    assert activity.await_args.kwargs["activity_input"] == {
        "mode": "configured",
        "query": "invoices",
    }
    assert result["summary"] == "Final output"
    assert result["report"]["FullName"] == "verified.md"
    assert orchestrator.lookups == [ATTACHMENT_ID]


@pytest.mark.parametrize("provider", ["gpt", "claude"])
async def test_gpt_and_claude_replay_matching_results(
    httpx_mock: HTTPXMock,
    batch: list[tuple[str, dict[str, Any]]],
    connector: tuple[BaseTool, AsyncMock],
    provider: str,
) -> None:
    tool, activity = connector
    call_ids = [f"call_{name}" for name, _ in batch]
    final = [(_END, {"summary": "Final output"})]
    model: BaseChatModel
    if provider == "gpt":
        model = ChatOpenAI(model="gpt-4.1", api_key=SecretStr("test"), max_retries=0)
        for calls in [batch, final]:
            tool_calls = [
                {
                    "id": f"call_{name}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for name, args in calls
            ]
            httpx_mock.add_response(
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "tool_calls": tool_calls},
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            )
    else:
        model = ChatAnthropic(
            model="claude-sonnet-4-5", api_key=SecretStr("test"), max_retries=0
        )
        for calls in [batch, final]:
            httpx_mock.add_response(
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": f"call_{name}",
                            "name": name,
                            "input": args,
                        }
                        for name, args in calls
                    ],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 10, "output_tokens": 10},
                }
            )

    agent: Any = create_agent(
        model,
        [tool],
        [HumanMessage(content="List the invoices.")],
        output_schema=Output,
    ).compile()
    result = await agent.ainvoke({})

    requests = httpx_mock.get_requests()
    assert len(requests) == 2
    messages = json.loads(requests[1].content)["messages"]
    if provider == "gpt":
        assert [call["id"] for call in messages[1]["tool_calls"]] == call_ids
        assert [
            msg["tool_call_id"] for msg in messages if msg["role"] == "tool"
        ] == call_ids
    else:
        assert [
            part["id"] for part in messages[1]["content"] if part["type"] == "tool_use"
        ] == call_ids
        assert [
            part["tool_use_id"]
            for part in messages[2]["content"]
            if part["type"] == "tool_result"
        ] == call_ids
    activity.assert_awaited_once()
    assert result == {"summary": "Final output"}
