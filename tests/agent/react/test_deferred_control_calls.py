"""Provider request regressions for deferred control calls and Gemini replay."""

import base64
import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from pydantic import BaseModel, SecretStr
from pytest_httpx import HTTPXMock
from uipath.agent.models.agent import (
    AgentIntegrationToolResourceConfig,
    AgentToolStaticArgumentProperties,
)
from uipath.core.guardrails.guardrails import FieldReference, FieldSource

from uipath_langchain.agent.guardrails.actions.escalate_action import (
    _process_llm_escalation_response,
    _process_tool_escalation_response,
)
from uipath_langchain.agent.guardrails.actions.filter_action import (
    _filter_tool_input_fields,
)
from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.messages.guardrail_payloads import apply_answer_edit
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.react.llm_node import create_llm_node
from uipath_langchain.agent.react.types import (
    AgentGraphConfig,
    AgentGuardrailsGraphState,
)
from uipath_langchain.agent.tools.integration_tool import create_integration_tool
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from uipath_langchain.chat.vertex import UiPathChatGoogleGenerativeAI

from ..attachments.fake_orchestrator import patch_orchestrator
from .test_output_files_node import ATTACHMENT_ID, output_schema, ticket

_CONNECTOR = "List_records"
_END = "end_execution"
_RAISE = "raise_error"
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


@pytest.fixture(
    params=[
        pytest.param((_END, _CONNECTOR), id="end_execution-control-first"),
        pytest.param((_CONNECTOR, _END), id="end_execution-connector-first"),
        pytest.param((_RAISE, _CONNECTOR), id="raise_error-control-first"),
        pytest.param((_CONNECTOR, _RAISE), id="raise_error-connector-first"),
        pytest.param((_CONNECTOR, _END, _RAISE), id="both-controls"),
    ]
)
def batch(request: pytest.FixtureRequest) -> list[tuple[str, dict[str, Any]]]:
    args = {
        _END: {"summary": "Premature output"},
        _RAISE: {"message": "Premature error"},
        _CONNECTOR: {"query": "invoices", "mode": "model"},
    }
    return [(name, args[name]) for name in request.param]


def _vertex_reply(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}
        ],
    }


@pytest.fixture
def gemini(monkeypatch: pytest.MonkeyPatch) -> BaseChatModel:
    monkeypatch.setenv(
        "UIPATH_ACCESS_TOKEN",
        "eyJhbGciOiAiSFMyNTYiLCAidHlwIjogIkpXVCJ9."
        "eyJzdWIiOiAidGVzdCIsICJpc3MiOiAidGVzdCJ9.signature",
    )
    monkeypatch.setenv("UIPATH_URL", "https://example.com/org/tenant/orchestrator_/")
    monkeypatch.setenv("UIPATH_TENANT_ID", "tenant")
    monkeypatch.setenv("UIPATH_ORGANIZATION_ID", "org")
    monkeypatch.setenv("UIPATH_LLM_SERVICE", "agenthub")
    return UiPathChatGoogleGenerativeAI(
        model_name="gemini-3.1-pro-preview", model_details={}, max_retries=0
    )


async def test_gemini_replays_signed_batch(
    monkeypatch: pytest.MonkeyPatch,
    httpx_mock: HTTPXMock,
    gemini: BaseChatModel,
    batch: list[tuple[str, dict[str, Any]]],
    connector: tuple[BaseTool, AsyncMock],
) -> None:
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
        gemini,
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
    assert json.dumps(call_parts, sort_keys=True) == json.dumps(
        original_parts, sort_keys=True
    )
    assert _SKIP_SIGNATURE not in json.dumps(contents)
    assert "skip_thought_signature_validator" not in json.dumps(contents)

    responses = [
        part["functionResponse"]
        for item in contents
        for part in item["parts"]
        if "functionResponse" in part
    ]
    assert [response["name"] for response in responses] == [name for name, _ in batch]
    for response in responses:
        if response["name"] == _CONNECTOR:
            assert response["response"] == _RESULT
        else:
            assert response["response"]["output"].startswith("Deferred:")
    activity.assert_awaited_once()
    assert activity.await_args is not None
    assert activity.await_args.kwargs["activity_input"] == {
        "mode": "configured",
        "query": "invoices",
    }
    assert result["summary"] == "Final output"
    assert result["report"]["FullName"] == "verified.md"
    assert orchestrator.lookups == [ATTACHMENT_ID]


async def test_gemini_replays_standalone_signed_call(
    httpx_mock: HTTPXMock,
    gemini: BaseChatModel,
    connector: tuple[BaseTool, AsyncMock],
) -> None:
    tool, activity = connector
    assert isinstance(tool, StructuredToolWithArgumentProperties)
    tool.argument_properties["$['query']"] = AgentToolStaticArgumentProperties(
        value="invoices", is_sensitive=False
    )
    original = {
        "functionCall": {"name": _CONNECTOR, "args": {}},
        "thoughtSignature": _SIGNATURE,
    }
    final = {"summary": "Final output"}
    httpx_mock.add_response(json=_vertex_reply([original]))
    httpx_mock.add_response(
        json=_vertex_reply([{"functionCall": {"name": _END, "args": final}}])
    )
    agent: Any = create_agent(
        gemini, [tool], [HumanMessage("List records.")], output_schema=Output
    ).compile()

    assert await agent.ainvoke({}) == final

    activity.assert_awaited_once()
    assert activity.await_args is not None
    assert activity.await_args.kwargs["activity_input"] == {
        "mode": "configured",
        "query": "invoices",
    }
    _, follow_up = httpx_mock.get_requests()
    contents = json.loads(follow_up.content)["contents"]
    assert contents[-2]["parts"] == [original]
    assert contents[-1]["parts"][0]["functionResponse"]["response"] == _RESULT


@pytest.mark.parametrize("review", [None, "tool", "llm"])
async def test_gemini_replay_preserves_json_types(
    httpx_mock: HTTPXMock,
    gemini: BaseChatModel,
    connector: tuple[BaseTool, AsyncMock],
    review: str | None,
) -> None:
    """A signed or reviewed 1 must not be confused with a bound true."""
    tool, _ = connector
    assert isinstance(tool, StructuredToolWithArgumentProperties)
    tool.args_schema = {"type": "object", "properties": {"mode": {"type": "boolean"}}}
    tool.argument_properties["$['mode']"] = AgentToolStaticArgumentProperties(
        value=True, is_sensitive=False
    )
    node = create_llm_node(gemini, [tool])
    # A reviewer replaces true with 1. Replaying the saved 2 would lose the edit.
    original = {"mode": 1 if review is None else 2}
    part = {
        "functionCall": {"name": _CONNECTOR, "args": original},
        "thoughtSignature": _SIGNATURE,
    }
    httpx_mock.add_response(json=_vertex_reply([part]))
    httpx_mock.add_response(json=_vertex_reply([{"text": "done"}]))
    state = AgentGuardrailsGraphState(messages=[HumanMessage("List records.")])
    answer = (await node(state))["messages"][0]
    state.messages.append(answer)
    assert answer.tool_calls[0]["args"]["mode"] is True

    if review is not None:
        if review == "tool":
            update = _process_tool_escalation_response(
                state,
                {"ReviewedInputs": json.dumps({"mode": 1})},
                ExecutionStage.PRE_EXECUTION,
                _CONNECTOR,
            )
        else:
            update = _process_llm_escalation_response(
                state,
                {
                    "Outputs": json.dumps({_CONNECTOR: {"mode": True}}),
                    "ReviewedOutputs": json.dumps({_CONNECTOR: {"mode": 1}}),
                },
                ExecutionStage.POST_EXECUTION,
            )
        assert isinstance(update, Command)
        assert update.update is not None
        state.messages[-1] = update.update["messages"][-1]
        assert "function_call" not in state.messages[-1].additional_kwargs

    call_id = answer.tool_calls[0]["id"]
    assert call_id is not None
    state.messages.append(ToolMessage("ok", tool_call_id=call_id, name=_CONNECTOR))
    await node(state)
    contents = json.loads(httpx_mock.get_requests()[1].content)["contents"]
    [replayed] = contents[-2]["parts"]
    assert replayed["thoughtSignature"] == _SIGNATURE
    assert json.dumps(replayed["functionCall"]["args"]) == '{"mode": 1}'


def test_gemini_review_accepts_equivalent_json_numbers() -> None:
    """An unchanged approval can return the number 2.0 as 2."""
    answer = AIMessage(
        content="",
        tool_calls=[{"name": _CONNECTOR, "args": {"mode": 2.0}, "id": "call"}],
        additional_kwargs={
            "__gemini_function_call_thought_signatures__": {"call": _SIGNATURE}
        },
    )
    reviewed = {_CONNECTOR: {"mode": 2}}
    update = _process_llm_escalation_response(
        AgentGuardrailsGraphState(messages=[answer]),
        {
            "Outputs": json.dumps({_CONNECTOR: {"mode": 2.0}}),
            "ReviewedOutputs": json.dumps(reviewed),
        },
        ExecutionStage.POST_EXECUTION,
    )

    assert update == {}
    assert apply_answer_edit(answer, reviewed) is answer


@pytest.mark.parametrize("edit", ["filter", "tool-review", "llm-review"])
async def test_gemini_replay_respects_guardrail_edits(
    httpx_mock: HTTPXMock,
    gemini: BaseChatModel,
    connector: tuple[BaseTool, AsyncMock],
    edit: str,
) -> None:
    """An edit to one call must not restore redacted input or affect its sibling."""
    tool, _ = connector
    node = create_llm_node(gemini, [tool])
    first = {"mode": "model", "query": "private"}
    second = {"mode": "model", "query": "invoices"}
    parts: list[dict[str, Any]] = [
        {
            "functionCall": {"name": _CONNECTOR, "args": first},
            "thoughtSignature": _SIGNATURE,
        },
        {"functionCall": {"name": _CONNECTOR, "args": second}},
        {"functionCall": {"name": _END, "args": {}}},
    ]
    httpx_mock.add_response(json=_vertex_reply(parts))
    httpx_mock.add_response(json=_vertex_reply([{"text": "done"}]))
    state = AgentGuardrailsGraphState(messages=[HumanMessage("List records.")])
    answer = (await node(state))["messages"][0]
    state.messages.append(answer)
    assert answer.tool_calls[0]["args"] == {"mode": "configured", "query": "private"}

    redacted = {"mode": "configured"}
    if edit == "llm-review":
        edited = apply_answer_edit(
            answer,
            {
                _CONNECTOR: redacted,
                f"{_CONNECTOR} (2)": None,
                _END: None,
            },
        )
        assert edited is not None
    else:
        if edit == "filter":
            update = _filter_tool_input_fields(
                state,
                [FieldReference(path="query", source=FieldSource.INPUT)],
                _CONNECTOR,
            ).command
        else:
            update = _process_tool_escalation_response(
                state,
                {"ReviewedInputs": json.dumps(redacted)},
                ExecutionStage.PRE_EXECUTION,
                _CONNECTOR,
            )
        assert isinstance(update, Command)
        assert update.update is not None
        edited = update.update["messages"][0]

    state.messages[-1] = edited
    state.messages.extend(
        ToolMessage("ok", tool_call_id=call["id"], name=call["name"])
        for call in edited.tool_calls
    )
    await node(state)
    contents = json.loads(httpx_mock.get_requests()[1].content)["contents"]
    assert "private" not in json.dumps(contents)
    calls = [
        part for item in contents for part in item["parts"] if "functionCall" in part
    ]
    assert calls[0]["functionCall"]["args"] == redacted
    assert calls[0]["thoughtSignature"] == _SIGNATURE
    assert calls[1:] == parts[1:]
    assert edited.tool_calls[1]["args"]["mode"] == "configured"


@pytest.mark.parametrize("provider", ["gpt", "claude"])
async def test_gpt_and_claude_replay_matching_results(
    httpx_mock: HTTPXMock,
    batch: list[tuple[str, dict[str, Any]]],
    connector: tuple[BaseTool, AsyncMock],
    provider: str,
) -> None:
    tool, activity = connector
    # Unsigned batches only defer raise_error when end_execution is also present.
    names = [name for name, _ in batch]
    call_ids = [f"call_{name}" for name in names if name != _RAISE or _END in names]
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
        response_pairs = [
            (msg["tool_call_id"], msg["content"])
            for msg in messages
            if msg["role"] == "tool"
        ]
    else:
        assert [
            part["id"] for part in messages[1]["content"] if part["type"] == "tool_use"
        ] == call_ids
        response_pairs = [
            (part["tool_use_id"], part["content"])
            for part in messages[2]["content"]
            if part["type"] == "tool_result"
        ]
    assert [call_id for call_id, _ in response_pairs] == call_ids
    for call_id, content in response_pairs:
        if call_id == f"call_{_CONNECTOR}":
            assert json.loads(content) == _RESULT
        else:
            assert content.startswith("Deferred:")
    activity.assert_awaited_once()
    assert result == {"summary": "Final output"}


@pytest.mark.parametrize(
    ("use_responses_api", "invalid_arguments"),
    [(False, True), (True, True), (False, False)],
    ids=["chat-completions-malformed", "responses-malformed", "unadvertised-control"],
)
async def test_gpt_recovers_from_an_extra_call_in_a_mixed_batch(
    httpx_mock: HTTPXMock,
    connector: tuple[BaseTool, AsyncMock],
    use_responses_api: bool,
    invalid_arguments: bool,
) -> None:
    tool, activity = connector
    extra_name = _CONNECTOR if invalid_arguments else "set_conversational_output"
    extra_args = "{" if invalid_arguments else "{}"
    first_calls = [
        ("extra", extra_name, extra_args),
        ("end", _END, '{"summary":"Premature output"}'),
        ("lookup", _CONNECTOR, '{"query":"invoices"}'),
    ]
    final_calls = [("final", _END, '{"summary":"Final output"}')]
    for index, calls in enumerate([first_calls, final_calls]):
        if use_responses_api:
            httpx_mock.add_response(
                json={
                    "id": f"resp_{index}",
                    "object": "response",
                    "model": "gpt-4.1",
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "id": f"fc_{call_id}",
                            "call_id": call_id,
                            "name": name,
                            "arguments": args,
                        }
                        for call_id, name, args in calls
                    ],
                }
            )
        else:
            httpx_mock.add_response(
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": name, "arguments": args},
                                    }
                                    for call_id, name, args in calls
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            )

    model = ChatOpenAI(
        model="gpt-4.1",
        api_key=SecretStr("test"),
        max_retries=0,
        use_responses_api=use_responses_api,
    )
    agent: Any = create_agent(
        model,
        [tool],
        [HumanMessage(content="List the invoices.")],
        output_schema=Output,
    ).compile()
    assert await agent.ainvoke({}) == {"summary": "Final output"}

    first_request, follow_up = httpx_mock.get_requests()
    body = json.loads(follow_up.content)
    if use_responses_api:
        assert first_request.url.path.endswith("/responses")
        replayed_ids = [
            item["call_id"] for item in body["input"] if item["type"] == "function_call"
        ]
        response_pairs = [
            (item["call_id"], item["output"])
            for item in body["input"]
            if item["type"] == "function_call_output"
        ]
    else:
        messages = body["messages"]
        replayed_ids = [call["id"] for call in messages[1]["tool_calls"]]
        response_pairs = [
            (msg["tool_call_id"], msg["content"])
            for msg in messages
            if msg["role"] == "tool"
        ]
    expected_ids = (
        ["end", "lookup"] if invalid_arguments else ["extra", "end", "lookup"]
    )
    assert replayed_ids == expected_ids
    assert [call_id for call_id, _ in response_pairs] == expected_ids
    responses = dict(response_pairs)
    assert responses["end"].startswith("Deferred:")
    assert json.loads(responses["lookup"]) == _RESULT
    if not invalid_arguments:
        assert f"Error: {extra_name} is not a valid tool" in responses["extra"]
    activity.assert_awaited_once()
