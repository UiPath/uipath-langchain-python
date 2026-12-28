"""Tests for agent_memory_tools.py module."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from uipath.platform.errors import EnrichedException
from uipath.platform.memory import (
    MemoryHistorySearchResponse,
    MemoryHistoryStep,
    MemoryNote,
    MemoryNoteSearchResponse,
)

from uipath_langchain.agent.tools import create_agent_memory_tools

TRACE_ID = "8ee7804296b83c3028271ef212ce0360"
SPAN_ID = "892515ad9c39ec8d"

EVERY_CALL = [
    ("search_memory_notes", {"query": "refund"}),
    ("read_memory_note", {"key": "refund-limits"}),
    ("search_past_runs", {"query": "refund"}),
    ("read_past_run", {"trace_id": TRACE_ID, "span_id": SPAN_ID}),
]


def _http_error(status: int) -> EnrichedException:
    request = httpx.Request("POST", "https://example.com/api")
    response = httpx.Response(status, request=request, text="secret server detail")
    return EnrichedException(
        httpx.HTTPStatusError("failed", request=request, response=response)
    )


def _step(attributes: str | None) -> MemoryHistoryStep:
    return MemoryHistoryStep(
        span_id=SPAN_ID,
        trace_id=TRACE_ID,
        name="Tool call",
        start_time="2026-12-08T16:12:39Z",
        attributes=attributes,
    )


@pytest.fixture
def memory() -> MagicMock:
    memory = MagicMock()
    memory.search_notes_async = AsyncMock(
        return_value=MemoryNoteSearchResponse.model_validate(
            {"hits": [{"key": "refund-limits", "title": "Refund limits"}]}
        )
    )
    memory.retrieve_note_async = AsyncMock(
        return_value=MemoryNote.model_validate(
            {
                "key": "refund-limits",
                "title": "Refund limits",
                "description": "Who approves",
                "body": "Above 500 a manager approves.",
                "sources": [{"traceId": TRACE_ID}],
            }
        )
    )
    memory.search_history_async = AsyncMock(
        return_value=MemoryHistorySearchResponse.model_validate(
            {
                "hits": [
                    {
                        "traceId": TRACE_ID,
                        "spanId": SPAN_ID,
                        "name": "Tool call",
                        "snippets": ["order 42 was refunded"],
                    }
                ]
            }
        )
    )
    memory.retrieve_history_async = AsyncMock(
        return_value=[_step('{"output": "caf\\u00e9"}')]
    )
    return memory


@pytest.fixture
def tools(memory: MagicMock) -> dict[str, BaseTool]:
    sdk = MagicMock(memory=memory)
    return {
        tool.name: tool
        for tool in create_agent_memory_tools(folder_path="Shared", uipath_sdk=sdk)
    }


def test_offers_the_four_tools(tools: dict[str, BaseTool]) -> None:
    assert list(tools) == [name for name, _ in EVERY_CALL]
    assert {tool.metadata["tool_type"] for tool in tools.values() if tool.metadata} == {
        "agent_memory"
    }


def test_note_query_is_optional_for_the_model(tools: dict[str, BaseTool]) -> None:
    schema = convert_to_openai_tool(tools["search_memory_notes"])["function"]
    assert "query" not in schema["parameters"].get("required", [])


async def test_search_notes(tools: dict[str, BaseTool], memory: MagicMock) -> None:
    result = await tools["search_memory_notes"].ainvoke({"query": " refund "})

    memory.search_notes_async.assert_awaited_once_with(
        "refund", top=10, folder_path="Shared"
    )
    assert result["notes"][0]["key"] == "refund-limits"


async def test_empty_note_query_lists_more_notes(
    tools: dict[str, BaseTool], memory: MagicMock
) -> None:
    await tools["search_memory_notes"].ainvoke({})

    memory.search_notes_async.assert_awaited_once_with(
        None, top=50, folder_path="Shared"
    )


async def test_read_note_leaves_out_its_sources(tools: dict[str, BaseTool]) -> None:
    result = await tools["read_memory_note"].ainvoke({"key": "refund-limits"})

    assert result["body"] == "Above 500 a manager approves."
    assert "sources" not in result


async def test_search_past_runs_looks_back_as_far_as_the_service_allows(
    tools: dict[str, BaseTool], memory: MagicMock
) -> None:
    result = await tools["search_past_runs"].ainvoke({"query": '"order 42"'})

    memory.search_history_async.assert_awaited_once_with(
        '"order 42"', top=8, days=90, folder_path="Shared"
    )
    step = result["steps"][0]
    assert (step["trace_id"], step["span_id"]) == (TRACE_ID, SPAN_ID)


async def test_read_past_run_undoes_json_escapes(
    tools: dict[str, BaseTool], memory: MagicMock
) -> None:
    result = await tools["read_past_run"].ainvoke(
        {"trace_id": TRACE_ID, "span_id": SPAN_ID}
    )

    memory.retrieve_history_async.assert_awaited_once_with(
        TRACE_ID, [SPAN_ID], folder_path="Shared"
    )
    assert result["content"] == '{"output": "café"}'
    assert "next_offset" not in result


async def test_long_step_is_read_in_parts(
    tools: dict[str, BaseTool], memory: MagicMock
) -> None:
    stored = json.dumps({"output": "".join(str(n % 10) for n in range(45_000))})
    memory.retrieve_history_async.return_value = [_step(stored)]

    parts: list[str] = []
    offset: int | None = 0
    while offset is not None:
        part = await tools["read_past_run"].ainvoke(
            {"trace_id": TRACE_ID, "span_id": SPAN_ID, "offset": offset}
        )
        parts.append(part["content"])
        offset = part.get("next_offset")

    assert len(parts) == 3
    assert "".join(parts) == stored


@pytest.mark.parametrize(
    ("stored", "shown"),
    [
        ("not json", "not json"),
        (r'{"a": "\ud83d\ude00 \u4f60"}', '{"a": "😀 你"}'),
        (r'{"amount": 12345678901234567890.12}', '{"amount": 12345678901234567890.12}'),
        (r'{"path": "C:\\u0041"}', r'{"path": "C:\\u0041"}'),
        (r'{"quote": "\u0022\u000a"}', r'{"quote": "\"\n"}'),
        (r'{"half": "\ud83d"}', r'{"half": "\ud83d"}'),
    ],
    ids=["not json", "pair", "long number", "backslash", "quote", "half a pair"],
)
async def test_read_past_run_changes_only_the_escapes(
    tools: dict[str, BaseTool], memory: MagicMock, stored: str, shown: str
) -> None:
    memory.retrieve_history_async.return_value = [_step(stored)]

    result = await tools["read_past_run"].ainvoke(
        {"trace_id": TRACE_ID, "span_id": SPAN_ID}
    )

    assert result["content"] == shown


@pytest.mark.parametrize("attributes", [None, ""])
async def test_step_the_caller_may_not_see_is_reported(
    tools: dict[str, BaseTool], memory: MagicMock, attributes: str | None
) -> None:
    memory.retrieve_history_async.return_value = [_step(attributes)]

    result = await tools["read_past_run"].ainvoke(
        {"trace_id": TRACE_ID, "span_id": SPAN_ID}
    )

    assert result == {"error": "This step is empty or you may not read it."}


async def test_unknown_step_is_reported(
    tools: dict[str, BaseTool], memory: MagicMock
) -> None:
    memory.retrieve_history_async.return_value = []

    result = await tools["read_past_run"].ainvoke(
        {"trace_id": TRACE_ID, "span_id": SPAN_ID}
    )

    assert result == {"error": "There is no step with these ids."}


@pytest.mark.parametrize(
    "error",
    [_http_error(403), _http_error(429), _http_error(503), httpx.ConnectError("down")],
    ids=["403", "429", "503", "no connection"],
)
@pytest.mark.parametrize(("name", "arguments"), EVERY_CALL)
async def test_failed_lookup_does_not_end_the_run(
    tools: dict[str, BaseTool],
    memory: MagicMock,
    name: str,
    arguments: dict[str, Any],
    error: Exception,
) -> None:
    for method in (
        memory.search_notes_async,
        memory.retrieve_note_async,
        memory.search_history_async,
        memory.retrieve_history_async,
    ):
        method.side_effect = error

    result = await tools[name].ainvoke(arguments)

    assert result == {
        "error": "Memory is not available right now. Continue without it."
    }


async def test_missing_note_is_told_apart_from_an_outage(
    tools: dict[str, BaseTool], memory: MagicMock
) -> None:
    memory.retrieve_note_async.side_effect = _http_error(404)

    result = await tools["read_memory_note"].ainvoke({"key": "gone"})

    assert result == {"error": "There is no note with this key."}


@pytest.mark.parametrize("name", ["search_memory_notes", "search_past_runs"])
async def test_long_query_is_cut_to_what_the_service_accepts(
    tools: dict[str, BaseTool], memory: MagicMock, name: str
) -> None:
    await tools[name].ainvoke({"query": "x" * 1001})

    call = (memory.search_notes_async.await_args_list or []) + (
        memory.search_history_async.await_args_list or []
    )
    assert call[0].args[0] == "x" * 1000


async def test_past_runs_need_a_query(
    tools: dict[str, BaseTool], memory: MagicMock
) -> None:
    result = await tools["search_past_runs"].ainvoke({"query": " "})

    assert result == {"error": "Give at least one word to look for."}
    memory.search_history_async.assert_not_awaited()
