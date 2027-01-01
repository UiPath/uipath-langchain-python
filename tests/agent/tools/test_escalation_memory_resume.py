"""Escalation memory behavior across the suspend/resume cycle of a human task."""

import json
import operator
from collections.abc import Iterator
from typing import Annotated, Any, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import ToolCall
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from uipath.agent.models.agent import (
    AgentEscalationResourceConfig,
    AgentQuickFormEscalationChannel,
)
from uipath.platform.action_center.tasks import Task

from uipath_langchain.agent.tools.escalation_memory import (
    EscalationMemoryCachedResult,
)
from uipath_langchain.agent.tools.escalation_tool import create_escalation_tool

_MODULE = "uipath_langchain.agent.tools.escalation_tool"


class _State(TypedDict, total=False):
    result: Any


class _CallState(TypedDict, total=False):
    call: ToolCall
    results: Annotated[list[Any], operator.add]


class _Mocks:
    def __init__(
        self, lookup: AsyncMock, ingest: AsyncMock, create_task: AsyncMock
    ) -> None:
        self.lookup = lookup
        self.ingest = ingest
        self.create_task = create_task


@pytest.fixture
def mocks() -> Iterator[_Mocks]:
    with (
        patch(f"{_MODULE}._check_escalation_memory_cache") as lookup,
        patch(f"{_MODULE}._ingest_escalation_memory") as ingest,
        patch(f"{_MODULE}._resolve_user_id", return_value=None),
        patch(
            f"{_MODULE}.get_current_span_and_trace_ids",
            return_value=("3a064d559eca5d62", "5d3feebba60343dfb9364b89ee304a5b"),
        ),
        patch(f"{_MODULE}.UiPath") as uipath_class,
    ):
        lookup.return_value = None
        create_task = AsyncMock(return_value=Task(id=1, key="k", title="Escalation"))
        client = MagicMock()
        client.tasks.create_quickform_async = create_task
        uipath_class.return_value = client
        yield _Mocks(lookup, ingest, create_task)


def _field(field_id: str, direction: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": field_id,
        "label": field_id,
        "type": "string",
        "direction": direction,
        **extra,
    }


def _resource(*fields: dict[str, Any]) -> AgentEscalationResourceConfig:
    properties = {field["id"]: {"type": "string"} for field in fields}
    return AgentEscalationResourceConfig(
        name="approval",
        description="Request approval",
        channels=[
            AgentQuickFormEscalationChannel.model_validate(
                {
                    "name": "quick_form",
                    "type": "actionCenterQuickForm",
                    "description": "Quick form",
                    "inputSchema": {"type": "object", "properties": properties},
                    "outputSchema": {"type": "object", "properties": properties},
                    "properties": {
                        "schema": {
                            "schemaId": "00000000-0000-0000-0000-000000000abc",
                            "fields": list(fields),
                            "outcomes": [{"name": "Approve"}, {"name": "Reject"}],
                        }
                    },
                    "recipients": [],
                }
            )
        ],
        isAgentMemoryEnabled=True,
        memorySpaceId="space-123",
    )


def _graph(resource: AgentEscalationResourceConfig, args: dict[str, Any]) -> Any:
    tool = create_escalation_tool(resource)

    async def escalate(state: _State) -> _State:
        call = ToolCall(args=args, id="call-1", name=tool.name)
        return {"result": await tool.awrapper(tool, call, {})}  # type: ignore[attr-defined]

    builder = StateGraph(_State)
    builder.add_node("escalate", escalate)
    builder.add_edge(START, "escalate")
    builder.add_edge("escalate", END)
    return builder.compile(checkpointer=MemorySaver())


_CONFIG: RunnableConfig = {"configurable": {"thread_id": "t"}}


async def _complete_task(graph: Any, action: str, data: dict[str, Any]) -> Any:
    """Resume by interrupt id with the finished task, as the UiPath runtime does."""
    [waiting] = (await graph.aget_state(_CONFIG)).interrupts
    task = {"id": 1, "key": "k", "title": "Escalation", "action": action, "data": data}
    return await graph.ainvoke(Command(resume={waiting.id: task}), _CONFIG)


class TestLookupOnResume:
    async def test_memory_is_searched_once_when_a_person_decides(
        self, mocks: _Mocks
    ) -> None:
        graph = _graph(_resource(_field("comment", "inOut")), {"comment": ""})

        await graph.ainvoke({}, _CONFIG)
        assert mocks.lookup.await_count == 1
        final = await _complete_task(graph, "Reject", {"comment": "no"})

        assert mocks.create_task.await_count == 1
        assert mocks.lookup.await_count == 1
        assert final["result"]["outcome"] == "Reject"

    async def test_reviewer_decision_wins_over_memory_saved_while_waiting(
        self, mocks: _Mocks
    ) -> None:
        """A match that appears during the wait must not replace the person's answer."""
        mocks.lookup.side_effect = [
            None,
            EscalationMemoryCachedResult(output={"comment": "yes"}, outcome="Approve"),
        ]
        graph = _graph(_resource(_field("comment", "inOut")), {"comment": ""})

        await graph.ainvoke({}, _CONFIG)
        final = await _complete_task(graph, "Reject", {"comment": "no"})

        assert final["result"]["outcome"] == "Reject"
        assert final["result"]["output"] == {"comment": "no"}
        mocks.ingest.assert_awaited_once()

    async def test_open_task_is_not_answered_from_memory_when_another_completes(
        self, mocks: _Mocks
    ) -> None:
        """Completing one of two open tasks replays the other, which still waits."""
        tool = create_escalation_tool(_resource(_field("comment", "inOut")))

        async def escalate(state: _CallState) -> _CallState:
            return {"results": [await tool.awrapper(tool, state["call"], {})]}  # type: ignore[attr-defined]

        calls = [
            ToolCall(args={"comment": ""}, id=call_id, name=tool.name)
            for call_id in ("call-1", "call-2")
        ]
        builder = StateGraph(_CallState)
        builder.add_node("escalate", escalate)
        builder.add_conditional_edges(
            START, lambda _: [Send("escalate", {"call": call}) for call in calls]
        )
        graph = builder.compile(checkpointer=MemorySaver())

        state = await graph.ainvoke({"results": []}, _CONFIG)
        first, second = state["__interrupt__"]
        mocks.lookup.return_value = EscalationMemoryCachedResult(
            output={"comment": "yes"}, outcome="Approve"
        )
        task = {"id": 1, "key": "k", "title": "Escalation", "action": "Reject"}
        for waiting in (first, second):
            answer = {**task, "data": {"comment": "no"}}
            state = await graph.ainvoke(Command(resume={waiting.id: answer}), _CONFIG)

        assert [result["outcome"] for result in state["results"]] == ["Reject"] * 2
        assert mocks.create_task.await_count == 2
        assert mocks.lookup.await_count == 2


class TestResolvedFromMemory:
    async def test_result_says_it_came_from_memory(self, mocks: _Mocks) -> None:
        mocks.lookup.return_value = EscalationMemoryCachedResult(
            output={"comment": "yes"}, outcome="Approve"
        )
        graph = _graph(_resource(_field("comment", "inOut")), {"comment": ""})

        final = await graph.ainvoke({}, _CONFIG)

        assert final["result"]["resolved_from_memory"] is True
        mocks.create_task.assert_not_awaited()

    async def test_result_of_a_person_is_not_marked(self, mocks: _Mocks) -> None:
        graph = _graph(_resource(_field("comment", "inOut")), {"comment": ""})

        await graph.ainvoke({}, _CONFIG)
        final = await _complete_task(graph, "Approve", {"comment": "ok"})

        assert "resolved_from_memory" not in final["result"]


_ALWAYS_LOCKED = {"id": "r", "conditions": [], "effects": {"disabled": True}}
_SOMETIMES_LOCKED = {
    "id": "r",
    "conditions": [{"when": "comment", "is": "x"}],
    "effects": {"disabled": True},
}
_UNLOCKED = {**_SOMETIMES_LOCKED, "effects": {"disabled": False}}


class TestSavedAnswer:
    @pytest.mark.parametrize(
        ("decision", "saved"),
        [
            (_field("decision", "input"), False),
            (_field("decision", "inOut", rules=[_ALWAYS_LOCKED]), False),
            (_field("decision", "inOut", rules=[_SOMETIMES_LOCKED]), True),
            (_field("decision", "inOut", rules=[_ALWAYS_LOCKED, _UNLOCKED]), True),
            (_field("decision", "inOut", rules=[_UNLOCKED, _ALWAYS_LOCKED]), False),
            (_field("decision", "inOut", rules=None), True),
            (_field("decision", "output"), True),
        ],
        ids=[
            "input",
            "always-locked",
            "sometimes-locked",
            "unlocked-again",
            "locked-again",
            "in-out",
            "output",
        ],
    )
    async def test_only_fields_the_reviewer_could_edit_are_saved(
        self, mocks: _Mocks, decision: dict[str, Any], saved: bool
    ) -> None:
        """A locked recommendation is not the reviewer's answer."""
        resource = _resource(decision, _field("comment", "output"))
        graph = _graph(resource, {"decision": "Approve", "comment": ""})

        await graph.ainvoke({}, _CONFIG)
        await _complete_task(
            graph, "Reject", {"decision": "Approve", "comment": "Not eligible"}
        )

        assert mocks.ingest.await_args is not None
        answer = json.loads(mocks.ingest.await_args.kwargs["answer"])
        assert answer["outcome"] == "Reject"
        assert answer["output"] == {
            **({"decision": "Approve"} if saved else {}),
            "comment": "Not eligible",
        }
        attributes = json.loads(mocks.ingest.await_args.kwargs["attributes"])
        assert attributes["arguments"]["decision"] == "Approve"
