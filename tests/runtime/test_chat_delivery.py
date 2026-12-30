"""A guarded chat run, through the react graph and the runtime.

Only the model and the guardrails service are fakes: the chat events asserted
here are the ones a chat host gets.
"""

import asyncio
import json
from typing import Annotated, Any, TypedDict
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from uipath.core.guardrails import (
    FieldReference,
    FieldSource,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.llm_client import UiPathAPIError
from uipath.runtime import (
    UiPathRuntimeStatus,
)

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.guardrails.actions import (
    FilterAction,
    GuardrailAction,
)
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.tool_node import UiPathToolNode
from uipath_langchain.chat.hitl import (
    CANCELLED_RESULT,
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
)
from uipath_langchain.runtime._block_note import UNCHECKED_RESULT
from uipath_langchain.runtime.chat_guardrails import ChatGuardrails, ChatHoldBack
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

from ._guarded_chat import (
    SECRET,
    _answer,
    _approval,
    _assert_blocked,
    _confirmed_run,
    _filter_email,
    _graph,
    _guardrail,
    _Model,
    _Run,
    _sent_emails,
    _serve,
    _service_error,
    _Storage,
    _stream,
    _tool,
)


def _runtime(
    graph: Any,
    hold_back: ChatHoldBack | None = ChatHoldBack.NONE,
    storage: _Storage | None = None,
    hold_results: bool = False,
) -> UiPathLangGraphRuntime:
    return UiPathLangGraphRuntime(
        graph=graph,
        runtime_id="run",
        storage=storage or _Storage(),
        chat_guardrails=None
        if hold_back is None
        else ChatGuardrails(hold_back=hold_back, hold_results=hold_results),
    )


def _assert_unchecked(run: _Run) -> None:
    assert isinstance(run.error, AgentRuntimeError), run.error
    assert run.error.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )


def _gateway_block() -> UiPathAPIError:
    return UiPathAPIError.from_response(
        httpx.Response(
            400,
            request=httpx.Request("POST", "http://gateway/"),
            json={"message": "Request rejected due to Centralized guardrails"},
            headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
        )
    )


def _lookup_then_send(*last: Any) -> _Model:
    return _Model(
        replies=[
            _answer("Looking up.", ("Look_Up", {"to": "c"}, "c1"), message_id="m1"),
            _answer("Sending.", ("Send_Email", {"to": SECRET}, "c2"), message_id="m2"),
            *last,
        ]
    )


# No tool ran: only the user's own content is reverted.


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_back", list(ChatHoldBack))
@pytest.mark.parametrize("scope", ["Agent", "Llm"])
async def test_a_blocked_input_reverts_the_exchange(
    monkeypatch: pytest.MonkeyPatch, scope: str, hold_back: ChatHoldBack
) -> None:
    _serve(monkeypatch, lambda name, text: True)
    graph = _graph(_Model(replies=[]), guardrails=[_guardrail(scope)])

    run = await _stream(_runtime(graph, hold_back), SECRET)

    _assert_blocked(run)
    assert run.outcome == "reverted"
    # The host's only words for what was found, as the chat gets no note.
    assert getattr(run.error, "exchange_block_detail", None) == "PII (email)"
    assert run.chat == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "hold_back"),
    [("Llm", ChatHoldBack.TURN), ("Agent", ChatHoldBack.EXCHANGE)],
)
async def test_a_blocked_answer_is_never_sent_and_leaves_a_note(
    monkeypatch: pytest.MonkeyPatch, scope: str, hold_back: ChatHoldBack
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _Model(replies=[_answer(f"Mail {SECRET}")]), guardrails=[_guardrail(scope)]
    )

    run = await _stream(_runtime(graph, hold_back))

    _assert_blocked(run)
    assert run.outcome == "kept"
    subject = "LLM call" if scope == "Llm" else "Response"
    assert run.note() == f"{subject} blocked by an output guardrail: PII (email)"
    assert len(run.of("start")) == 1
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_a_blocked_tool_input_before_any_tool_ran_leaves_a_note_and_no_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: True)
    graph = _graph(
        _Model(replies=[_answer("", ("Send_Email", {"to": SECRET}, "c1"))]),
        [_tool("Send_Email")],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert run.outcome == "kept"
    assert run.of("card") == []
    assert run.note() == "Send Email blocked by an input guardrail: PII (email)"
    run.assert_closed()
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_an_llm_output_block_hides_the_answer_and_its_tool_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: "Sending" in text)
    graph = _graph(
        _lookup_then_send(),
        [_tool("Look_Up"), _tool("Send_Email")],
        [_guardrail("Llm")],
    )

    run = await _stream(_runtime(graph, ChatHoldBack.TURN))

    _assert_blocked(run)
    assert run.outcome == "kept"
    assert [part[1] for part in run.of("card")] == ["c1"]
    assert run.of("result") == [("result", "c1", "Look_Up done", False)]
    assert run.note() == "LLM call blocked by an output guardrail: PII (email)"
    run.assert_closed()
    run.assert_never_sent("Sending")
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_a_tool_input_block_after_a_tool_ran_keeps_the_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _lookup_then_send(),
        [_tool("Look_Up"), _tool("Send_Email", display_name="Send Email")],
        [_guardrail("Tool", "Secret name", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert run.outcome == "kept"
    assert [part[1] for part in run.of("card")] == ["c1"]
    assert run.note() == "Send Email blocked by an input guardrail: PII (email)"
    run.assert_closed()
    run.assert_never_sent(SECRET)
    run.assert_never_sent("Secret name")
    run.assert_never_sent("builder")
    assert isinstance(run.error, AgentRuntimeError)
    assert "Secret name" in run.error.error_info.detail


@pytest.mark.asyncio
async def test_a_blocked_tool_output_is_replaced_by_the_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def look_up(to: str = "") -> str:
        return f"Their address is {SECRET}"

    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _Model(replies=[_answer("", ("Look_Up", {"to": "c"}, "c1"))]),
        [_tool("Look_Up", look_up)],
        [_guardrail("Tool", tools=["Look_Up"])],
    )

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    note = "Look Up blocked by an output guardrail: PII (email)"
    assert run.outcome == "kept"
    assert run.of("result") == [("result", "c1", note, True)]
    assert run.replaced() == [("c1", False)]
    assert run.trace_hidden() == [("start", "c1", True), ("end", "c1", True)]
    assert run.note() == note
    assert [p[0] for p in run.chat[:8]] == [
        "start",
        "text_end",
        "card",
        "executing",
        "result",
        "end",
        "start",
        "text",
    ]
    run.assert_closed()
    run.assert_never_sent(SECRET)


def _client_side_tool(name: str, content: str) -> StructuredTool:
    async def answered_by_chat(to: str = "") -> ToolMessage:
        return ToolMessage(
            content,
            tool_call_id="c1",
            response_metadata={IS_CONVERSATIONAL_CLIENT_SIDE_TOOL: True},
        )

    return _tool(name, answered_by_chat, **{IS_CONVERSATIONAL_CLIENT_SIDE_TOOL: True})


# The chat ended a client-side call itself, so its stored result only changes when
# the new one is marked as a replacement.


@pytest.mark.asyncio
async def test_a_blocked_client_side_result_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _Model(replies=[_answer("", ("Pick", {"to": "c"}, "c1"))]),
        [_client_side_tool("Pick", f"They picked {SECRET}")],
        [_guardrail("Tool", tools=["Pick"])],
    )

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert run.of("result") == [("result", "c1", run.note(), True)]
    assert run.replaced() == [("c1", True)]


@pytest.mark.asyncio
async def test_a_filtered_client_side_result_is_replaced() -> None:
    graph = _graph(
        _Model(replies=[_answer("", ("Pick", {"to": "c"}, "c1")), _answer("Done")]),
        [_client_side_tool("Pick", json.dumps({"name": "Jane", "email": SECRET}))],
        [_filter_email("Pick")],
    )

    run = await _stream(_runtime(graph))

    assert run.error is None
    assert "Jane" in str(run.of("result"))
    run.assert_never_sent(SECRET)
    assert run.replaced() == [("c1", True)]


@pytest.mark.asyncio
async def test_a_client_side_result_that_passed_is_not_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    graph = _graph(
        _Model(replies=[_answer("", ("Pick", {"to": "c"}, "c1")), _answer("Done")]),
        [_client_side_tool("Pick", "They picked blue")],
        [_guardrail("Tool", tools=["Pick"])],
    )

    run = await _stream(_runtime(graph))

    assert run.error is None
    assert run.of("result") == []


@pytest.mark.asyncio
async def test_a_checked_call_shows_its_trace_once_its_output_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    graph = _graph(
        _lookup_then_send(_answer("Done")),
        [_tool("Look_Up"), _tool("Send_Email")],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    assert run.error is None
    assert run.trace_hidden() == [
        ("start", "c1", False),
        ("end", "c1", False),
        ("start", "c2", True),
        ("end", "c2", False),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [0, 0.05], ids=["fast-chat", "slow-chat"])
async def test_a_filtered_output_keeps_its_trace_hidden(delay: float) -> None:
    async def look_up(to: str = "") -> dict[str, str]:
        return {"name": "Jane", "email": SECRET}

    graph = _graph(
        _Model(replies=[_answer("", ("Look_Up", {"to": "c"}, "c1")), _answer("Done")]),
        [_tool("Look_Up", look_up)],
        [_filter_email("Look_Up")],
    )

    # A slow chat gets the tool's message once the guardrail has changed it.
    run = await _stream(_runtime(graph), delay=delay)

    assert run.error is None
    assert "Jane" in str(run.of("result"))
    run.assert_never_sent(SECRET)
    assert run.trace_hidden() == [("start", "c1", True), ("end", "c1", True)]


@pytest.mark.asyncio
async def test_an_llm_input_block_replaces_every_result_of_the_last_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def look_up(to: str = "") -> str:
        return f"Found {SECRET}" if to == "b" else "Found nothing"

    _serve(monkeypatch, lambda name, text: SECRET in text)
    model = _Model(
        replies=[
            _answer(
                "",
                ("Look_Up", {"to": "a"}, "c1"),
                ("Look_Up", {"to": "b"}, "c2"),
                message_id="m1",
            )
        ]
    )
    graph = _graph(model, [_tool("Look_Up", look_up)], [_guardrail("Llm")])

    run = await _stream(_runtime(graph, ChatHoldBack.TURN))

    _assert_blocked(run)
    note = "LLM call blocked by an input guardrail: PII (email)"
    assert run.outcome == "kept"
    stored = {part[1]: part[2:] for part in run.of("result")}
    assert stored == {"c1": (note, True), "c2": (note, True)}
    assert run.replaced() == [("c1", False), ("c2", False), ("c1", True), ("c2", True)]
    # The tool has no checks of its own, so its trace shows until the block.
    assert [hidden for _, _, hidden in run.trace_hidden()] == [False] * 4 + [True] * 2
    assert run.note() == note
    run.assert_closed()


@pytest.mark.asyncio
async def test_a_gateway_policy_block_replaces_the_last_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _graph(
        _Model(replies=[_answer("", ("Look_Up", {"to": "c"}, "c1")), _gateway_block()]),
        [_tool("Look_Up")],
    )

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert run.outcome == "kept"
    assert run.of("result")[-1] == (
        "result",
        "c1",
        "LLM call blocked by a guardrail",
        True,
    )
    assert run.note() == "LLM call blocked by a guardrail"
    assert run.replaced() == [("c1", False), ("c1", True)]
    run.assert_closed()


@pytest.mark.asyncio
async def test_a_gateway_policy_block_before_any_tool_reverts() -> None:
    graph = _graph(_Model(replies=[_gateway_block()]))

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert (run.outcome, run.chat) == ("reverted", [])


@pytest.mark.asyncio
async def test_an_agent_output_block_after_a_tool_keeps_results_and_no_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: "done" in text)
    graph = _graph(
        _Model(
            replies=[
                _answer("Checking.", ("Look_Up", {"to": "c"}, "c1")),
                _answer("All done."),
            ]
        ),
        [_tool("Look_Up")],
        [_guardrail("Agent", validator="harmful_content")],
    )

    run = await _stream(_runtime(graph, ChatHoldBack.EXCHANGE))

    _assert_blocked(run)
    assert run.outcome == "kept"
    assert run.of("result") == [("result", "c1", "Look_Up done", False)]
    assert run.note() == "Response blocked by an output guardrail: harmful content"
    assert len(run.texts()) == 1
    run.assert_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verdict",
    [
        GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason=f"Service failed on {SECRET}",
            error_type="provider_error",
        ),
        GuardrailValidationResult(
            result=GuardrailValidationResultType.FEATURE_DISABLED, reason="off"
        ),
    ],
    ids=["failed-closed", "feature-disabled"],
)
async def test_a_tool_check_that_could_not_be_done(
    monkeypatch: pytest.MonkeyPatch, verdict: GuardrailValidationResult
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text, verdict)
    graph = _graph(
        _lookup_then_send(),
        [_tool("Look_Up"), _tool("Send_Email")],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    assert run.outcome == "kept"
    assert run.note() == "Send Email blocked: an input guardrail could not be checked"
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "failing", "outcome", "note"),
    [
        ("Agent", "Hi", "reverted", None),
        ("Llm", "Hi", "reverted", None),
        (
            "Llm",
            "Hello",
            "kept",
            "LLM call blocked: an output guardrail could not be checked",
        ),
        (
            "Agent",
            "Hello",
            "kept",
            "Response blocked: an output guardrail could not be checked",
        ),
    ],
)
async def test_a_failing_guardrail_service_ends_the_exchange(
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    failing: str,
    outcome: str,
    note: str | None,
) -> None:
    _serve(monkeypatch, lambda name, text: failing in text, _service_error())
    graph = _graph(_Model(replies=[_answer("Hello")]), guardrails=[_guardrail(scope)])

    run = await _stream(_runtime(graph, ChatHoldBack.EXCHANGE))

    _assert_unchecked(run)
    assert run.outcome == outcome
    if note is None:
        assert run.chat == []
    else:
        assert run.note() == note
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_a_tool_whose_output_check_fails_does_not_run_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[str] = []

    async def send(to: str = "") -> str:
        sent.append(to)
        return "sent"

    _serve(monkeypatch, lambda name, text: "sent" in text, _service_error())
    graph = _graph(
        _Model(
            replies=[_answer("", ("Send_Email", {"to": "c"}, f"c{n}")) for n in "12"]
        ),
        [_tool("Send_Email", send)],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    assert sent == ["c"]
    _assert_unchecked(run)
    assert run.outcome == "kept"
    assert run.of("result") == [("result", "c1", UNCHECKED_RESULT, False)]
    assert run.note() == "Send Email blocked: an output guardrail could not be checked"
    run.assert_closed()
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_an_unreadable_state_keeps_the_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: True)
    graph = _graph(_Model(replies=[]), guardrails=[_guardrail("Agent")])

    async def unreadable(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("storage is down")

    monkeypatch.setattr(graph, "aget_state", unreadable)

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert run.outcome == "kept"


@pytest.mark.asyncio
async def test_failing_to_close_the_chat_still_raises_the_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _lookup_then_send(),
        [_tool("Look_Up"), _tool("Send_Email")],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    def fails(*args: Any) -> Any:
        raise RuntimeError("cannot close")

    monkeypatch.setattr(
        "uipath_langchain.runtime.chat_delivery.ChatDelivery.close", fails
    )

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert run.outcome == "kept"


@pytest.mark.asyncio
async def test_another_failure_says_nothing_about_the_exchange() -> None:
    graph = _graph(_Model(replies=[ValueError("boom")]))

    run = await _stream(_runtime(graph))

    assert run.error is not None
    assert not hasattr(run.error, "exchange_outcome")


# When things reach the chat.


@pytest.mark.asyncio
async def test_without_an_output_check_text_streams_as_it_arrives() -> None:
    graph = _graph(
        _Model(replies=[_answer("Hello there", message_id="m1")], streams=True)
    )

    run = await _stream(_runtime(graph))

    assert [part[2] for part in run.of("text")] == ["Hello", " there"]
    run.assert_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_back", list(ChatHoldBack))
async def test_a_passing_run_sends_everything_once(
    monkeypatch: pytest.MonkeyPatch, hold_back: ChatHoldBack
) -> None:
    _serve(monkeypatch)
    graph = _graph(
        _lookup_then_send(_answer("All done.", message_id="m3")),
        [_tool("Look_Up"), _tool("Send_Email")],
        [_guardrail("Llm"), _guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph, hold_back))

    assert run.error is None
    assert run.texts() == {"m1": "Looking up.", "m2": "Sending.", "m3": "All done."}
    assert [part[1] for part in run.of("card")] == ["c1", "c2"]
    assert [part[1] for part in run.of("result")] == ["c1", "c2"]
    assert len(run.of("start")) == len(run.of("end")) == 3
    run.assert_closed()


@pytest.mark.asyncio
async def test_a_turns_text_waits_for_its_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    def checked(name: str, text: str) -> bool:
        order.append("check")
        return False

    _serve(monkeypatch, checked)
    graph = _graph(
        _Model(replies=[_answer("Hello there")], streams=True),
        guardrails=[_guardrail("Llm")],
    )

    await _stream(
        _runtime(graph, ChatHoldBack.TURN),
        on_part=lambda part: order.append(part[0]),
    )

    assert order == ["check", "check", "start", "text", "text_end", "end"]


@pytest.mark.asyncio
async def test_a_card_is_sent_while_the_tool_runs_and_its_result_after_it() -> None:
    card_seen = asyncio.Event()

    async def slow(to: str = "") -> str:
        await asyncio.wait_for(card_seen.wait(), timeout=10)
        return "done"

    graph = _graph(
        _Model(replies=[_answer("", ("Look_Up", {"to": "c"}, "c1")), _answer("Ok")]),
        [_tool("Look_Up", slow)],
    )

    run = await _stream(
        _runtime(graph, ChatHoldBack.EXCHANGE),
        on_part=lambda part: card_seen.set() if part[0] == "card" else None,
    )

    assert run.error is None
    assert run.of("result") == [("result", "c1", "done", False)]
    kinds = [part[0] for part in run.chat]
    assert kinds.index("result") < kinds.index("text")


@pytest.mark.asyncio
async def test_a_card_carries_the_arguments_the_tool_gets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    guardrail, _ = _guardrail("Tool", tools=["Send_Email"])
    cc = FieldReference(path="cc", source=FieldSource.INPUT)
    graph = _graph(
        _Model(
            replies=[
                _answer("", ("Send_Email", {"to": "c", "cc": SECRET}, "c1")),
                _answer("Sent."),
            ]
        ),
        [_tool("Send_Email")],
        [(guardrail, FilterAction(fields=[cc]))],
    )

    run = await _stream(_runtime(graph))

    assert run.of("card") == [("card", "c1", {"to": "c"})]
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_without_chat_guardrails_the_card_comes_with_the_answer() -> None:
    graph = _graph(
        _Model(
            replies=[
                _answer("Looking.", ("Look_Up", {"to": "c"}, "c1"), message_id="m1"),
                _answer("Ok", message_id="m2"),
            ]
        ),
        [_tool("Look_Up")],
        conversational_guardrails=False,
    )

    run = await _stream(_runtime(graph, None))

    assert run.chat == [
        ("start", "m1"),
        ("text", "m1", "Looking."),
        ("text_end", "m1"),
        ("card", "c1", {"to": "c"}),
        ("executing", "c1"),
        ("result", "c1", "Look_Up done", False),
        ("end", "m1"),
        ("start", "m2"),
        ("text", "m2", "Ok"),
        ("text_end", "m2"),
        ("end", "m2"),
    ]


# Confirmation: the run pauses and is streamed again, maybe by another process.


@pytest.mark.asyncio
async def test_a_confirmation_shows_the_card_and_keeps_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    model = _Model(
        replies=[
            _answer("Sending.", ("Send_Email", {"to": "c"}, "c1"), message_id="m1"),
            _answer("Sent.", message_id="m2"),
        ]
    )
    graph, storage = _confirmed_run(
        model, [_guardrail("Agent"), _guardrail("Tool", tools=["Send_Email"])]
    )

    paused = await _stream(_runtime(graph, ChatHoldBack.EXCHANGE, storage))

    assert paused.chat == [("start", "m1"), ("card", "c1", {"to": "c"})]
    assert paused.payloads[-1].tool_call.start.require_confirmation is True

    resumed = await _stream(
        _runtime(graph, ChatHoldBack.EXCHANGE, storage), resume=_approval(paused)
    )

    assert resumed.error is None
    assert resumed.of("card") == []
    assert resumed.of("result")[0][1] == "c1"
    assert resumed.texts() == {"m1": "Sending.", "m2": "Sent."}
    assert [part[1] for part in resumed.of("end")] == ["m1", "m2"]


@pytest.mark.asyncio
async def test_a_block_after_a_resume_closes_what_the_chat_already_got(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: "Sent" in text)
    model = _Model(
        replies=[
            _answer("Sending.", ("Send_Email", {"to": "c"}, "c1"), message_id="m1"),
            _answer("Sent.", message_id="m2"),
        ]
    )
    graph, storage = _confirmed_run(model, [_guardrail("Agent")])
    paused = await _stream(_runtime(graph, ChatHoldBack.EXCHANGE, storage))

    resumed = await _stream(
        _runtime(graph, ChatHoldBack.EXCHANGE, storage), resume=_approval(paused)
    )

    assert resumed.outcome == "kept"
    assert resumed.of("end")[0] == ("end", "m1")
    assert resumed.note() == "Response blocked by an output guardrail: PII (email)"
    resumed.assert_never_sent("Sending.")
    resumed.assert_never_sent("Sent.")


@pytest.mark.asyncio
async def test_a_tool_that_ran_before_the_suspension_keeps_the_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    model = _Model(
        replies=[
            _answer("", ("Look_Up", {"to": "c"}, "c1")),
            _answer("", ("Send_Email", {"to": "c"}, "c2")),
            _answer(f"Mail {SECRET}"),
        ]
    )
    graph, storage = _confirmed_run(model, [_guardrail("Llm")], [_tool("Look_Up")])
    paused = await _stream(_runtime(graph, ChatHoldBack.TURN, storage))
    assert paused.of("result") == [("result", "c1", "Look_Up done", False)]

    resumed = await _stream(
        _runtime(graph, ChatHoldBack.TURN, storage),
        resume=_approval(paused, approved=False),
    )

    assert resumed.outcome == "kept"
    assert resumed.note() == "LLM call blocked by an output guardrail: PII (email)"
    resumed.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_a_block_after_a_rejected_confirmation_closes_its_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _serve(monkeypatch)
    model = _Model(replies=[_answer("", ("Send_Email", {"to": "c"}, "c1"))])
    graph, storage = _confirmed_run(model, [_guardrail("Tool", tools=["Send_Email"])])
    paused = await _stream(_runtime(graph, storage=storage))
    assert [part[1] for part in paused.of("card")] == ["c1"]
    # The input check passed before the confirmation; its output check now fails.
    monkeypatch.setattr(service, "fails", lambda name, text: True)

    resumed = await _stream(
        _runtime(graph, storage=storage), resume=_approval(paused, approved=False)
    )

    note = "Send Email blocked by an output guardrail: PII (email)"
    assert resumed.outcome == "kept"
    assert resumed.of("result") == [("result", "c1", note, True)]
    assert resumed.note() == note


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_results", [True, False])
@pytest.mark.parametrize("scope", ["Llm", "Tool"])
async def test_a_declined_call_is_not_said_to_have_run(
    monkeypatch: pytest.MonkeyPatch, scope: str, hold_results: bool
) -> None:
    service = _serve(monkeypatch, verdict=_service_error())
    sent, send = _sent_emails()
    model = _Model(replies=[_answer("", ("Send_Email", {"to": "c"}, "c1"))])
    guardrail = (
        _guardrail("Llm", validator="prompt_injection")
        if scope == "Llm"
        else _guardrail("Tool", tools=["Send_Email"])
    )
    graph, storage = _confirmed_run(model, [guardrail], run=send)
    paused = await _stream(_runtime(graph, storage=storage, hold_results=hold_results))
    # The checks before the confirmation passed; the next one can't be done.
    monkeypatch.setattr(service, "fails", lambda name, text: True)

    resumed = await _stream(
        _runtime(graph, storage=storage, hold_results=hold_results),
        resume=_approval(paused, approved=False),
    )

    _assert_unchecked(resumed)
    assert sent == []
    declined = json.loads(CANCELLED_RESULT)
    assert resumed.of("result") == [("result", "c1", declined, False)]


@pytest.mark.asyncio
async def test_a_held_declined_call_is_not_said_to_have_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: name == "Tool")
    sent, send = _sent_emails()
    calls = [("Send_Email", {"to": "c"}, "c1"), ("Look_Up", {"to": "c"}, "c2")]
    graph, storage = _confirmed_run(
        _Model(replies=[_answer("", *calls)]),
        [
            _guardrail("Llm", validator="prompt_injection"),
            _guardrail("Tool", tools=["Look_Up"]),
        ],
        [_tool("Look_Up")],
        run=send,
    )
    paused = await _stream(_runtime(graph, storage=storage, hold_results=True))

    resumed = await _stream(
        _runtime(graph, storage=storage, hold_results=True),
        resume=_approval(paused, approved=False),
    )

    _assert_blocked(resumed)
    assert sent == []
    declined = json.loads(CANCELLED_RESULT)
    assert [part for part in resumed.of("result") if part[1] == "c1"] == [
        ("result", "c1", declined, False)
    ]


@pytest.mark.asyncio
async def test_an_edited_confirmation_is_checked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    sent, send = _sent_emails()
    model = _Model(replies=[_answer("", ("Send_Email", {"to": "c"}, "c1"))])
    graph, storage = _confirmed_run(
        model, [_guardrail("Tool", tools=["Send_Email"])], run=send
    )
    paused = await _stream(_runtime(graph, storage=storage))
    assert paused.of("card") == [("card", "c1", {"to": "c"})]

    resumed = await _stream(
        _runtime(graph, storage=storage),
        resume=_approval(paused, edited={"to": SECRET}),
    )

    _assert_blocked(resumed)
    note = "Send Email blocked by an input guardrail: PII (email)"
    assert sent == []
    assert resumed.outcome == "kept"
    assert resumed.of("executing") == []
    assert resumed.of("result") == [("result", "c1", note, True)]
    assert resumed.note() == note
    resumed.assert_never_sent(SECRET)


# A result the model's input check covers waits for it.


def _found_secret(**calls: str) -> tuple[_Model, StructuredTool]:
    """A model making the calls in one answer, and a look-up that finds the secret."""

    async def look_up(to: str = "") -> str:
        return f"Found {SECRET}"

    made = [(name, {"to": "c"}, call_id) for name, call_id in calls.items()]
    model = _Model(
        replies=[_answer("", *made, message_id="m1"), _answer("Done", message_id="m2")]
    )
    return model, _tool("Look_Up", look_up)


@pytest.mark.asyncio
async def test_a_result_the_model_must_not_read_never_reaches_the_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    model, look_up = _found_secret(Look_Up="c1")
    graph = _graph(model, [look_up], [_guardrail("Llm")])

    run = await _stream(_runtime(graph, ChatHoldBack.TURN, hold_results=True))

    _assert_blocked(run)
    note = "LLM call blocked by an input guardrail: PII (email)"
    assert run.outcome == "kept"
    assert run.of("result") == [("result", "c1", note, True)]
    assert run.replaced() == [("c1", False)]
    assert run.trace_hidden() == [("start", "c1", True), ("end", "c1", True)]
    assert run.note() == note
    run.assert_closed()
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_a_result_is_sent_once_the_model_may_read_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    def checked(name: str, text: str) -> bool:
        order.append("check")
        return False

    _serve(monkeypatch, checked)
    model, look_up = _found_secret(Look_Up="c1")
    model.streams = True
    graph = _graph(model, [look_up], [_guardrail("Llm", validator="prompt_injection")])

    run = await _stream(
        _runtime(graph, hold_results=True), on_part=lambda part: order.append(part[0])
    )

    assert run.error is None
    assert run.of("result") == [("result", "c1", f"Found {SECRET}", False)]
    assert order.index("card") < order.index("result") < order.index("text")
    assert order[order.index("card") : order.index("result")].count("check") == 1
    assert run.trace_hidden() == [("start", "c1", True), ("end", "c1", False)]
    run.assert_closed()


@pytest.mark.asyncio
async def test_a_result_does_not_wait_when_nothing_checks_the_models_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    model, look_up = _found_secret(Look_Up="c1")
    graph = _graph(model, [look_up], [_guardrail("Tool", tools=["Look_Up"])])

    run = await _stream(_runtime(graph, hold_results=True))

    kinds = [part[0] for part in run.chat]
    assert kinds.index("result") < kinds.index("text")


@pytest.mark.asyncio
async def test_a_reply_the_agents_check_blocked_is_not_sent_to_the_model_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    model = _Model(
        replies=[
            _answer(f"Looking up {SECRET}", ("Look_Up", {}, "c1")),
            _answer("Found it."),
            _answer("Hello"),
        ]
    )
    graph = _graph(model, [_tool("Look_Up")], [_guardrail("Agent")])
    runtime = _runtime(graph, ChatHoldBack.EXCHANGE)

    blocked = await _stream(runtime, "Look up")
    later = await _stream(runtime, "Hello")

    _assert_blocked(blocked)
    assert later.error is None
    answers = [m for m in model.seen[-1] if isinstance(m, AIMessage)]
    assert [answer.content for answer in answers] == [blocked.note()] * 2
    assert [call["id"] for call in answers[0].tool_calls] == ["c1"]


@pytest.mark.asyncio
async def test_a_result_waits_across_a_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    model, look_up = _found_secret(Look_Up="c1", Send_Email="c2")
    guardrails = [_guardrail("Llm", validator="prompt_injection")]
    graph, storage = _confirmed_run(model, guardrails, [look_up])

    paused = await _stream(_runtime(graph, storage=storage, hold_results=True))

    assert [part[1] for part in paused.of("card")] == ["c1", "c2"]
    paused.assert_never_sent(SECRET)

    resumed = await _stream(
        _runtime(graph, storage=storage, hold_results=True), resume=_approval(paused)
    )

    assert resumed.error is None
    assert resumed.of("result") == [
        ("result", "c1", f"Found {SECRET}", False),
        ("result", "c2", "Send_Email done", False),
    ]
    assert resumed.trace_hidden() == [("end", "c1", False), ("end", "c2", False)]


@pytest.mark.asyncio
async def test_a_call_that_ran_before_a_confirmation_is_still_known_to_have_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _serve(monkeypatch, verdict=_service_error())
    model, look_up = _found_secret(Look_Up="c1", Send_Email="c2")
    guardrails = [_guardrail("Llm", validator="prompt_injection")]
    graph, storage = _confirmed_run(model, guardrails, [look_up])
    paused = await _stream(_runtime(graph, storage=storage, hold_results=True))
    monkeypatch.setattr(service, "fails", lambda name, text: True)

    resumed = await _stream(
        _runtime(graph, storage=storage, hold_results=True),
        resume=_approval(paused, approved=False),
    )

    assert resumed.of("result") == [
        ("result", "c1", UNCHECKED_RESULT, False),
        ("result", "c2", json.loads(CANCELLED_RESULT), False),
    ]
    resumed.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_a_result_still_unchecked_when_another_call_is_blocked_is_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: name == "Tool")
    model, look_up = _found_secret(Look_Up="c1", Send_Email="c2")
    graph = _graph(
        model,
        [look_up, _tool("Send_Email")],
        [
            _guardrail("Llm", validator="prompt_injection"),
            _guardrail("Tool", tools=["Send_Email"]),
        ],
    )

    run = await _stream(_runtime(graph, hold_results=True))

    _assert_blocked(run)
    assert run.of("result") == [("result", "c1", UNCHECKED_RESULT, False)]
    run.assert_never_sent(SECRET)
    run.assert_closed()


# The agent has to know that the tool ran, or it runs it again.


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_results", [True, False])
async def test_a_result_the_model_check_could_not_read_says_the_tool_ran(
    monkeypatch: pytest.MonkeyPatch, hold_results: bool
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text, _service_error())
    model, look_up = _found_secret(Look_Up="c1")
    graph = _graph(model, [look_up], [_guardrail("Llm", validator="prompt_injection")])

    run = await _stream(_runtime(graph, hold_results=hold_results))

    _assert_unchecked(run)
    assert run.outcome == "kept"
    assert run.of("result")[-1] == ("result", "c1", UNCHECKED_RESULT, False)
    assert run.note() == "LLM call blocked: an input guardrail could not be checked"
    if hold_results:
        run.assert_never_sent(SECRET)


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_results", [True, False])
async def test_a_failed_tool_whose_result_was_not_checked_stays_failed(
    monkeypatch: pytest.MonkeyPatch, hold_results: bool
) -> None:
    async def fails(to: str = "") -> str:
        raise ValueError(SECRET)

    _serve(monkeypatch, lambda name, text: SECRET in text, _service_error())
    model, _ = _found_secret(Look_Up="c1")
    graph = _graph(
        model,
        [_tool("Look_Up", fails)],
        [_guardrail("Llm", validator="prompt_injection")],
    )

    run = await _stream(_runtime(graph, hold_results=hold_results))

    assert run.of("result")[-1] == ("result", "c1", UNCHECKED_RESULT, True)
    if hold_results:
        run.assert_never_sent(SECRET)


# A sibling running when another call is blocked.


class _Parallel(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@pytest.mark.asyncio
async def test_a_sibling_still_running_is_closed_as_stopped() -> None:
    running = asyncio.Event()

    async def slow(to: str = "") -> str:
        running.set()
        await asyncio.sleep(30)
        return "never"

    async def blocked(state: _Parallel) -> dict[str, Any]:
        await running.wait()
        await asyncio.sleep(0.05)
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
            title="Guardrail violation",
            detail="Blocked.",
        )

    def answer(state: _Parallel) -> dict[str, Any]:
        return {"messages": [_answer("", ("Slow", {}, "c1"), message_id="m1")]}

    slow_node = UiPathToolNode(_tool("Slow", slow))

    async def run_slow(state: _Parallel) -> Any:
        return await slow_node.ainvoke(AgentGraphState(messages=state["messages"]))

    builder = StateGraph(_Parallel)
    builder.add_node("agent", answer)
    builder.add_node("Slow", run_slow)
    builder.add_node("guard", blocked)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "Slow")
    builder.add_edge("agent", "guard")
    builder.add_edge("Slow", END)
    builder.add_edge("guard", END)

    run = await _stream(_runtime(builder.compile(checkpointer=InMemorySaver())))

    assert run.outcome == "kept"
    assert run.of("result") == [("result", "c1", "Stopped before it finished.", True)]
    assert run.replaced() == [("c1", False)]
    assert run.trace_hidden()[-1] == ("end", "c1", True)
    assert run.note() == "Request blocked by a guardrail"
    run.assert_closed()


@pytest.mark.asyncio
async def test_a_nested_graphs_tool_calls_are_not_the_runs() -> None:
    inner = _graph(
        _Model(replies=[_answer("", ("Inner", {}, "i1")), _answer("inner answer")]),
        [_tool("Inner")],
    )

    async def delegate(to: str = "") -> str:
        await inner.ainvoke({"messages": [HumanMessage("go")]}, _thread())
        return "delegated"

    graph = _graph(
        _Model(replies=[_answer("", ("Delegate", {}, "c1")), _answer("Ok")]),
        [_tool("Delegate", delegate)],
    )

    run = await _stream(_runtime(graph))

    assert [part[1] for part in run.of("card")] == ["c1"]
    run.assert_closed()


def _thread() -> Any:
    return {"configurable": {"thread_id": str(uuid4())}}


@pytest.mark.asyncio
async def test_a_tool_result_of_an_earlier_exchange_does_not_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: True)
    graph = _graph(_Model(replies=[]), guardrails=[_guardrail("Agent")])
    history = [
        HumanMessage("Look it up", id="u1"),
        _answer("", ("Look_Up", {}, "old"), message_id="a1"),
        ToolMessage("found", tool_call_id="old", id="t1"),
        HumanMessage("Again", id="u2"),
    ]
    runtime = _runtime(graph)

    with pytest.raises(AgentRuntimeError) as raised:
        async for _ in runtime.stream({"messages": history}):
            pass

    assert vars(raised.value)["exchange_outcome"] == "reverted"


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["Agent", "Llm"])
async def test_a_tool_that_ran_in_the_last_run_of_the_conversation_does_not_count(
    monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _Model(replies=[_answer("", ("Look_Up", {}, "c1")), _answer("Done.")]),
        [_tool("Look_Up")],
        [_guardrail(scope)],
    )
    first = await _stream(_runtime(graph))
    assert first.error is None

    second = await _stream(_runtime(graph), SECRET)

    _assert_blocked(second)
    assert second.outcome == "reverted"
    assert second.chat == []


# A tool that suspends the job, and an action that edits an answer.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [{}, {IS_CONVERSATIONAL_CLIENT_SIDE_TOOL: True}],
    ids=["job-tool", "client-side-tool"],
)
async def test_a_tool_that_suspends_is_shown_before_the_pause_and_once(
    monkeypatch: pytest.MonkeyPatch, metadata: dict[str, Any]
) -> None:
    async def waits(to: str = "") -> str:
        return str(interrupt("wait"))

    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _Model(replies=[_answer("", ("Wait", {}, "c1")), _answer(f"Mail {SECRET}")]),
        [_tool("Wait", waits, **metadata)],
        [_guardrail("Llm")],
    )
    storage = _Storage()

    paused = await _stream(_runtime(graph, ChatHoldBack.TURN, storage))

    assert paused.result is not None
    assert paused.result.status == UiPathRuntimeStatus.SUSPENDED
    assert [part[0] for part in paused.chat] == [
        "start",
        "text_end",
        "card",
        "executing",
    ]
    assert isinstance(paused.result.output, dict)

    resumed = await _stream(
        _runtime(graph, ChatHoldBack.TURN, storage),
        resume={key: "answered" for key in paused.result.output},
    )

    assert resumed.outcome == "kept"
    assert resumed.of("card") == []
    assert resumed.of("result") == [("result", "c1", "answered", False)]
    assert resumed.of("end")[0][1] == paused.chat[0][1]
    resumed.assert_never_sent(SECRET)


class _Review(GuardrailAction):
    """Pauses the run for a person, who changes or rejects what was checked."""

    @property
    def action_type(self) -> str:
        return "Review"

    def action_node(self, **kwargs: Any) -> Any:
        async def review(state: Any) -> dict[str, Any]:
            if interrupt("review") == "reject":
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
                    title="Rejected",
                    detail="Rejected.",
                )
            state.messages[-1].content = "Reviewed"
            return {"messages": state.messages}

        return f"review_{kwargs['execution_stage'].value}", review


@pytest.mark.asyncio
@pytest.mark.parametrize("client_side", [False, True], ids=["tool", "client-side"])
@pytest.mark.parametrize(
    ("answer", "result"),
    [
        ("change", ("result", "c1", "Reviewed", False)),
        ("reject", ("result", "c1", "Stopped before it finished.", True)),
    ],
)
async def test_an_output_checked_across_a_pause_stays_hidden_and_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    result: tuple[Any, ...],
    client_side: bool,
) -> None:
    async def look_up(to: str = "") -> str:
        return f"Found {SECRET}"

    _serve(monkeypatch, lambda name, text: SECRET in text)
    tool = (
        _client_side_tool("Look_Up", f"Found {SECRET}")
        if client_side
        else _tool("Look_Up", look_up)
    )
    graph = _graph(
        _Model(replies=[_answer("", ("Look_Up", {}, "c1")), _answer("Done")]),
        [tool],
        [(_guardrail("Tool", tools=["Look_Up"])[0], _Review())],
    )
    storage = _Storage()

    paused = await _stream(_runtime(graph, storage=storage))

    assert paused.result is not None
    assert paused.trace_hidden() == [("start", "c1", True)]
    assert isinstance(paused.result.output, dict)

    resumed = await _stream(
        _runtime(graph, storage=storage),
        resume={key: answer for key in paused.result.output},
    )

    assert resumed.of("result") == [result]
    assert resumed.trace_hidden() == [("end", "c1", True)]
    assert resumed.replaced() == [("c1", client_side)]
    resumed.assert_never_sent(SECRET)


class _Mask(GuardrailAction):
    """Replaces the answer with a masked one, as a masking action does."""

    @property
    def action_type(self) -> str:
        return "Mask"

    def action_node(self, **kwargs: Any) -> Any:
        async def mask(state: Any) -> dict[str, Any]:
            answer = state.messages[-1]
            return {"messages": [answer.model_copy(update={"content": "Mail ***"})]}

        return f"mask_{kwargs['execution_stage'].value}", mask


@pytest.mark.asyncio
@pytest.mark.parametrize("streams", [False, True])
async def test_held_text_takes_the_edited_version(
    monkeypatch: pytest.MonkeyPatch, streams: bool
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    guardrail, _ = _guardrail("Llm", validator="harmful_content")
    graph = _graph(
        _Model(replies=[_answer(f"Mail {SECRET}", message_id="m1")], streams=streams),
        guardrails=[(guardrail, _Mask())],
    )

    run = await _stream(_runtime(graph, ChatHoldBack.TURN))

    assert run.error is None
    assert run.texts() == {"m1": "Mail ***"}
    run.assert_never_sent(SECRET)
