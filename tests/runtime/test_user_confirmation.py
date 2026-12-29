"""A guardrail that has the user confirm the tool calls it trips on, in a chat."""

import json
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from uipath.core.guardrails import (
    GuardrailValidationErrorType,
    GuardrailValidationResult,
)
from uipath.runtime import UiPathRuntimeStatus

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentStartupError
from uipath_langchain.agent.guardrails.actions import UserConfirmationAction
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.chat.hitl import (
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
    REQUIRE_CONVERSATIONAL_CONFIRMATION,
)
from uipath_langchain.runtime.chat_guardrails import ChatGuardrails
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

from ._guarded_chat import (
    FAILED,
    SECRET,
    _answer,
    _approval,
    _assert_blocked,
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

NOTE = "Send Email blocked by an input guardrail: PII (email)"
UNCHECKED = FAILED.model_copy(
    update={"error_type": GuardrailValidationErrorType.PROVIDER_ERROR}
)


def _asks(name: str = "ask") -> tuple[Any, UserConfirmationAction]:
    guardrail, _ = _guardrail("Tool", name, tools=["Send_Email"])
    return guardrail, UserConfirmationAction()


def _blocks(name: str = "block") -> Any:
    return _guardrail("Tool", name, tools=["Send_Email"])


class _Chat:
    """An agent that sends emails. With ``restarts``, each turn is run as by another
    process."""

    def __init__(
        self,
        *recipients: str,
        guardrails: list[Any] | None = None,
        always_confirms: bool = False,
        client_side: bool = False,
        conversational_guardrails: bool = True,
        result: str = "sent",
        restarts: bool = True,
        hold_results: bool = False,
    ) -> None:
        self.sent, send = _sent_emails()

        async def send_email(to: str = "", cc: str | None = None) -> str:
            await send(to, cc)
            return result

        calls = [("Send_Email", {"to": to}, f"c{n}") for n, to in enumerate(recipients)]
        self.model = _Model(replies=[_answer("", *calls), _answer("Done.")])
        metadata = {
            REQUIRE_CONVERSATIONAL_CONFIRMATION: always_confirms,
            IS_CONVERSATIONAL_CLIENT_SIDE_TOOL: client_side,
        }
        self._tool = _tool("Send_Email", send_email, **metadata)
        self._guardrails = guardrails or [_asks()]
        self._conversational_guardrails = conversational_guardrails
        self._checkpointer = InMemorySaver()
        self._storage = _Storage()
        self._restarts = restarts
        self._hold_results = hold_results
        self._runtime = self._start()

    def _start(self) -> UiPathLangGraphRuntime:
        graph = _graph(
            self.model,
            [self._tool],
            self._guardrails,
            self._checkpointer,
            self._conversational_guardrails,
        )
        return UiPathLangGraphRuntime(
            graph=graph,
            runtime_id="run",
            storage=self._storage,
            chat_guardrails=ChatGuardrails(hold_results=self._hold_results)
            if self._conversational_guardrails
            else None,
        )

    async def turn(self, resume: Any = None) -> _Run:
        if self._restarts:
            self._runtime = self._start()
        return await _stream(self._runtime, resume=resume)

    @property
    def recipients(self) -> list[str]:
        return [email["to"] for email in self.sent]


def _asked(run: _Run) -> dict[str, bool]:
    """The calls whose card the chat got, and whether it asks to confirm them."""
    return {
        payload.tool_call.tool_call_id: bool(
            payload.tool_call.start.require_confirmation
        )
        for payload in run.payloads
        if payload.tool_call and payload.tool_call.start
    }


@pytest.mark.asyncio
async def test_a_call_that_trips_waits_for_the_user_and_runs_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat(SECRET)

    paused = await chat.turn()

    assert _asked(paused) == {"c0": True}
    card = paused.payloads[-1].tool_call.start
    assert card.input == {"to": SECRET}
    assert set(card.input_schema["properties"]) == {"to", "cc"}
    assert paused.of("executing") == []
    assert chat.sent == []

    resumed = await chat.turn(_approval(paused))

    assert resumed.error is None
    assert chat.recipients == [SECRET]
    assert _asked(resumed) == {}
    assert resumed.of("result") == [("result", "c0", "sent", False)]
    assert [json.loads(text) for _, text in service.calls[:-1]] == [{"to": SECRET}]


@pytest.mark.asyncio
@pytest.mark.parametrize("always_confirms", [False, True])
async def test_a_rejected_call_is_cancelled_like_one_that_always_asks(
    monkeypatch: pytest.MonkeyPatch, always_confirms: bool
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text and not always_confirms)
    chat = _Chat(SECRET, always_confirms=always_confirms)
    paused = await chat.turn()

    resumed = await chat.turn(_approval(paused, approved=False))

    assert resumed.error is None
    assert chat.sent == []
    cancelled = {"meta": "Cancelled by user"}
    assert resumed.of("result") == [("result", "c0", cancelled, False)]
    assert json.loads(str(chat.model.seen[-1][-1].content)) == cancelled


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_results", [True, False])
@pytest.mark.parametrize("next_check", ["ask", "Llm"])
async def test_a_rejected_call_stays_cancelled_when_the_next_check_cannot_be_done(
    monkeypatch: pytest.MonkeyPatch, next_check: str, hold_results: bool
) -> None:
    service = _serve(monkeypatch, lambda name, text: name == "ask")
    chat = _Chat(
        SECRET, guardrails=[_asks(), _guardrail("Llm")], hold_results=hold_results
    )
    paused = await chat.turn()
    service.fails = lambda name, text: name == next_check
    service.verdict = _service_error()

    resumed = await chat.turn(_approval(paused, approved=False))

    assert isinstance(resumed.error, AgentRuntimeError)
    assert chat.sent == []
    cancelled = {"meta": "Cancelled by user"}
    assert resumed.of("result") == [("result", "c0", cancelled, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("restarts", [True, False])
async def test_only_the_call_that_trips_is_asked_about(
    monkeypatch: pytest.MonkeyPatch, restarts: bool
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat("a", SECRET, "b", restarts=restarts)

    paused = await chat.turn()

    assert _asked(paused) == {"c0": False, "c1": True}
    assert chat.recipients == ["a"]

    resumed = await chat.turn(_approval(paused))

    assert resumed.error is None
    assert _asked(resumed) == {"c2": False}
    assert chat.recipients == ["a", SECRET, "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("always_confirms", [False, True])
@pytest.mark.parametrize("cc", [None, "", [], {}])
async def test_empty_fields_the_form_adds_are_not_an_edit(
    monkeypatch: pytest.MonkeyPatch, always_confirms: bool, cc: Any
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat(SECRET, always_confirms=always_confirms)
    paused = await chat.turn()

    resumed = await chat.turn(_approval(paused, edited={"to": SECRET, "cc": cc}))

    assert resumed.error is None
    assert chat.recipients == [SECRET]
    assert resumed.of("result") == [("result", "c0", "sent", False)]


@pytest.mark.asyncio
async def test_a_call_the_chat_runs_itself_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat(SECRET, client_side=True)

    run = await chat.turn()

    _assert_blocked(run)
    assert _asked(run) == {}
    assert chat.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("always_confirms", [False, True])
async def test_an_edited_input_is_checked_again(
    monkeypatch: pytest.MonkeyPatch, always_confirms: bool
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    first = "c" if always_confirms else SECRET
    passes = _Chat(first, always_confirms=always_confirms)
    trips = _Chat(first, always_confirms=always_confirms)

    passed = await passes.turn(_approval(await passes.turn(), edited={"to": "d"}))
    tripped = await trips.turn(
        _approval(await trips.turn(), edited={"to": f"x{SECRET}"})
    )

    assert passed.error is None
    assert passes.recipients == ["d"]
    _assert_blocked(tripped)
    assert trips.sent == []
    assert tripped.outcome == "kept"
    assert tripped.note() == NOTE
    tripped.assert_never_sent(SECRET)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrails", [[_asks(), _blocks()], [_blocks(), _asks()]], ids=["last", "first"]
)
async def test_a_block_on_the_same_call_wins(
    monkeypatch: pytest.MonkeyPatch, guardrails: list[Any]
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat(SECRET, guardrails=guardrails)

    run = await chat.turn()

    _assert_blocked(run)
    assert _asked(run) == {}
    assert chat.sent == []
    assert run.note() == NOTE


@pytest.mark.asyncio
@pytest.mark.parametrize("always_confirms", [False, True])
async def test_the_user_is_asked_once_whoever_asks(
    monkeypatch: pytest.MonkeyPatch, always_confirms: bool
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat(
        SECRET, guardrails=[_asks("one"), _asks("two")], always_confirms=always_confirms
    )
    paused = await chat.turn()
    assert paused.result is not None and isinstance(paused.result.output, dict)
    assert len(paused.result.output) == 1

    resumed = await chat.turn(_approval(paused))

    assert resumed.result is not None
    assert resumed.result.status == UiPathRuntimeStatus.SUCCESSFUL
    assert chat.recipients == [SECRET]


@pytest.mark.asyncio
async def test_a_blocked_output_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, lambda name, text: "Found" in text)
    chat = _Chat("c", "d", result=f"Found {SECRET}")

    run = await chat.turn()

    _assert_blocked(run)
    assert chat.recipients == ["c"]
    assert run.note() == "Send Email blocked by an output guardrail: PII (email)"
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [_service_error(), UNCHECKED])
async def test_a_check_that_could_not_be_done_blocks_without_asking(
    monkeypatch: pytest.MonkeyPatch, verdict: GuardrailValidationResult | Exception
) -> None:
    _serve(monkeypatch, lambda name, text: '"c"' in text, verdict)
    chat, edited = _Chat("c"), _Chat("d", always_confirms=True)

    run = await chat.turn()
    rerun = await edited.turn(_approval(await edited.turn(), edited={"to": "c"}))

    assert _asked(run) == {}
    assert chat.sent == edited.sent == []
    for blocked in (run, rerun):
        assert blocked.error is not None
        assert (
            blocked.note()
            == "Send Email blocked: an input guardrail could not be checked"
        )


def test_an_autonomous_agent_is_refused() -> None:
    with pytest.raises(AgentStartupError) as raised:
        create_agent(_Model(replies=[]), [], [], guardrails=[_asks("No PII")])

    assert raised.value.error_info.detail == (
        "Guardrail 'No PII' uses User confirmation, which only works in "
        "conversational agents."
    )


@pytest.mark.asyncio
async def test_without_chat_guardrails_the_call_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat(SECRET, conversational_guardrails=False)

    run = await chat.turn()

    assert run.error is None
    assert chat.sent == []
    assert "Execution was blocked by guardrail" in str(chat.model.seen[-1][-1].content)
