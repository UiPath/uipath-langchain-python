"""What is checked in a chat with guardrails, and when a check ends the run.

Runs go through the react graph and the runtime.
"""

import json
import logging
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from uipath.core.guardrails import (
    ApplyTo,
    FieldReference,
    FieldSource,
    GuardrailScope,
    GuardrailValidationResult,
    UniversalRule,
)
from uipath.platform.guardrails import DetectionScope, with_detection_scope

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.exceptions.guardrail_block import get_guardrail_block
from uipath_langchain.agent.guardrails.actions import (
    FilterAction,
    LogAction,
)
from uipath_langchain.agent.guardrails.unanswered_messages import (
    LEFT_OUT_RESULT,
    NO_RESULT,
)
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

from ._guarded_chat import (
    FAILED,
    PASSED,
    SECRET,
    _answer,
    _approval,
    _assert_blocked,
    _confirmed_run,
    _filter_email,
    _graph,
    _guardrail,
    _Model,
    _Output,
    _sent_emails,
    _serve,
    _service_error,
    _Storage,
    _stream,
    _tool,
)


def _runtime(graph: Any, storage: _Storage | None = None) -> UiPathLangGraphRuntime:
    return UiPathLangGraphRuntime(
        graph=graph, runtime_id="run", storage=storage or _Storage()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "blocked", "output"),
    [
        ("Agent", "Hi", False),
        ("Llm", "Hi", False),
        ("Tool", '"to"', False),
        ("Tool", "Send_Email done", True),
        ("Llm", "Sent.", True),
        ("Agent", "Sent.", True),
    ],
)
async def test_a_block_ends_the_run_and_says_what_it_was_about(
    monkeypatch: pytest.MonkeyPatch, scope: str, blocked: str, output: bool
) -> None:
    _serve(monkeypatch, lambda name, text: blocked in text)
    model = _Model(replies=[_answer("", ("Send_Email", {"to": "c"}, "c1"))])
    model.replies.append(_answer("Sent."))
    tools = ["Send_Email"] if scope == "Tool" else None
    graph = _graph(model, [_tool("Send_Email")], [_guardrail(scope, tools=tools)])

    run = await _stream(_runtime(graph))

    _assert_blocked(run)
    assert run.error is not None
    block = get_guardrail_block(run.error)
    assert block is not None
    assert (block.scope, block.output) == (GuardrailScope(scope), output)
    assert block.detail == "PII (email)"
    if scope == "Tool":
        assert len(model.replies) == 1


@pytest.mark.asyncio
async def test_a_tool_whose_output_check_fails_does_not_run_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent, send = _sent_emails()
    _serve(monkeypatch, lambda name, text: "sent" in text, _service_error())
    calls = [_answer("", ("Send_Email", {"to": "c"}, f"c{n}")) for n in "12"]
    graph = _graph(
        _Model(replies=calls),
        [_tool("Send_Email", send)],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    assert run.error is not None
    assert len(sent) == 1


class _OutputWithFields(_Output):
    contact: str


@pytest.mark.asyncio
async def test_an_agent_output_check_reads_the_custom_output_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    fields = _answer("", ("set_conversational_output", {"contact": SECRET}, "fields"))
    graph = _graph(
        _Model(replies=[_answer("All set."), fields]),
        guardrails=[_guardrail("Agent")],
        output_schema=_OutputWithFields,
    )

    run = await _stream(_runtime(graph))

    _assert_blocked(run)


def _logged_run(scope: str, conversational_guardrails: bool = True) -> Any:
    async def look_up(to: str = "") -> str:
        return "Found them"

    tools = ["Look_Up"] if scope == "Tool" else None
    return _graph(
        _Model(replies=[_answer("", ("Look_Up", {"to": "c"}, "c1")), _answer("Done")]),
        [_tool("Look_Up", look_up)],
        [(_guardrail(scope, tools=tools)[0], LogAction("logged"))],
        conversational_guardrails=conversational_guardrails,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["Agent", "Llm", "Tool"])
async def test_a_guardrail_that_only_logs_never_ends_the_exchange(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, scope: str
) -> None:
    service = _serve(monkeypatch, lambda name, text: True, _service_error())

    with caplog.at_level(logging.INFO):
        run = await _stream(_runtime(_logged_run(scope)))

    assert run.error is None
    assert run.of("result") == [("result", "c1", "Found them", False)]
    assert list(run.texts().values()) == ["Done"]
    # Each failed check was logged by the action, as a violation is.
    assert caplog.messages.count("logged") == len(service.calls) >= 2


@pytest.mark.asyncio
async def test_without_chat_guardrails_a_logging_guardrails_failed_check_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: True, _service_error())

    run = await _stream(_runtime(_logged_run("Agent", False)))

    assert run.error is not None


# An input the user edits while confirming a call.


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
    paused = await _stream(_runtime(graph, storage))
    assert paused.of("card") == [("card", "c1", {"to": "c"})]

    resumed = await _stream(
        _runtime(graph, storage), resume=_approval(paused, edited={"to": SECRET})
    )

    _assert_blocked(resumed)
    assert sent == []
    resumed.assert_never_sent(SECRET)


@pytest.mark.asyncio
@pytest.mark.parametrize("edited", [None, {"to": "d"}], ids=["as-is", "edited"])
async def test_a_confirmed_call_that_passes_runs_once_with_what_was_confirmed(
    monkeypatch: pytest.MonkeyPatch, edited: dict[str, Any] | None
) -> None:
    service = _serve(monkeypatch)
    sent, send = _sent_emails()
    model = _Model(
        replies=[_answer("", ("Send_Email", {"to": "c"}, "c1")), _answer("Sent.")]
    )
    graph, storage = _confirmed_run(
        model, [_guardrail("Tool", tools=["Send_Email"])], run=send
    )
    paused = await _stream(_runtime(graph, storage))
    assert len(service.calls) == 1

    resumed = await _stream(
        _runtime(graph, storage), resume=_approval(paused, edited=edited)
    )

    assert resumed.error is None
    assert sent == [{"to": (edited or {"to": "c"})["to"], "cc": None}]
    # The input is checked again only if it was edited; then comes the output.
    inputs = [text for _, text in service.calls[1:-1]]
    assert [json.loads(text) for text in inputs] == ([edited] if edited else [])
    if edited:
        assert resumed.of("result")[0][2]["meta"]["executed_args"] == edited


@pytest.mark.asyncio
async def test_each_confirmed_call_of_a_tool_is_asked_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    sent, send = _sent_emails()
    calls = [("Send_Email", {"to": to}, call_id) for to, call_id in ("a1", "b2")]
    model = _Model(replies=[_answer("", *calls), _answer("Sent.")])
    graph, storage = _confirmed_run(
        model, [_guardrail("Tool", tools=["Send_Email"])], run=send
    )

    first = await _stream(_runtime(graph, storage))
    second = await _stream(
        _runtime(graph, storage), resume=_approval(first, edited={"to": "d"})
    )
    last = await _stream(
        _runtime(graph, storage), resume=_approval(second, approved=False)
    )

    assert last.error is None
    assert [email["to"] for email in sent] == ["d"]


@pytest.mark.asyncio
async def test_an_edited_confirmation_is_filtered_again() -> None:
    sent, send = _sent_emails()
    model = _Model(
        replies=[_answer("", ("Send_Email", {"to": "c"}, "c1")), _answer("Sent.")]
    )
    guardrail, _ = _filter_email("Send_Email")
    guardrail.rules = [UniversalRule(rule_type="always", apply_to=ApplyTo.INPUT)]
    cc = FieldReference(path="cc", source=FieldSource.INPUT)
    graph, storage = _confirmed_run(
        model, [(guardrail, FilterAction(fields=[cc]))], run=send
    )
    paused = await _stream(_runtime(graph, storage))

    resumed = await _stream(
        _runtime(graph, storage),
        resume=_approval(paused, edited={"to": "d", "cc": SECRET}),
    )

    assert resumed.error is None
    assert sent == [{"to": "d", "cc": None}]
    assert resumed.of("result")[0][2]["meta"]["executed_args"] == {"to": "d"}
    resumed.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_without_chat_guardrails_an_edited_confirmation_is_not_checked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _serve(monkeypatch)
    sent, send = _sent_emails()
    model = _Model(
        replies=[_answer("", ("Send_Email", {"to": "c"}, "c1")), _answer("Sent.")]
    )
    graph, storage = _confirmed_run(
        model,
        [_guardrail("Tool", tools=["Send_Email"])],
        run=send,
        conversational_guardrails=False,
    )
    paused = await _stream(_runtime(graph, storage))

    resumed = await _stream(
        _runtime(graph, storage), resume=_approval(paused, edited={"to": "d"})
    )

    assert resumed.error is None
    assert [email["to"] for email in sent] == ["d"]
    assert len(service.calls) == 2


# Messages nobody answered.


def _user_texts(model: _Model) -> list[Any]:
    return [m.content for m in model.seen[-1] if isinstance(m, HumanMessage)]


def _results_seen(model: _Model) -> list[tuple[str, Any]]:
    return [
        (m.tool_call_id, m.content)
        for m in model.seen[-1]
        if isinstance(m, ToolMessage)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["Agent", "Llm"])
@pytest.mark.parametrize("verdict", [FAILED, _service_error()], ids=["blocks", "fails"])
async def test_an_unanswered_message_a_guardrail_blocks_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    verdict: GuardrailValidationResult | Exception,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text, verdict)
    model = _Model(replies=[_answer("Hello")])
    graph = _graph(model, guardrails=[_guardrail(scope)])

    run = await _stream(
        _runtime(graph),
        "Answer my previous message",
        history=[HumanMessage(f"Mail {SECRET}", id="u1")],
    )

    assert run.error is None
    assert list(run.texts().values()) == ["Hello"]
    assert _user_texts(model) == ["Answer my previous message"]


@pytest.mark.asyncio
async def test_an_unanswered_message_stays_left_out_once_a_later_one_was_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    model = _Model(replies=[_answer("Hello")])
    graph = _graph(model, guardrails=[_guardrail("Llm")])

    run = await _stream(
        _runtime(graph),
        "And now?",
        history=[
            HumanMessage(f"Mail {SECRET}", id="u1"),
            HumanMessage("Hi", id="u2"),
            _answer("Hi there", message_id="a1"),
        ],
    )

    assert run.error is None
    assert _user_texts(model) == ["Hi", "And now?"]


@pytest.mark.asyncio
async def test_a_blocked_tool_result_does_not_block_later_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def lookup(to: str = "") -> str:
        return f"mail {SECRET}"

    _serve(monkeypatch, lambda name, text: SECRET in text)
    model = _Model(replies=[_answer("", ("Lookup", {}, "c1")), _answer("Hello")])
    graph = _graph(model, [_tool("Lookup", lookup)], [_guardrail("Llm")])
    runtime = _runtime(graph)

    blocked = await _stream(runtime, "Look up")
    later = await _stream(runtime, "Hello")

    _assert_blocked(blocked)
    assert later.error is None
    assert list(later.texts().values()) == ["Hello"]
    assert _results_seen(model) == [("c1", LEFT_OUT_RESULT)]


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ['"to"', "Send_Email done"])
async def test_a_block_in_a_tool_leaves_no_call_without_a_result(
    monkeypatch: pytest.MonkeyPatch, blocked: str
) -> None:
    _serve(monkeypatch, lambda name, text: blocked in text)
    calls = [("Look_Up", {}, "c1"), ("Send_Email", {"to": "x"}, "c2")]
    model = _Model(replies=[_answer("", *calls), _answer("Hello")])
    runtime = _runtime(
        _graph(
            model,
            [_tool("Look_Up"), _tool("Send_Email")],
            [_guardrail("Tool", tools=["Send_Email"])],
        )
    )

    _assert_blocked(await _stream(runtime, "Send it"))
    later = await _stream(runtime, "Hello")

    assert later.error is None
    results = _results_seen(model)
    assert sorted(call_id for call_id, _ in results) == ["c1", "c2"]
    assert dict(results)["c2"] == NO_RESULT
    assert [type(m).__name__ for m in model.seen[-1]][-3:] == [
        "ToolMessage",
        "ToolMessage",
        "HumanMessage",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "checked"),
    [("Llm", True), ("Agent", False)],
)
async def test_only_model_checks_read_unanswered_tool_results(
    monkeypatch: pytest.MonkeyPatch, scope: str, checked: bool
) -> None:
    service = _serve(monkeypatch, lambda name, text: SECRET in text)
    model = _Model(replies=[_answer("Hello")])
    graph = _graph(model, guardrails=[_guardrail(scope)])

    run = await _stream(
        _runtime(graph),
        history=[
            HumanMessage("Look up", id="u1"),
            _answer("", ("Lookup", {}, "c1"), ("Lookup", {}, "c2"), message_id="a1"),
            ToolMessage(SECRET, tool_call_id="c1"),
            ToolMessage("fine", tool_call_id="c2"),
        ],
    )

    assert run.error is None
    first = LEFT_OUT_RESULT if checked else SECRET
    assert _results_seen(model) == [("c1", first), ("c2", "fine")]
    assert (SECRET in [text for _, text in service.calls]) is checked


@pytest.mark.asyncio
async def test_unanswered_messages_that_pass_reach_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _serve(monkeypatch)
    model = _Model(replies=[_answer("Hello")])
    graph = _graph(
        model, guardrails=[_guardrail("Agent", validator="user_prompt_attacks")]
    )

    await _stream(
        _runtime(graph),
        "Try again",
        history=[
            HumanMessage("Answered", id="u1"),
            _answer("Yes", message_id="a1"),
            HumanMessage("Stopped", id="u2"),
        ],
    )

    assert _user_texts(model) == ["Answered", "Stopped", "Try again"]
    assert service.calls == [("Agent", "Stopped"), ("Agent", "Try again")]


@pytest.mark.asyncio
async def test_a_blank_unanswered_message_is_not_sent_to_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The service rejects a blank input, which would count as a failed check.
    service = _serve(monkeypatch, lambda name, text: not text.strip(), _service_error())
    model = _Model(replies=[_answer("Hello")])
    graph = _graph(model, guardrails=[_guardrail("Agent")])

    run = await _stream(_runtime(graph), history=[HumanMessage(" ", id="u1")])

    assert run.error is None
    assert _user_texts(model) == [" ", "Hi"]
    assert all(text.strip() for _, text in service.calls)


@pytest.mark.asyncio
async def test_a_file_of_a_message_left_out_is_not_the_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(_Model(replies=[_answer("Hello")]), guardrails=[_guardrail("Agent")])
    attachment = {
        "id": str(uuid4()),
        "full_name": "invoice.pdf",
        "mime_type": "application/pdf",
    }
    config: Any = {"configurable": {"thread_id": "run"}}

    await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    SECRET, id="u1", additional_kwargs={"attachments": [attachment]}
                ),
                HumanMessage("Hi", id="u2"),
            ]
        },
        config,
    )

    state = (await graph.aget_state(config)).values
    assert state["inner_state"].job_attachments == {}


@pytest.mark.asyncio
async def test_a_blocked_file_does_not_block_later_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = str(uuid4())
    sent: list[list[str]] = []

    def evaluate(text: str, guardrail: Any, attachments: Any, **kwargs: Any) -> Any:
        sent.append([attachment.id for attachment in attachments or []])
        return FAILED if file_id in sent[-1] else PASSED

    monkeypatch.setattr(_serve(monkeypatch), "evaluate_guardrail", evaluate)
    guardrail, block = _guardrail("Llm")
    guardrail = with_detection_scope(guardrail, DetectionScope.BOTH)
    model = _Model(replies=[_answer("Hello")])
    runtime = _runtime(_graph(model, guardrails=[(guardrail, block)]))
    attachment = {
        "id": file_id,
        "full_name": "invoice.pdf",
        "mime_type": "application/pdf",
    }
    with_file = HumanMessage(
        "Read it", id="u1", additional_kwargs={"attachments": [attachment]}
    )

    with pytest.raises(AgentRuntimeError):
        async for _ in runtime.stream({"messages": [with_file]}):
            pass
    later = await _stream(runtime, "Hello")

    assert later.error is None
    assert sent[-1] == []


@pytest.mark.asyncio
async def test_the_reply_check_skips_files_only_a_tool_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[list[str]] = []

    def evaluate(text: str, guardrail: Any, attachments: Any, **kwargs: Any) -> Any:
        sent.append([attachment.id for attachment in attachments or []])
        return PASSED

    monkeypatch.setattr(_serve(monkeypatch), "evaluate_guardrail", evaluate)
    guardrail, block = _guardrail("Agent")
    guardrail = with_detection_scope(guardrail, DetectionScope.BOTH)
    file_id = str(uuid4())
    attachment = {
        "id": file_id,
        "full_name": "invoice.pdf",
        "mime_type": "application/pdf",
    }

    async def read(file: dict[str, str]) -> str:
        return "fine"

    given = {"ID": file_id, "FullName": "invoice.pdf", "MimeType": "application/pdf"}
    model = _Model(
        replies=[_answer("", ("Read_File", {"file": given}, "c1")), _answer("Done")]
    )
    runtime = _runtime(_graph(model, [_tool("Read_File", read)], [(guardrail, block)]))
    with_file = HumanMessage(
        "Read it", id="u1", additional_kwargs={"attachments": [attachment]}
    )

    async for _ in runtime.stream({"messages": [with_file]}):
        pass

    assert sent == [[file_id], []]


@pytest.mark.asyncio
async def test_without_chat_guardrails_unanswered_messages_are_not_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _serve(monkeypatch)
    model = _Model(replies=[_answer("Hello")])
    graph = _graph(
        model, guardrails=[_guardrail("Agent")], conversational_guardrails=False
    )

    await _stream(_runtime(graph), "Hi", history=[HumanMessage("Stopped", id="u1")])

    assert _user_texts(model) == ["Stopped", "Hi"]
    assert "Stopped" not in [text for _, text in service.calls]
