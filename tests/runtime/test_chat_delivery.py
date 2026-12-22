"""A guarded chat run, through the react graph and the runtime.

Only the model and the guardrails service are fakes: the chat events asserted
here are the ones a chat host gets.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Annotated, Any, TypedDict
from uuid import uuid4

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.content import create_tool_call
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from uipath.core.guardrails import (
    ApplyTo,
    DeterministicGuardrail,
    FieldReference,
    FieldSource,
    GuardrailScope,
    GuardrailSelector,
    GuardrailValidationResult,
    GuardrailValidationResultType,
    UniversalRule,
)
from uipath.llm_client import UiPathAPIError
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import BuiltInValidatorGuardrail
from uipath.runtime import (
    UiPathRuntimeResult,
    UiPathRuntimeStatus,
    UiPathStreamOptions,
)
from uipath.runtime.events import UiPathRuntimeMessageEvent

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.guardrails.actions import (
    BlockAction,
    FilterAction,
    GuardrailAction,
    LogAction,
)
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.types import AgentGraphConfig, AgentGraphState
from uipath_langchain.agent.tools.tool_node import UiPathToolNode
from uipath_langchain.chat.hitl import (
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
    REQUIRE_CONVERSATIONAL_CONFIRMATION,
)
from uipath_langchain.runtime._block_note import UNCHECKED_RESULT
from uipath_langchain.runtime.chat_guardrails import ChatGuardrails, ChatHoldBack
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

SECRET = "jane@example.com"
PII_REASON = f"PII detected: Email: {SECRET} (total: 1 detections)"

PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason=PII_REASON
)


class _Output(BaseModel):
    uipath__agent_response_messages: list[Any] = Field(default_factory=list)


class _Model(BaseChatModel):
    """Answers in turn; streams each answer in two chunks."""

    replies: list[Any]
    streams: bool = False
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _next(self) -> AIMessage:
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        reply = self._next()
        message_id = reply.id or str(uuid4())
        text = str(reply.content)
        half = len(text) // 2
        calls = [
            {
                "name": call["name"],
                "args": json.dumps(call["args"]),
                "id": call["id"],
                "index": index,
            }
            for index, call in enumerate(reply.tool_calls)
        ]
        for chunk in (
            AIMessageChunk(content=text[:half], id=message_id),
            AIMessageChunk(
                content=text[half:],
                id=message_id,
                tool_call_chunks=calls,
                chunk_position="last",
            ),
        ):
            generation = ChatGenerationChunk(message=chunk)
            if run_manager is not None:
                await run_manager.on_llm_new_token(chunk.text, chunk=generation)
            yield generation

    def _should_stream(self, **kwargs: Any) -> bool:
        return self.streams


def _answer(
    text: str, *calls: tuple[str, dict[str, Any], str], message_id: str | None = None
) -> AIMessage:
    return AIMessage(
        content=text,
        id=message_id,
        tool_calls=[
            create_tool_call(name=name, args=args, id=call_id)
            for name, args, call_id in calls
        ],
    )


class _Service:
    """The guardrails service: fails a check when ``fails`` says so."""

    def __init__(
        self,
        fails: Callable[[str, str], bool],
        verdict: GuardrailValidationResult | Exception,
    ) -> None:
        self.fails = fails
        self.verdict = verdict
        self.calls: list[tuple[str, str]] = []
        self.guardrails = self

    def evaluate_guardrail(self, text: str, guardrail: Any, **kwargs: Any) -> Any:
        self.calls.append((guardrail.name, text))
        if not self.fails(guardrail.name, text):
            return PASSED
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    fails: Callable[[str, str], bool] = lambda name, text: False,
    verdict: GuardrailValidationResult | Exception = FAILED,
) -> _Service:
    service = _Service(fails, verdict)
    monkeypatch.setattr(
        "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath", lambda: service
    )
    return service


def _guardrail(
    scope: str,
    name: str | None = None,
    validator: str = "pii_detection",
    tools: list[str] | None = None,
) -> tuple[BuiltInValidatorGuardrail, BlockAction]:
    return (
        BuiltInValidatorGuardrail.model_validate(
            {
                "$guardrailType": "builtInValidator",
                "id": name or scope,
                "name": name or scope,
                "description": "Personal data",
                "enabledForEvals": True,
                "selector": {"scopes": [scope], "matchNames": tools},
                "validatorType": validator,
                "validatorParameters": [
                    {
                        "$parameterType": "enum-list",
                        "id": "entities",
                        "value": ["Email", "PhoneNumber"],
                    }
                ],
            }
        ),
        BlockAction("the builder's reason"),
    )


def _filter_email(tool_name: str) -> tuple[DeterministicGuardrail, FilterAction]:
    guardrail = DeterministicGuardrail(
        id="filter",
        name="filter",
        description="No emails",
        enabled_for_evals=True,
        selector=GuardrailSelector(
            scopes=[GuardrailScope.TOOL], match_names=[tool_name]
        ),
        guardrail_type="custom",
        rules=[UniversalRule(rule_type="always", apply_to=ApplyTo.OUTPUT)],
    )
    email = FieldReference(path="email", source=FieldSource.OUTPUT)
    return guardrail, FilterAction(fields=[email])


def _tool(
    name: str,
    run: Callable[..., Any] | None = None,
    **metadata: Any,
) -> StructuredTool:
    async def default(to: str = "") -> str:
        return f"{name} done"

    tool = StructuredTool.from_function(
        coroutine=run or default, name=name, description="x"
    )
    tool.metadata = metadata or None
    return tool


class _Storage:
    """Keeps values as a real store does, serialized."""

    def __init__(self) -> None:
        self.values: dict[Any, str] = {}

    async def set_value(
        self, runtime_id: str, namespace: str, key: str, value: Any
    ) -> None:
        self.values[(runtime_id, namespace, key)] = json.dumps(value)

    async def get_value(self, runtime_id: str, namespace: str, key: str) -> Any:
        value = self.values.get((runtime_id, namespace, key))
        return None if value is None else json.loads(value)


def _graph(
    model: _Model,
    tools: list[Any] | None = None,
    guardrails: list[Any] | None = None,
    checkpointer: InMemorySaver | None = None,
    conversational_guardrails: bool = True,
    output_schema: type[BaseModel] = _Output,
) -> Any:
    return create_agent(
        model,
        tools or [],
        [SystemMessage("You help.")],
        output_schema=output_schema,
        guardrails=guardrails,
        config=AgentGraphConfig(
            is_conversational=True,
            conversational_guardrails=conversational_guardrails,
        ),
    ).compile(checkpointer=checkpointer or InMemorySaver())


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


def _describe(event: Any) -> list[tuple[Any, ...]]:
    """One chat event as short tuples, in the order a chat applies its parts."""
    mid = event.message_id
    parts: list[tuple[Any, ...]] = []
    if event.start is not None:
        parts.append(("start", mid))
    if event.content_part is not None:
        if event.content_part.chunk is not None:
            parts.append(("text", mid, event.content_part.chunk.data))
        if event.content_part.end is not None:
            parts.append(("text_end", mid))
    call = event.tool_call
    if call is not None:
        if call.start is not None:
            parts.append(("card", call.tool_call_id, call.start.input))
        if call.executing is not None:
            parts.append(("executing", call.tool_call_id))
        if call.end is not None:
            parts.append(
                ("result", call.tool_call_id, call.end.output, call.end.is_error)
            )
    if event.end is not None:
        parts.append(("end", mid))
    return parts


class _Run:
    def __init__(self) -> None:
        self.chat: list[tuple[Any, ...]] = []
        self.payloads: list[Any] = []
        self.result: UiPathRuntimeResult | None = None
        self.error: Exception | None = None

    @property
    def outcome(self) -> str | None:
        return getattr(self.error, "exchange_outcome", None)

    def of(self, kind: str) -> list[tuple[Any, ...]]:
        return [part for part in self.chat if part[0] == kind]

    def texts(self) -> dict[str, str]:
        texts: dict[str, str] = {}
        for _, message_id, data in self.of("text"):
            texts[message_id] = texts.get(message_id, "") + data
        return texts

    def note(self) -> str:
        """The text of the closing note: its own message, the last of the run."""
        message_id = self.chat[-1][1]
        assert [part[0] for part in self.chat if part[1] == message_id] == [
            "start",
            "text",
            "text_end",
            "end",
        ]
        return self.texts()[message_id]

    def assert_closed(self) -> None:
        """Every message and card the chat got was ended."""
        assert {p[1] for p in self.of("start")} == {p[1] for p in self.of("end")}
        assert {p[1] for p in self.of("card")} == {p[1] for p in self.of("result")}

    def replaced(self) -> list[tuple[str, bool]]:
        """Each tool end as serialized: its call, and whether it is marked as
        replacing a result already sent."""
        ends = []
        for payload in self.payloads:
            tool_call = payload.model_dump(by_alias=True)["toolCall"]
            if tool_call and tool_call["endToolCall"]:
                metadata = tool_call["endToolCall"]["metaData"] or {}
                ends.append(
                    (tool_call["toolCallId"], metadata.get("resultReplaced", False))
                )
        return ends

    def trace_hidden(self) -> list[tuple[str, str, bool]]:
        """Each tool start and end as serialized, and whether it keeps the call's
        trace from the chat."""
        parts = []
        for payload in self.payloads:
            tool_call = payload.model_dump(by_alias=True)["toolCall"] or {}
            for kind in ("startToolCall", "endToolCall"):
                if event := tool_call.get(kind):
                    hidden = (event["metaData"] or {}).get("traceHidden", False)
                    parts.append((kind[:-8], tool_call["toolCallId"], hidden))
        return parts

    def assert_never_sent(self, value: str) -> None:
        sent = "".join(payload.model_dump_json() for payload in self.payloads)
        assert value not in sent


async def _stream(
    runtime: UiPathLangGraphRuntime,
    text: str = "Hi",
    resume: Any = None,
    on_part: Callable[[tuple[Any, ...]], None] | None = None,
    history: Sequence[BaseMessage] = (),
    delay: float = 0,
) -> _Run:
    run = _Run()
    graph_input = (
        resume
        if resume is not None
        else {"messages": [*history, HumanMessage(text, id=f"user-{uuid4()}")]}
    )
    options = UiPathStreamOptions(resume=True) if resume is not None else None
    try:
        async for event in runtime.stream(graph_input, options=options):
            if isinstance(event, UiPathRuntimeResult):
                run.result = event
            elif isinstance(event, UiPathRuntimeMessageEvent):
                run.payloads.append(event.payload)
                for part in _describe(event.payload):
                    run.chat.append(part)
                    if on_part:
                        on_part(part)
            await asyncio.sleep(delay)
    except Exception as e:
        run.error = e
    return run


def _assert_blocked(run: _Run) -> None:
    assert isinstance(run.error, AgentRuntimeError), run.error
    assert run.error.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )


def _assert_unchecked(run: _Run) -> None:
    assert isinstance(run.error, AgentRuntimeError), run.error
    assert run.error.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )


def _service_error() -> UiPathAPIError:
    return UiPathAPIError.from_response(
        httpx.Response(
            500,
            request=httpx.Request("POST", f"http://guardrails/{SECRET}"),
            json={"message": f"failed on {SECRET}"},
        )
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
    ("scope", "side", "outcome"),
    [
        ("Agent", "input", "reverted"),
        ("Llm", "input", "reverted"),
        ("Llm", "output", "kept"),
        ("Agent", "output", "kept"),
    ],
)
async def test_a_check_that_could_not_be_done_follows_the_side_it_checks(
    monkeypatch: pytest.MonkeyPatch, scope: str, side: str, outcome: str
) -> None:
    failed = GuardrailValidationResult(
        result=GuardrailValidationResultType.VALIDATION_FAILED,
        reason="service is down",
        error_type="provider_error",
    )
    checked = "Hi" if side == "input" else "Hello"
    _serve(monkeypatch, lambda name, text: checked in text, failed)
    graph = _graph(_Model(replies=[_answer("Hello")]), guardrails=[_guardrail(scope)])

    run = await _stream(_runtime(graph, ChatHoldBack.EXCHANGE))

    _assert_unchecked(run)
    assert run.outcome == outcome
    assert bool(run.chat) == (outcome == "kept")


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
    ("verdict", "note"),
    [
        (
            GuardrailValidationResult(
                result=GuardrailValidationResultType.VALIDATION_FAILED,
                reason=f"Service failed on {SECRET}",
                error_type="provider_error",
            ),
            "Send Email blocked: an input guardrail could not be checked",
        ),
        (
            GuardrailValidationResult(
                result=GuardrailValidationResultType.FEATURE_DISABLED,
                reason="off",
            ),
            "Send Email blocked: an input guardrail could not be checked",
        ),
    ],
    ids=["failed-closed", "feature-disabled"],
)
async def test_a_tool_check_that_could_not_be_done(
    monkeypatch: pytest.MonkeyPatch,
    verdict: GuardrailValidationResult,
    note: str,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text, verdict)
    graph = _graph(
        _lookup_then_send(),
        [_tool("Look_Up"), _tool("Send_Email")],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    assert run.outcome == "kept"
    assert run.note() == note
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
async def test_a_policy_block_of_a_logging_guardrails_own_check_ends_the_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rejected = httpx.Response(
        400,
        request=httpx.Request("POST", "http://guardrails"),
        json={"errorCode": 3040, "message": "Blocked by the policy"},
        headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
    )
    error = httpx.HTTPStatusError("400", request=rejected.request, response=rejected)
    blocked = EnrichedException(error)
    blocked.__cause__ = error
    _serve(monkeypatch, lambda name, text: True, blocked)

    run = await _stream(_runtime(_logged_run("Agent")))

    _assert_blocked(run)
    assert run.outcome == "reverted"


@pytest.mark.asyncio
async def test_without_chat_guardrails_a_logging_guardrails_failed_check_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: True, _service_error())

    run = await _stream(_runtime(_logged_run("Agent", False), None))

    assert run.error is not None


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
async def test_a_tool_the_guardrail_did_not_block_still_goes_back_to_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(to: str = "") -> str:
        raise RuntimeError("upstream 503")

    graph = _graph(
        _Model(replies=[_answer("", ("Look_Up", {}, "c1")), _answer("Sorry.")]),
        [_tool("Look_Up", broken)],
    )

    run = await _stream(_runtime(graph))

    assert run.error is None
    assert run.of("result") == [("result", "c1", "upstream 503", True)]
    run.assert_closed()


@pytest.mark.asyncio
async def test_a_block_after_a_failed_tool_keeps_the_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(to: str = "") -> str:
        raise RuntimeError("upstream 503")

    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _lookup_then_send(),
        [_tool("Look_Up", broken), _tool("Send_Email")],
        [_guardrail("Tool", tools=["Send_Email"])],
    )

    run = await _stream(_runtime(graph))

    assert run.outcome == "kept"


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

    run = await _stream(_runtime(graph, ChatHoldBack.EXCHANGE))

    _assert_blocked(run)
    assert run.note() == "Response blocked by an output guardrail: PII (email)"
    run.assert_never_sent("All set.")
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
    from uipath.core.guardrails.guardrails import FieldReference, FieldSource

    from uipath_langchain.agent.guardrails.actions import FilterAction

    _serve(monkeypatch, lambda name, text: SECRET in text)
    guardrail, _ = _guardrail("Tool", tools=["Send_Email"])
    graph = _graph(
        _Model(
            replies=[
                _answer("", ("Send_Email", {"to": "c", "cc": SECRET}, "c1")),
                _answer("Sent."),
            ]
        ),
        [_tool("Send_Email")],
        [
            (
                guardrail,
                FilterAction(
                    fields=[FieldReference(path="cc", source=FieldSource.INPUT)]
                ),
            )
        ],
    )

    run = await _stream(_runtime(graph))

    assert run.of("card") == [("card", "c1", {"to": "c"})]
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_without_chat_guardrails_the_card_comes_with_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[str] = []

    async def look_up(to: str = "") -> str:
        started.append("tool")
        return "done"

    order: list[str] = []
    graph = _graph(
        _Model(
            replies=[
                _answer("Looking.", ("Look_Up", {"to": "c"}, "c1"), message_id="m1"),
                _answer("Ok", message_id="m2"),
            ]
        ),
        [_tool("Look_Up", look_up)],
        conversational_guardrails=False,
    )

    run = await _stream(
        _runtime(graph, None), on_part=lambda part: order.append(part[0])
    )

    assert run.chat == [
        ("start", "m1"),
        ("text", "m1", "Looking."),
        ("text_end", "m1"),
        ("card", "c1", {"to": "c"}),
        ("executing", "c1"),
        ("result", "c1", "done", False),
        ("end", "m1"),
        ("start", "m2"),
        ("text", "m2", "Ok"),
        ("text_end", "m2"),
        ("end", "m2"),
    ]


@pytest.mark.asyncio
async def test_without_chat_guardrails_a_blocked_tool_goes_back_to_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    graph = _graph(
        _Model(
            replies=[
                _answer("", ("Send_Email", {"to": SECRET}, "c1")),
                _answer("I could not."),
            ]
        ),
        [_tool("Send_Email")],
        [_guardrail("Tool", tools=["Send_Email"])],
        conversational_guardrails=False,
    )

    run = await _stream(_runtime(graph, None))

    assert run.error is None
    assert [part[0] for part in run.chat][:4] == [
        "start",
        "text_end",
        "card",
        "executing",
    ]
    assert run.of("result")[0][3] is True


# Confirmation: the run pauses and is streamed again, maybe by another process.


def _confirmed_run(
    model: _Model,
    guardrails: list[Any],
    tools: list[Any] | None = None,
    run: Callable[..., Any] | None = None,
    conversational_guardrails: bool = True,
) -> tuple[Any, _Storage]:
    metadata: dict[str, Any] = {REQUIRE_CONVERSATIONAL_CONFIRMATION: True}
    confirmed = _tool("Send_Email", run, **metadata)
    graph = _graph(
        model,
        [*(tools or []), confirmed],
        guardrails,
        conversational_guardrails=conversational_guardrails,
    )
    return graph, _Storage()


def _approval(
    run: _Run, approved: bool = True, edited: dict[str, Any] | None = None
) -> dict[str, Any]:
    assert run.result is not None
    assert run.result.status == UiPathRuntimeStatus.SUSPENDED, run.error
    assert isinstance(run.result.output, dict)
    answer = {"approved": approved, "input": edited}
    return {key: answer for key in run.result.output}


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


def _sent_emails() -> tuple[list[dict[str, Any]], Callable[..., Any]]:
    sent: list[dict[str, Any]] = []

    async def send(to: str = "", cc: str | None = None) -> str:
        sent.append({"to": to, "cc": cc})
        return "sent"

    return sent, send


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


@pytest.mark.asyncio
@pytest.mark.parametrize("edited", [None, {"to": "d"}], ids=["as-is", "edited"])
async def test_a_confirmed_call_that_passes_runs_once_with_what_was_confirmed(
    monkeypatch: pytest.MonkeyPatch, edited: dict[str, Any] | None
) -> None:
    service = _serve(monkeypatch)
    sent, send = _sent_emails()
    model = _Model(
        replies=[
            _answer("Sending.", ("Send_Email", {"to": "c"}, "c1"), message_id="m1"),
            _answer("Sent.", message_id="m2"),
        ]
    )
    graph, storage = _confirmed_run(
        model, [_guardrail("Tool", tools=["Send_Email"])], run=send
    )
    paused = await _stream(_runtime(graph, ChatHoldBack.EXCHANGE, storage))
    assert len(service.calls) == 1

    resumed = await _stream(
        _runtime(graph, ChatHoldBack.EXCHANGE, storage),
        resume=_approval(paused, edited=edited),
    )

    assert resumed.error is None
    assert sent == [{"to": (edited or {"to": "c"})["to"], "cc": None}]
    # The input is checked again only if it was edited; then comes the output.
    inputs = [text for _, text in service.calls[1:-1]]
    assert [json.loads(text) for text in inputs] == ([edited] if edited else [])
    result = resumed.of("result")[0][2]
    if edited:
        assert result["meta"]["executed_args"] == edited
    else:
        assert result == "sent"
    assert resumed.texts() == {"m1": "Sending.", "m2": "Sent."}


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
    paused = await _stream(_runtime(graph, storage=storage))

    resumed = await _stream(
        _runtime(graph, storage=storage),
        resume=_approval(paused, edited={"to": "d", "cc": SECRET}),
    )

    assert resumed.error is None
    assert sent == [{"to": "d", "cc": None}]
    assert resumed.of("result")[0][2]["meta"]["executed_args"] == {"to": "d"}
    resumed.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_each_confirmed_call_of_a_tool_is_asked_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    sent, send = _sent_emails()
    model = _Model(
        replies=[
            _answer(
                "",
                ("Send_Email", {"to": "a"}, "c1"),
                ("Send_Email", {"to": "b"}, "c2"),
            ),
            _answer("Sent."),
        ]
    )
    graph, storage = _confirmed_run(
        model, [_guardrail("Tool", tools=["Send_Email"])], run=send
    )
    first = await _stream(_runtime(graph, storage=storage))
    second = await _stream(
        _runtime(graph, storage=storage), resume=_approval(first, edited={"to": "d"})
    )
    assert second.of("card") == [("card", "c2", {"to": "b"})]

    last = await _stream(
        _runtime(graph, storage=storage), resume=_approval(second, approved=False)
    )

    assert last.error is None
    assert [email["to"] for email in sent] == ["d"]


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
    paused = await _stream(_runtime(graph, None, storage))

    resumed = await _stream(
        _runtime(graph, None, storage), resume=_approval(paused, edited={"to": "d"})
    )

    assert resumed.error is None
    assert [email["to"] for email in sent] == ["d"]
    assert len(service.calls) == 2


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
async def test_a_failed_tool_whose_result_was_not_checked_stays_failed(
    monkeypatch: pytest.MonkeyPatch,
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

    run = await _stream(_runtime(graph, hold_results=True))

    assert run.of("result") == [("result", "c1", UNCHECKED_RESULT, True)]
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


# Messages that never got an answer, as the user stopped the run or it failed.


def _user_texts(model: _Model) -> list[Any]:
    return [m.content for m in model.seen[-1] if isinstance(m, HumanMessage)]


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
        _runtime(graph, ChatHoldBack.EXCHANGE),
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
async def test_without_chat_guardrails_unanswered_messages_are_not_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _serve(monkeypatch)
    model = _Model(replies=[_answer("Hello")])
    graph = _graph(
        model, guardrails=[_guardrail("Agent")], conversational_guardrails=False
    )

    await _stream(
        _runtime(graph, None), "Hi", history=[HumanMessage("Stopped", id="u1")]
    )

    assert _user_texts(model) == ["Stopped", "Hi"]
    assert "Stopped" not in [text for _, text in service.calls]
