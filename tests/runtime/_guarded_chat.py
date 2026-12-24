"""Fakes for a guarded chat run: only the model and the guardrails service."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any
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
)
from langchain_core.messages.content import create_tool_call
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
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
)
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.types import AgentGraphConfig
from uipath_langchain.chat.hitl import (
    REQUIRE_CONVERSATIONAL_CONFIRMATION,
)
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
    inputs: dict[str, Any] | None = None,
) -> _Run:
    run = _Run()
    graph_input = (
        resume
        if resume is not None
        else {
            "messages": [*history, HumanMessage(text, id=f"user-{uuid4()}")],
            **(inputs or {}),
        }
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


def _service_error() -> UiPathAPIError:
    return UiPathAPIError.from_response(
        httpx.Response(
            500,
            request=httpx.Request("POST", f"http://guardrails/{SECRET}"),
            json={"message": f"failed on {SECRET}"},
        )
    )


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


def _sent_emails() -> tuple[list[dict[str, Any]], Callable[..., Any]]:
    sent: list[dict[str, Any]] = []

    async def send(to: str = "", cc: str | None = None) -> str:
        sent.append({"to": to, "cc": cc})
        return "sent"

    return sent, send
