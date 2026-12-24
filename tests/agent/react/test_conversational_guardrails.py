"""A conversational agent's guardrails, run through the compiled graph.

With ``conversational_guardrails`` on, agent-scope checks read the exchange: the
user's latest message in, and the reply the user sees out. Only a guardrail's
block, or a check it could not do, ends the run from inside a tool.
"""

from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.content import create_tool_call
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import BuiltInValidatorGuardrail
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils._attachments import render_attachments_block
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.guardrails.actions import (
    BlockAction,
    GuardrailAction,
    LogAction,
)
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.types import AgentGraphConfig

_OLD_FILE = {
    "id": "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60",
    "full_name": "old.pdf",
    "mime_type": "application/pdf",
}
_NEW_FILE = {
    "id": "5d1e2f3a-4b5c-4d6e-8f70-819a2b3c4d5e",
    "full_name": "new.pdf",
    "mime_type": "application/pdf",
}
_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason="found an email"
)


class _Output(BaseModel):
    uipath__agent_response_messages: list[Any] = Field(default_factory=list)


class _StubChatAnthropic(ChatAnthropic):
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


class _Service:
    """The guardrails service: answers each check in turn and records it."""

    def __init__(self, *results: GuardrailValidationResult) -> None:
        self._results = list(results)
        self.calls: list[tuple[str, list[Any] | None]] = []
        self.guardrails = self

    def evaluate_guardrail(self, text: str, guardrail: Any, **kwargs: Any) -> Any:
        self.calls.append((text, kwargs.get("attachments")))
        return self._results[min(len(self.calls), len(self._results)) - 1]


def _service(
    monkeypatch: pytest.MonkeyPatch, *results: GuardrailValidationResult
) -> _Service:
    service = _Service(*(results or (_PASSED,)))
    monkeypatch.setattr(
        "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath", lambda: service
    )
    return service


def _model(*replies: AIMessage) -> Any:
    model: Any = _StubChatAnthropic.model_construct(model="claude-opus-5-5")
    model.model_details = {}
    model.bind_tools = Mock(return_value=model)
    model.ainvoke = AsyncMock(side_effect=list(replies))
    return model


def _pii() -> BuiltInValidatorGuardrail:
    return BuiltInValidatorGuardrail.model_validate(
        {
            "$guardrailType": "builtInValidator",
            "id": "pii",
            "name": "PII",
            "description": "Personal data",
            "enabledForEvals": True,
            "selector": {"scopes": ["Agent"]},
            "validatorType": "pii_detection",
            "validatorParameters": [
                {"$parameterType": "enum-list", "id": "entities", "value": ["Email"]},
                {"$parameterType": "enum", "id": "detectionScope", "value": "Both"},
            ],
        }
    )


def _user(text: str, files: list[dict[str, Any]], message_id: str) -> HumanMessage:
    content: list[str | dict[str, Any]] = [{"type": "text", "text": text}]
    if files:
        content.append({"type": "text", "text": render_attachments_block(files)})
    return HumanMessage(
        content=content, additional_kwargs={"attachments": files}, id=message_id
    )


def _history() -> list[Any]:
    return [
        _user("Read my old notes", [_OLD_FILE], "u1"),
        AIMessage("They are about cats.", id="a1"),
        _user("And the new ones?", [_NEW_FILE], "u2"),
    ]


async def _run(
    model: Any,
    messages: list[Any],
    guardrails: list[Any] | None = None,
    tools: list[Any] | None = None,
    conversational_guardrails: bool = True,
) -> list[Any]:
    """Run one exchange; the conversation it leaves in the graph's state."""
    graph: Any = create_agent(
        model,
        tools or [],
        [SystemMessage("You help.")],
        output_schema=_Output,
        guardrails=guardrails,
        config=AgentGraphConfig(
            is_conversational=True,
            conversational_guardrails=conversational_guardrails,
        ),
    ).compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "t"}}
    await graph.ainvoke({"messages": messages}, config)
    return (await graph.aget_state(config)).values["messages"]


@pytest.mark.asyncio
async def test_an_input_check_reads_the_users_latest_message_and_its_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service(monkeypatch)

    messages = await _run(
        _model(AIMessage("They are about dogs.")),
        _history(),
        [(_pii(), BlockAction("no"))],
    )

    text, attachments = service.calls[0]
    assert text == "And the new ones?"
    assert [a.file_name for a in attachments or []] == ["new.pdf"]
    assert isinstance(messages[0], SystemMessage)
    assert [m.id for m in messages[1:4]] == ["u1", "a1", "u2"]


@pytest.mark.asyncio
async def test_an_output_check_reads_every_answer_of_the_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service(monkeypatch)
    lookup = StructuredTool.from_function(
        func=lambda query: "dogs", name="lookup", description="Looks up."
    )
    model = _model(
        AIMessage(
            "Let me look.",
            tool_calls=[create_tool_call(name="lookup", args={"query": "q"}, id="c1")],
        ),
        AIMessage("They are about dogs."),
    )

    await _run(model, _history(), [(_pii(), BlockAction("no"))], [lookup])

    assert [text for text, _ in service.calls] == [
        "And the new ones?",
        "Let me look.\nThey are about dogs.",
    ]


def _rejection(**response: Any) -> EnrichedException:
    request = httpx.Request("POST", "https://guardrails/validate")
    error = httpx.HTTPStatusError(
        "400",
        request=request,
        response=httpx.Response(400, request=request, **response),
    )
    rejection = EnrichedException(error)
    rejection.__cause__ = error
    return rejection


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [BlockAction("no"), LogAction("logged")])
@pytest.mark.parametrize("conversational_guardrails", [True, False])
async def test_a_policy_block_of_the_retry_without_files_ends_only_a_guarded_chat_as_a_block(
    monkeypatch: pytest.MonkeyPatch,
    conversational_guardrails: bool,
    action: GuardrailAction,
) -> None:
    policy_block = _rejection(headers={"X-UiPath-LlmGateway-ErrorCode": "3040"})
    service = _service(monkeypatch)

    def reject(text: str, guardrail: Any, *, attachments: Any = None, **_: Any) -> Any:
        service.calls.append((text, attachments))
        raise _rejection(text="bad files") if attachments else policy_block

    monkeypatch.setattr(service, "evaluate_guardrail", reject)

    with pytest.raises(Exception) as raised:
        await _run(
            _model(),
            [_user("Hi", [_NEW_FILE], "u1")],
            [(_pii(), action)],
            conversational_guardrails=conversational_guardrails,
        )

    assert [bool(files) for _, files in service.calls] == [True, False]
    if conversational_guardrails:
        assert isinstance(raised.value, AgentRuntimeError)
        assert raised.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
        )
    else:
        assert raised.value is policy_block


def _failing_tool(error: Exception) -> StructuredTool:
    async def fail(task: str) -> str:
        raise error

    return StructuredTool.from_function(coroutine=fail, name="act", description="x")


def _calls_the_tool() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[create_tool_call(name="act", args={"task": "x"}, id="c1")],
    )


def _runtime_error(
    code: AgentRuntimeErrorCode = AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=code,
        title="Ends the run",
        detail="Ends the run.",
        category=UiPathErrorCategory.USER,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
    ],
)
async def test_a_guardrail_error_in_a_tool_ends_the_run(
    code: AgentRuntimeErrorCode,
) -> None:
    error = _runtime_error(code)
    model = _model(_calls_the_tool(), AIMessage("done"))

    with pytest.raises(type(error)):
        await _run(model, [_user("Hi", [], "u1")], tools=[_failing_tool(error)])

    assert model.ainvoke.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "conversational_guardrails"),
    [
        (RuntimeError("upstream 503"), True),
        (
            _runtime_error(AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED),
            True,
        ),
        (
            AgentStartupError(
                code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
                title="Bad tool",
                detail="Bad tool.",
                category=UiPathErrorCategory.USER,
            ),
            True,
        ),
        (_runtime_error(), False),
    ],
    ids=["other-error", "escalation-tool-rejected", "startup", "guardrails-off"],
)
async def test_other_tool_errors_go_back_to_the_model(
    error: Exception, conversational_guardrails: bool
) -> None:
    model = _model(_calls_the_tool(), AIMessage("done"))

    await _run(
        model,
        [_user("Hi", [], "u1")],
        tools=[_failing_tool(error)],
        conversational_guardrails=conversational_guardrails,
    )

    message = model.ainvoke.await_args_list[1].args[0][-1]
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.content == str(error)
