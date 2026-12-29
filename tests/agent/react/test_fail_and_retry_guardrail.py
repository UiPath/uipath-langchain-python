"""Fail & retry guardrails on tools, run through the compiled agent graph."""

from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from uipath.core.guardrails import (
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails import BuiltInValidatorGuardrail

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.guardrails.actions import (
    BlockAction,
    FailAndRetryAction,
    GuardrailAction,
)
from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.guardrails.guardrails_subgraph import (
    create_tools_guardrails_subgraph,
)
from uipath_langchain.agent.react.types import AgentGraphConfig
from uipath_langchain.agent.tools.tool_node import create_tool_node

SECRET = "jane@example.com"
TOLD = "Send Email blocked by an input guardrail: PII (email)"

PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED,
    reason=f"PII detected: Email: {SECRET} (total: 1 detections)",
)
UNCHECKED = FAILED.model_copy(
    update={"error_type": GuardrailValidationErrorType.PROVIDER_ERROR}
)


class _Model(BaseChatModel):
    replies: list[AIMessage]
    seen: list[list[Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


class _ChatOutput(BaseModel):
    uipath__agent_response_messages: list[Any] = Field(default_factory=list)


class _Tools:
    """An email tool, a lookup, and one that waits for a person."""

    def __init__(self, sent: str = "sent") -> None:
        self.ran: list[str] = []

        def send_email(body: str) -> str:
            self.ran.append(f"email {body}")
            if body == "crash":
                raise ValueError("the mail server is down")
            return sent

        def lookup(body: str) -> str:
            self.ran.append(f"lookup {body}")
            return "found"

        self.all: list[BaseTool] = [
            StructuredTool.from_function(
                send_email, name="Send_Email", description="."
            ),
            StructuredTool.from_function(lookup, name="Lookup", description="."),
            StructuredTool.from_function(
                lambda body: interrupt(body), name="Ask", description="."
            ),
        ]


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    verdict: GuardrailValidationResult | Exception = FAILED,
    fails: Callable[[str], bool] = lambda text: SECRET in text,
) -> None:
    class Service:
        def evaluate_guardrail(self, text: str, guardrail: Any, **kwargs: Any) -> Any:
            if not fails(text):
                return PASSED
            if isinstance(verdict, Exception):
                raise verdict
            return verdict

        @property
        def guardrails(self) -> "Service":
            return self

    monkeypatch.setattr(
        "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath", Service
    )


def _pii(*tools: str) -> BuiltInValidatorGuardrail:
    return BuiltInValidatorGuardrail.model_validate(
        {
            "$guardrailType": "builtInValidator",
            "id": "pii",
            "name": "No PII",
            "description": "",
            "enabledForEvals": True,
            "selector": {"scopes": ["Tool"], "matchNames": list(tools)},
            "validatorType": "pii_detection",
            "validatorParameters": [
                {"$parameterType": "enum-list", "id": "entities", "value": ["Email"]}
            ],
        }
    )


def _calls(*calls: tuple[str, str]) -> AIMessage:
    _calls.count = getattr(_calls, "count", 0) + 1  # type: ignore[attr-defined]
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": {"body": body},
                "id": f"{_calls.count}-{i}",  # type: ignore[attr-defined]
            }
            for i, (name, body) in enumerate(calls)
        ],
    )


BAD = ("Send_Email", f"mail {SECRET}")
GOOD = ("Send_Email", "hello")


def _graph(
    tools: _Tools,
    *replies: AIMessage,
    action: GuardrailAction | None = None,
    guarded: tuple[str, ...] = ("Send_Email",),
    chat: bool = False,
    checkpointer: Any = None,
) -> tuple[Any, _Model]:
    done = (
        AIMessage(content="Done")
        if chat
        else AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "end_execution",
                    "args": {"success": True, "message": "ok"},
                    "id": "end",
                }
            ],
        )
    )
    model = _Model(replies=[*replies, done])
    graph: Any = create_agent(
        model,
        tools.all,
        [SystemMessage("s"), HumanMessage("hi")] if not chat else [SystemMessage("s")],
        output_schema=_ChatOutput if chat else None,
        config=AgentGraphConfig(is_conversational=chat),
        guardrails=[(_pii(*guarded), action or FailAndRetryAction(3))],
    )
    return graph.compile(checkpointer=checkpointer), model


def _input(chat: bool = False) -> dict[str, Any]:
    return {"messages": [HumanMessage("hi")]} if chat else {}


def _told(model: _Model) -> list[Any]:
    """The tool results the model saw in its last call."""
    return [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)]


def _is_violation(error: AgentRuntimeError) -> bool:
    return error.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )


@pytest.mark.parametrize("chat", [False, True])
async def test_a_blocked_input_goes_back_to_the_model_and_a_retry_works(
    monkeypatch: pytest.MonkeyPatch, chat: bool
) -> None:
    _serve(monkeypatch)
    tools = _Tools()
    graph, model = _graph(tools, _calls(BAD), _calls(GOOD), chat=chat)

    await graph.ainvoke(_input(chat))

    assert tools.ran == ["email hello"]
    assert _told(model) == [TOLD, "sent"]
    failed = next(m for m in model.seen[-1] if isinstance(m, ToolMessage))
    assert failed.status == "error"


async def test_the_last_failed_attempt_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    tools = _Tools()
    graph, model = _graph(tools, _calls(BAD), _calls(BAD), _calls(BAD))

    with pytest.raises(AgentRuntimeError) as raised:
        await graph.ainvoke(_input())

    assert _is_violation(raised.value)
    assert raised.value.error_info.detail == (
        "Execution was blocked by guardrail [No PII], with reason: "
        "3 failed attempts to call Send Email"
    )
    assert tools.ran == []
    assert _told(model) == [TOLD, TOLD]


async def test_blocked_calls_in_one_answer_are_one_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    tools = _Tools()
    graph, model = _graph(
        tools,
        _calls(BAD, BAD, BAD, ("Lookup", "x")),
        _calls(GOOD),
        action=FailAndRetryAction(2),
    )

    await graph.ainvoke(_input())

    # The other tool in the answer still runs.
    assert tools.ran == ["lookup x", "email hello"]
    assert _told(model) == [TOLD, TOLD, TOLD, "found", "sent"]


async def test_attempts_are_counted_for_each_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    graph, model = _graph(
        _Tools(),
        _calls(BAD),
        _calls(("Lookup", SECRET)),
        action=FailAndRetryAction(2),
        guarded=("Send_Email", "Lookup"),
    )

    await graph.ainvoke(_input())

    assert _told(model) == [
        TOLD,
        "Lookup blocked by an input guardrail: PII (email)",
    ]


async def test_a_successful_call_starts_counting_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    graph, model = _graph(
        _Tools(), _calls(BAD), _calls(GOOD), _calls(BAD), action=FailAndRetryAction(2)
    )

    await graph.ainvoke(_input())

    assert _told(model) == [TOLD, "sent", TOLD]


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param([[BAD], [("Lookup", "x")], [BAD]], id="another tool worked"),
        pytest.param([[GOOD, BAD], [BAD, GOOD]], id="one of two calls was blocked"),
    ],
)
async def test_the_count_goes_on(
    monkeypatch: pytest.MonkeyPatch, answers: list[list[tuple[str, str]]]
) -> None:
    _serve(monkeypatch)
    graph, _ = _graph(
        _Tools(),
        *[_calls(*answer) for answer in answers],
        action=FailAndRetryAction(2),
    )

    with pytest.raises(AgentRuntimeError) as raised:
        await graph.ainvoke(_input())

    assert _is_violation(raised.value)


async def test_the_count_goes_on_when_the_tool_itself_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    graph, model = _graph(
        _Tools(),
        _calls(BAD),
        _calls(("Send_Email", "crash")),
        _calls(BAD),
        action=FailAndRetryAction(2),
        chat=True,
    )

    await graph.ainvoke(_input(chat=True))

    assert "2 failed attempts to call Send Email" in _told(model)[-1]


async def test_attempts_survive_a_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch)
    memory = InMemorySaver()
    config = {"configurable": {"thread_id": "t"}}
    before, _ = _graph(_Tools(), _calls(BAD), _calls(("Ask", "?")), checkpointer=memory)
    await before.ainvoke(_input(), config)

    after, _ = _graph(_Tools(), _calls(BAD), _calls(BAD), checkpointer=memory)
    with pytest.raises(AgentRuntimeError) as raised:
        await after.ainvoke(Command(resume="go on"), config)

    assert _is_violation(raised.value)


async def test_a_new_chat_message_starts_counting_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    memory = InMemorySaver()
    config = {"configurable": {"thread_id": "t"}}
    for _ in range(2):
        graph, model = _graph(
            _Tools(),
            _calls(BAD),
            action=FailAndRetryAction(2),
            chat=True,
            checkpointer=memory,
        )
        await graph.ainvoke(_input(chat=True), config)

    assert _told(model) == [TOLD, TOLD]


async def test_a_blocked_output_ends_the_run_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    tools = _Tools(sent=f"sent to {SECRET}")
    graph, _ = _graph(tools, _calls(GOOD), _calls(GOOD))

    with pytest.raises(AgentRuntimeError) as raised:
        await graph.ainvoke(_input())

    assert _is_violation(raised.value)
    assert raised.value.error_info.detail == (
        "Execution was blocked by guardrail [No PII], with reason: "
        "the output of Send Email was blocked"
    )
    assert tools.ran == ["email hello"]


@pytest.mark.parametrize("verdict", [UNCHECKED, RuntimeError(f"503 for {SECRET}")])
async def test_a_check_that_could_not_be_done_is_an_attempt(
    monkeypatch: pytest.MonkeyPatch, verdict: GuardrailValidationResult | Exception
) -> None:
    _serve(monkeypatch, verdict)
    tools = _Tools()
    graph, model = _graph(tools, _calls(BAD), _calls(BAD), action=FailAndRetryAction(2))

    with pytest.raises(AgentRuntimeError) as raised:
        await graph.ainvoke(_input())

    assert _is_violation(raised.value)
    assert SECRET not in str(raised.value)
    assert tools.ran == []
    assert _told(model) == [
        "Send Email blocked: an input guardrail could not be checked"
    ]


async def test_a_guardrail_that_is_not_available_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(
        monkeypatch,
        GuardrailValidationResult(
            result=GuardrailValidationResultType.FEATURE_DISABLED, reason="disabled"
        ),
    )
    graph, model = _graph(_Tools(), _calls(BAD))

    with pytest.raises(AgentRuntimeError, match="disabled"):
        await graph.ainvoke(_input())

    assert len(model.seen) == 1


async def test_the_model_is_told_the_tools_display_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    graph, model = _graph(
        _Tools(),
        _calls(BAD),
        action=FailAndRetryAction(3, {"Send_Email": "Outlook: send_mail"}),
    )

    await graph.ainvoke(_input())

    assert _told(model) == [
        "Outlook: send_mail blocked by an input guardrail: PII (email)"
    ]


async def test_block_still_ends_an_autonomous_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    graph, model = _graph(_Tools(), _calls(BAD), action=BlockAction("no"))

    with pytest.raises(AgentRuntimeError) as raised:
        await graph.ainvoke(_input())

    assert _is_violation(raised.value)
    assert len(model.seen) == 1


def test_only_tools_with_the_action_get_their_errors_caught() -> None:
    nodes = create_tools_guardrails_subgraph(
        create_tool_node(_Tools().all),
        [
            (_pii("Send_Email"), BlockAction("no")),
            (_pii("Lookup"), FailAndRetryAction(3)),
        ],
    )

    assert isinstance(nodes["Send_Email"], CompiledStateGraph)
    assert not isinstance(nodes["Lookup"], CompiledStateGraph)
