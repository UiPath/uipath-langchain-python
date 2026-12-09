"""LLM checks read the model's new input and its answer, tool calls included."""

import json
from collections.abc import Iterator, Sequence
from typing import Any
from unittest.mock import patch

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from uipath.core.guardrails import (
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails.decorators import BlockAction, LogAction

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.guardrails import GuardrailExecutionStage
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import UiPathPIIDetectionMiddleware, _base
from uipath_langchain.guardrails.middlewares._verdicts import _acting_on
from uipath_langchain.guardrails.models import GuardrailAction, PIIDetectionEntity

_EMAIL = "jane.doe@example.com"
_PRE = GuardrailExecutionStage.PRE
_POST = GuardrailExecutionStage.POST


class _Model(GenericFakeChatModel):
    """Answers from a script and records what each call receives."""

    seen: list[str] = []
    inputs: list[list[str]] = []

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_Model":
        return self

    def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        self.seen.append(str(messages[-1].content))
        self.inputs.append([str(m.content) for m in messages])
        return super()._generate(messages, *args, **kwargs)


class _Redact(GuardrailAction):
    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        return str(data).replace(_EMAIL, "[email]")


class _Rewrite(GuardrailAction):
    """Replaces the whole checked text, so the edit can't be mapped back."""

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        return "[redacted]"


def _ended_run(error: AgentRuntimeError) -> bool:
    return error.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    ) and "doesn't map back" in str(error.error_info.detail)


@tool
def lookup(query: str) -> str:
    """Look someone up."""
    return f"{query} is {_EMAIL}" if query != "John" else "john.roe@example.com"


def _call(query: str, call_id: str = "c1") -> dict[str, Any]:
    return {"name": "lookup", "args": {"query": query}, "id": call_id}


def _model(*answers: AIMessage) -> _Model:
    return _Model(messages=iter([*answers, AIMessage("done")]), seen=[], inputs=[])


def _middleware(
    stage: GuardrailExecutionStage, action: GuardrailAction
) -> UiPathPIIDetectionMiddleware:
    return UiPathPIIDetectionMiddleware(
        scopes=[GuardrailScope.LLM],
        action=action,
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        stage=stage,
    )


def _pii(stage: GuardrailExecutionStage, action: GuardrailAction) -> list[Any]:
    return list(_middleware(stage, action))


_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason="email"
).model_dump(mode="json")


@pytest.fixture
def checked() -> Iterator[list[str]]:
    """The payload of every evaluation; an email in it fails the check."""
    payloads: list[str] = []

    def evaluate(self: Any, data: Any, *args: Any, **kwargs: Any) -> Any:
        payloads.append(data)
        failed = _EMAIL in str(data)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="email" if failed else "",
        )

    with patch.object(
        _base.BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    ):
        yield payloads


async def _run(model: _Model, middleware: list[Any]) -> dict[str, Any]:
    agent = create_agent(model, tools=[lookup], middleware=middleware)
    return await agent.ainvoke({"messages": [HumanMessage("find Jane")]})


class TestOutput:
    async def test_an_answer_that_only_calls_tools_is_checked_as_their_arguments(
        self, checked: list[str]
    ) -> None:
        await _run(
            _model(AIMessage("", tool_calls=[_call(_EMAIL)])), _pii(_POST, LogAction())
        )

        assert checked == [json.dumps([{"query": _EMAIL}]), "done"]

    async def test_the_answers_text_is_checked_first(self, checked: list[str]) -> None:
        await _run(
            _model(AIMessage("Looking her up.", tool_calls=[_call("Jane")])),
            _pii(_POST, LogAction()),
        )

        assert checked[0] == 'Looking her up.\n[{"query": "Jane"}]'

    async def test_a_block_on_the_arguments_stops_the_tool(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call(_EMAIL)]))

        with pytest.raises(AgentRuntimeError):
            await _run(model, _pii(_POST, BlockAction()))

        assert model.seen == ["find Jane"]  # the model was never called again

    async def test_an_edit_of_the_arguments_reaches_the_tool(
        self, checked: list[str]
    ) -> None:
        result = await _run(
            _model(AIMessage("", tool_calls=[_call(_EMAIL)])), _pii(_POST, _Redact())
        )

        call = next(m for m in result["messages"] if getattr(m, "tool_calls", None))
        assert call.tool_calls[0]["args"] == {"query": "[email]"}
        assert result["messages"][2].content == f"[email] is {_EMAIL}"

    async def test_an_edit_of_the_text_and_the_arguments_is_applied_to_both(
        self, checked: list[str]
    ) -> None:
        result = await _run(
            _model(AIMessage(f"Mailing {_EMAIL}.", tool_calls=[_call(_EMAIL)])),
            _pii(_POST, _Redact()),
        )

        call = result["messages"][1]
        assert call.text == "Mailing [email]."
        assert call.tool_calls[0]["args"] == {"query": "[email]"}

    async def test_an_edit_that_breaks_the_arguments_ends_the_run(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call(_EMAIL)]))

        with pytest.raises(AgentRuntimeError) as raised:
            await _run(model, _pii(_POST, _Rewrite()))

        assert _ended_run(raised.value)
        assert model.seen == ["find Jane"]


class TestInput:
    async def test_after_a_tool_call_only_its_result_is_read(
        self, checked: list[str]
    ) -> None:
        await _run(
            _model(AIMessage("", tool_calls=[_call("Jane")])), _pii(_PRE, LogAction())
        )

        assert checked == ["find Jane", f"Jane is {_EMAIL}"]

    async def test_parallel_results_are_read_together(self, checked: list[str]) -> None:
        await _run(
            _model(AIMessage("", tool_calls=[_call("Jane"), _call("John", "c2")])),
            _pii(_PRE, LogAction()),
        )

        assert checked == ["find Jane", f"Jane is {_EMAIL}\njohn.roe@example.com"]

    async def test_a_block_on_a_tool_result_stops_the_next_model_call(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane")]))

        with pytest.raises(AgentRuntimeError):
            await _run(model, _pii(_PRE, BlockAction()))

        assert model.seen == ["find Jane"]

    async def test_an_edit_of_the_one_new_result_is_what_the_model_reads(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane")]))

        await _run(model, _pii(_PRE, _Redact()))

        assert model.seen == ["find Jane", "Jane is [email]"]

    async def test_an_edit_across_several_new_results_is_written_to_each(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane"), _call("John", "c2")]))

        await _run(model, _pii(_PRE, _Redact()))

        assert model.inputs[1][-2:] == ["Jane is [email]", "john.roe@example.com"]

    async def test_an_edit_that_changes_the_line_count_ends_the_run(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane"), _call("John", "c2")]))

        with pytest.raises(AgentRuntimeError) as raised:
            await _run(model, _pii(_PRE, _Rewrite()))

        assert _ended_run(raised.value)
        assert model.seen == ["find Jane"]


class TestSavedVerdicts:
    def test_an_answer_whose_arguments_changed_is_checked_again(
        self, checked: list[str]
    ) -> None:
        middleware = _middleware(_POST, BlockAction())
        answer = AIMessage("", tool_calls=[_call("Jane")], id="a1")
        saved = {"result": _FAILED, "payload": json.dumps([{"query": _EMAIL}])}

        assert middleware._violation_now(saved, answer, {"messages": [answer]}) is None
        assert checked == ['[{"query": "Jane"}]']

    def test_an_unchanged_answer_keeps_its_verdict(self, checked: list[str]) -> None:
        middleware = _middleware(_POST, BlockAction())
        answer = AIMessage("", tool_calls=[_call(_EMAIL)], id="a1")
        saved = {"result": _FAILED, "payload": json.dumps([{"query": _EMAIL}])}

        assert middleware._violation_now(saved, answer, {"messages": [answer]}) is saved
        assert checked == []

    def test_an_edit_on_a_verdict_saved_for_other_text_ends_the_run(self) -> None:
        middleware = _middleware(_PRE, _Redact())
        messages: list[BaseMessage] = [HumanMessage(f"mail {_EMAIL}")]

        with _acting_on({"result": _FAILED, "payload": "an earlier input"}):
            with pytest.raises(AgentRuntimeError) as raised:
                middleware._check_messages(
                    messages, scope=GuardrailScope.LLM, stage=_PRE
                )

        assert _ended_run(raised.value)
        assert messages[0].content == f"mail {_EMAIL}"

    def test_an_edit_on_the_verdict_for_this_text_is_applied(self) -> None:
        middleware = _middleware(_PRE, _Redact())
        messages: list[BaseMessage] = [HumanMessage(f"mail {_EMAIL}")]

        with _acting_on({"result": _FAILED, "payload": f"mail {_EMAIL}"}):
            middleware._check_messages(messages, scope=GuardrailScope.LLM, stage=_PRE)

        assert messages[0].content == "mail [email]"
