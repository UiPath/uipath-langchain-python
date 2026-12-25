"""LLM checks read the model's new input and its answer, tool calls included."""

import json
from collections.abc import Iterator, Sequence
from datetime import date
from enum import Enum
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from httpx import HTTPStatusError, Request, Response
from langchain.agents import create_agent
from langchain.agents.middleware import InputAgentState
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel
from typing_extensions import TypedDict
from uipath.core.guardrails import (
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import DetectionScope
from uipath.platform.guardrails.decorators import BlockAction, LogAction

from tests.agent.attachments.fake_uploads import image_block, patch_uploads, png
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.messages.guardrail_payloads import (
    answer_payload,
    apply_answer_edit,
)
from uipath_langchain.guardrails import EscalateAction, GuardrailExecutionStage
from uipath_langchain.guardrails import escalate_action as escalate_module
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import UiPathPIIDetectionMiddleware, _base
from uipath_langchain.guardrails.middlewares._attachments import NO_TEXT_PLACEHOLDER
from uipath_langchain.guardrails.middlewares._verdicts import (
    _OUTPUT_ACTIONS_KEY,
    _acting_on,
)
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


def _redacted(data: Any) -> Any:
    if isinstance(data, dict):
        return {key: _redacted(value) for key, value in data.items()}
    if isinstance(data, str):
        return data.replace(_EMAIL, "[email]")
    return data


class _Redact(GuardrailAction):
    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        return _redacted(data)


class _Rewrite(GuardrailAction):
    """Replaces the whole checked text, so the edit can't be mapped back."""

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        return "[redacted]"


class _Returns(GuardrailAction):
    """Returns the given edit, whatever was checked."""

    def __init__(self, edit: Any) -> None:
        self.edit = edit

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        return self.edit


class _RedactInPlace(GuardrailAction):
    """Edits the payload object it gets in place and returns it."""

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        for key, value in data.items():
            data[key] = _redacted(value)
        return data


class _PausingReturns(_Returns):
    """Acts on the saved verdict, as an escalation does."""

    pauses_run = True


class end_execution(BaseModel):
    """The agent's final answer."""

    contact: str


class Priority(str, Enum):
    HIGH = "high"


class Ticket(TypedDict):
    """A ticket with values of richer types than JSON's."""

    contact: str
    priority: Priority
    due: date


class Holder(TypedDict):
    """A typed dict around the final answer."""

    item: end_execution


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

        assert checked == [json.dumps({"lookup": {"query": _EMAIL}}), "done"]

    async def test_the_answers_text_is_checked_first(self, checked: list[str]) -> None:
        await _run(
            _model(AIMessage("Looking her up.", tool_calls=[_call("Jane")])),
            _pii(_POST, LogAction()),
        )

        assert json.loads(checked[0]) == {
            "Answer": "Looking her up.",
            "lookup": {"query": "Jane"},
        }

    async def test_a_block_on_the_arguments_stops_the_tool(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call(_EMAIL)]))
        middleware = _pii(_POST, BlockAction())

        with pytest.raises(AgentRuntimeError):
            await _run(model, middleware)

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
        middleware = _pii(_POST, _Rewrite())

        with pytest.raises(AgentRuntimeError) as raised:
            await _run(model, middleware)

        assert _ended_run(raised.value)
        assert model.seen == ["find Jane"]


class TestInput:
    async def test_after_a_tool_call_only_its_result_is_read(
        self, checked: list[str]
    ) -> None:
        await _run(
            _model(AIMessage("", tool_calls=[_call("Jane")])), _pii(_PRE, LogAction())
        )

        assert checked == [
            json.dumps({"User prompt": "find Jane"}),
            json.dumps({"lookup": f"Jane is {_EMAIL}"}),
        ]

    async def test_parallel_results_are_one_node_each(self, checked: list[str]) -> None:
        await _run(
            _model(AIMessage("", tool_calls=[_call("Jane"), _call("John", "c2")])),
            _pii(_PRE, LogAction()),
        )

        assert json.loads(checked[1]) == {
            "lookup": f"Jane is {_EMAIL}",
            "lookup (2)": "john.roe@example.com",
        }

    async def test_a_block_on_a_tool_result_stops_the_next_model_call(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane")]))
        middleware = _pii(_PRE, BlockAction())

        with pytest.raises(AgentRuntimeError):
            await _run(model, middleware)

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

    async def test_an_edit_without_the_checked_nodes_ends_the_run(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane"), _call("John", "c2")]))
        middleware = _pii(_PRE, _Rewrite())

        with pytest.raises(AgentRuntimeError) as raised:
            await _run(model, middleware)

        assert _ended_run(raised.value)
        assert model.seen == ["find Jane"]


class TestSavedVerdicts:
    def test_an_answer_whose_arguments_changed_is_checked_again(
        self, checked: list[str]
    ) -> None:
        middleware = _middleware(_POST, BlockAction())
        answer = AIMessage("", tool_calls=[_call("Jane")], id="a1")
        saved = {"result": _FAILED, "payload": {"lookup": {"query": _EMAIL}}}

        assert middleware._violation_now(saved, answer, {"messages": [answer]}) is None
        assert checked == [json.dumps({"lookup": {"query": "Jane"}})]

    def test_an_unchanged_answer_keeps_its_verdict(self, checked: list[str]) -> None:
        middleware = _middleware(_POST, BlockAction())
        answer = AIMessage("", tool_calls=[_call(_EMAIL)], id="a1")
        saved = {"result": _FAILED, "payload": {"lookup": {"query": _EMAIL}}}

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

    def test_an_earlier_versions_verdict_approved_as_shown_changes_nothing(
        self,
    ) -> None:
        """Its review showed the message's text, and the approval returns it."""
        middleware = _middleware(_PRE, _Returns(f"mail {_EMAIL}"))
        messages: list[BaseMessage] = [HumanMessage(f"mail {_EMAIL}")]

        with _acting_on({"result": _FAILED}):
            middleware._check_messages(messages, scope=GuardrailScope.LLM, stage=_PRE)

        assert messages[0].content == f"mail {_EMAIL}"

    def test_an_edit_on_an_earlier_versions_verdict_ends_the_run(self) -> None:
        middleware = _middleware(_PRE, _Returns("mail [email]"))
        messages: list[BaseMessage] = [HumanMessage(f"mail {_EMAIL}")]

        with (
            _acting_on({"result": _FAILED}),
            pytest.raises(AgentRuntimeError) as raised,
        ):
            middleware._check_messages(messages, scope=GuardrailScope.LLM, stage=_PRE)

        assert _ended_run(raised.value)
        assert messages[0].content == f"mail {_EMAIL}"

    def test_an_edit_on_the_verdict_for_this_text_is_applied(self) -> None:
        middleware = _middleware(_PRE, _Redact())
        messages: list[BaseMessage] = [HumanMessage(f"mail {_EMAIL}")]

        with _acting_on(
            {"result": _FAILED, "payload": {"User prompt": f"mail {_EMAIL}"}}
        ):
            middleware._check_messages(messages, scope=GuardrailScope.LLM, stage=_PRE)

        assert messages[0].content == "mail [email]"


class TestEditsThatCannotBeWrittenBack:
    async def test_an_input_edit_without_the_checked_nodes_ends_the_run(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane")]))
        middleware = _pii(_PRE, _Returns({"query": "[email]"}))

        with pytest.raises(AgentRuntimeError) as raised:
            await _run(model, middleware)

        assert _ended_run(raised.value)
        assert model.seen == ["find Jane"]

    async def test_an_output_edit_that_is_not_text_ends_the_run(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call(_EMAIL)]))
        middleware = _pii(_POST, _Returns([{"query": "[email]"}]))

        with pytest.raises(AgentRuntimeError) as raised:
            await _run(model, middleware)

        assert _ended_run(raised.value)

    def test_an_edit_of_the_no_text_placeholder_ends_the_run(self) -> None:
        middleware = _middleware(_PRE, _Returns("[email]"))
        messages: list[BaseMessage] = [HumanMessage("")]
        attachments = [_attachment()]

        with patch.object(middleware, "_evaluated", return_value=_failed_result()):
            with pytest.raises(AgentRuntimeError) as raised:
                middleware._check_messages(
                    messages,
                    scope=GuardrailScope.LLM,
                    stage=_PRE,
                    attachments=attachments,
                )

        assert _ended_run(raised.value)

    def test_an_edit_on_a_text_verdict_saved_before_tool_calls_were_checked_ends_the_run(
        self,
    ) -> None:
        """The calls' arguments were never reviewed, so the edit can't go on."""
        middleware = _middleware(_POST, _PausingReturns("Mailing [email]"))
        answer = AIMessage(f"Mailing {_EMAIL}", tool_calls=[_call(_EMAIL)], id="a1")
        saved = {
            "result": _FAILED,
            "payload": f"Mailing {_EMAIL}",
            "has_text": True,
            "message_id": "a1",
        }
        state = {
            "messages": [HumanMessage("mail Jane"), answer],
            _OUTPUT_ACTIONS_KEY: {"hook": saved},
        }

        with pytest.raises(AgentRuntimeError) as raised:
            middleware._run_output_action(state, "hook")

        assert "doesn't map back" in str(raised.value.error_info.detail)

    def test_an_answer_edit_checked_inside_the_model_call_ends_the_run(
        self, checked: list[str]
    ) -> None:
        middleware = _middleware(_POST, _Redact())
        answer = AIMessage(f"Mailing {_EMAIL}")

        with pytest.raises(AgentRuntimeError) as raised:
            middleware._check_messages([answer], scope=GuardrailScope.LLM, stage=_POST)

        assert _ended_run(raised.value)
        assert answer.content == f"Mailing {_EMAIL}"


class TestEditsThatChangeNothing:
    def test_an_approval_that_returns_the_same_object_keeps_the_answer(self) -> None:
        payload = {"lookup": {"query": _EMAIL}}
        middleware = _middleware(
            _POST, _PausingReturns(json.loads(json.dumps(payload)))
        )
        answer = AIMessage("", tool_calls=[_call(_EMAIL)], id="a1")
        saved = {"result": _FAILED, "payload": payload, "message_id": "a1"}
        state = {
            "messages": [HumanMessage("find Jane"), answer],
            _OUTPUT_ACTIONS_KEY: {"hook": saved},
        }

        update = middleware._run_output_action(state, "hook")

        assert update == {_OUTPUT_ACTIONS_KEY: {"hook": None}}


class TestStructuredOutput:
    async def _run_structured(
        self, action: GuardrailAction, response_format: Any
    ) -> dict[str, Any]:
        answer = AIMessage(
            "",
            tool_calls=[
                {"name": "end_execution", "args": {"contact": _EMAIL}, "id": "o1"}
            ],
        )
        agent = create_agent(
            _model(answer),
            tools=[lookup],
            middleware=_pii(_POST, action),
            response_format=ToolStrategy(response_format),
        )
        return await agent.ainvoke({"messages": [HumanMessage("find Jane")]})

    @pytest.mark.parametrize(
        ("response_format", "expected"),
        [
            (end_execution, end_execution(contact="[email]")),
            (
                {
                    "title": "end_execution",
                    "type": "object",
                    "properties": {"contact": {"type": "string"}},
                },
                {"contact": "[email]"},
            ),
        ],
        ids=["model", "json-schema"],
    )
    async def test_an_edit_of_the_structured_answer_is_the_response(
        self, checked: list[str], response_format: Any, expected: Any
    ) -> None:
        result = await self._run_structured(_Redact(), response_format)

        assert result["structured_response"] == expected
        returned = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert [m.content for m in returned] == [
            f"Returning structured response: {expected}"
        ]

    async def test_an_edit_that_does_not_fit_the_schema_ends_the_run(
        self, checked: list[str]
    ) -> None:
        action = _Returns({"end_execution": {"contact": 5}})

        with pytest.raises(AgentRuntimeError) as raised:
            await self._run_structured(action, end_execution)

        assert _ended_run(raised.value)

    async def test_an_edit_that_changes_a_values_type_ends_the_run(
        self, checked: list[str]
    ) -> None:
        schema = {
            "title": "end_execution",
            "type": "object",
            "properties": {"contact": {"type": "string"}, "count": {"type": "integer"}},
        }
        answer = AIMessage(
            "",
            tool_calls=[
                {
                    "name": "end_execution",
                    "args": {"contact": _EMAIL, "count": 2},
                    "id": "o1",
                }
            ],
        )
        edit = {"end_execution": {"contact": "[email]", "count": "two"}}
        agent = create_agent(
            _model(answer),
            tools=[lookup],
            middleware=_pii(_POST, _Returns(edit)),
            response_format=ToolStrategy(schema),
        )
        request: InputAgentState = {"messages": [HumanMessage("find Jane")]}

        with pytest.raises(AgentRuntimeError) as raised:
            await agent.ainvoke(request)

        assert _ended_run(raised.value)

    async def test_a_typed_dict_keeps_its_models(self, checked: list[str]) -> None:
        answer = AIMessage(
            "",
            tool_calls=[
                {"name": "Holder", "args": {"item": {"contact": _EMAIL}}, "id": "o1"}
            ],
        )
        agent = create_agent(
            _model(answer),
            tools=[lookup],
            middleware=_pii(_POST, _Redact()),
            response_format=ToolStrategy(Holder),
        )

        result = await agent.ainvoke({"messages": [HumanMessage("find Jane")]})

        assert result["structured_response"] == {
            "item": end_execution(contact="[email]")
        }

    async def test_a_custom_returning_message_is_rewritten_too(
        self, checked: list[str]
    ) -> None:
        answer = AIMessage(
            "",
            tool_calls=[
                {"name": "end_execution", "args": {"contact": _EMAIL}, "id": "o1"}
            ],
        )
        agent = create_agent(
            _model(answer),
            tools=[lookup],
            middleware=_pii(_POST, _Redact()),
            response_format=ToolStrategy(
                end_execution, tool_message_content=f"Saved {_EMAIL}"
            ),
        )

        result = await agent.ainvoke({"messages": [HumanMessage("find Jane")]})

        returned = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert [m.content for m in returned] == [
            "Returning structured response: contact='[email]'"
        ]

    async def test_an_edit_of_a_native_structured_answer_is_the_response(
        self, checked: list[str]
    ) -> None:
        answer = AIMessage(json.dumps({"contact": _EMAIL}))
        agent = create_agent(
            _model(answer),
            tools=[lookup],
            middleware=_pii(_POST, _Redact()),
            response_format=ProviderStrategy(end_execution),
        )

        result = await agent.ainvoke({"messages": [HumanMessage("find Jane")]})

        assert result["structured_response"] == end_execution(contact="[email]")

    async def test_a_native_structured_edit_that_is_not_json_ends_the_run(
        self, checked: list[str]
    ) -> None:
        agent = create_agent(
            _model(AIMessage(json.dumps({"contact": _EMAIL}))),
            tools=[lookup],
            middleware=_pii(_POST, _Returns("no contact")),
            response_format=ProviderStrategy(end_execution),
        )
        request: InputAgentState = {"messages": [HumanMessage("find Jane")]}

        with pytest.raises(AgentRuntimeError) as raised:
            await agent.ainvoke(request)

        assert _ended_run(raised.value)


class TestStructuredResponseShape:
    @pytest.mark.parametrize(
        ("original", "edited"),
        [
            ({"to": ["a@x.com", "b@x.com"]}, {"to": ["[email]", "b@x.com"]}),
            ({"tags": []}, {"tags": ["new"]}),
            ({"count": 2}, {"count": 2.5}),
            ({"note": None}, {"note": None}),
        ],
        ids=["list-items", "empty-list", "number", "null"],
    )
    def test_an_edit_that_keeps_the_shape_fits(
        self, original: dict[str, Any], edited: dict[str, Any]
    ) -> None:
        assert _base._reshaped(original, edited) == edited

    @pytest.mark.parametrize(
        ("original", "edited"),
        [
            ({"contact": "a@x.com"}, {"email": "a@x.com"}),
            ({"to": ["a@x.com"]}, {"to": "[email]"}),
            ({"to": ["a@x.com"]}, {"to": [5]}),
            ({"count": 2}, {"count": True}),
            ({"note": None}, {"note": "added"}),
        ],
        ids=[
            "renamed-field",
            "list-to-text",
            "item-type",
            "number-to-bool",
            "null-to-value",
        ],
    )
    def test_an_edit_that_changes_the_shape_does_not_fit(
        self, original: dict[str, Any], edited: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError):
            _base._reshaped(original, edited)


class TestStructuredUpdate:
    def test_an_edited_call_answered_without_a_structured_response_is_not_applied(
        self,
    ) -> None:
        answer = AIMessage("", tool_calls=[_call(_EMAIL)], id="a1")
        reviewed = answer.model_copy(update={"tool_calls": [_call("[email]")]})
        state = {"messages": [answer, ToolMessage("sent", tool_call_id="c1")]}

        assert _base._structured_update(state, answer, reviewed) is None

    def test_a_text_answer_that_is_not_the_structured_response_needs_no_update(
        self,
    ) -> None:
        answer = AIMessage(f"Mailing {_EMAIL}", id="a1")
        reviewed = answer.model_copy(update={"content": "Mailing [email]"})
        state = {
            "messages": [answer],
            "structured_response": end_execution(contact=_EMAIL),
        }

        assert _base._structured_update(state, answer, reviewed) == {}

    def test_an_edit_that_keeps_the_native_structured_text_needs_no_update(
        self,
    ) -> None:
        answer = AIMessage(json.dumps({"contact": _EMAIL}), id="a1")
        state = {
            "messages": [answer],
            "structured_response": end_execution(contact=_EMAIL),
        }

        assert _base._structured_update(state, answer, answer.model_copy()) == {}


class TestInPlaceEdits:
    async def test_an_input_edited_in_place_is_what_the_model_reads(
        self, checked: list[str]
    ) -> None:
        model = _model(AIMessage("", tool_calls=[_call("Jane")]))

        await _run(model, _pii(_PRE, _RedactInPlace()))

        assert model.seen == ["find Jane", "Jane is [email]"]

    async def test_an_answer_edited_in_place_reaches_the_tool(
        self, checked: list[str]
    ) -> None:
        result = await _run(
            _model(AIMessage("", tool_calls=[_call(_EMAIL)])),
            _pii(_POST, _RedactInPlace()),
        )

        assert result["messages"][1].tool_calls[0]["args"] == {"query": "[email]"}


class TestOtherVersionsVerdicts:
    def test_a_verdict_for_other_content_ends_the_run_even_approved_as_shown(
        self,
    ) -> None:
        """Another guardrail changed the input after this one checked it."""
        middleware = _middleware(_PRE, _Returns({"User prompt": "an earlier input"}))
        messages: list[BaseMessage] = [HumanMessage(f"mail {_EMAIL}")]

        with (
            _acting_on(
                {"result": _FAILED, "payload": {"User prompt": "an earlier input"}}
            ),
            pytest.raises(AgentRuntimeError) as raised,
        ):
            middleware._check_messages(messages, scope=GuardrailScope.LLM, stage=_PRE)

        assert _ended_run(raised.value)

    def test_a_verdict_saved_as_text_and_approved_as_shown_changes_nothing(
        self,
    ) -> None:
        middleware = _middleware(_PRE, _Returns(f"mail {_EMAIL}"))
        messages: list[BaseMessage] = [HumanMessage(f"mail {_EMAIL}")]

        with _acting_on({"result": _FAILED, "payload": f"mail {_EMAIL}"}):
            middleware._check_messages(messages, scope=GuardrailScope.LLM, stage=_PRE)

        assert messages[0].content == f"mail {_EMAIL}"


class TestRichStructuredValues:
    def _answer(self, args: dict[str, Any], name: str = "Ticket") -> AIMessage:
        return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "o1"}])

    async def test_a_tool_strategy_edit_keeps_the_values_types(
        self, checked: list[str]
    ) -> None:
        args = {"contact": _EMAIL, "priority": "high", "due": "2026-12-31"}
        agent = create_agent(
            _model(self._answer(args)),
            tools=[lookup],
            middleware=_pii(_POST, _Redact()),
            response_format=ToolStrategy(Ticket),
        )

        result = await agent.ainvoke({"messages": [HumanMessage("file it")]})

        assert result["structured_response"] == {
            "contact": "[email]",
            "priority": Priority.HIGH,
            "due": date(2026, 12, 31),
        }

    async def test_a_native_structured_edit_keeps_the_values_types(
        self, checked: list[str]
    ) -> None:
        text = json.dumps({"contact": _EMAIL, "priority": "high", "due": "2026-12-31"})
        agent = create_agent(
            _model(AIMessage(text)),
            tools=[lookup],
            middleware=_pii(_POST, _Redact()),
            response_format=ProviderStrategy(Ticket),
        )

        result = await agent.ainvoke({"messages": [HumanMessage("file it")]})

        assert result["structured_response"]["contact"] == "[email]"
        assert result["structured_response"]["priority"] is Priority.HIGH


class TestNativeStructuredText:
    def test_the_response_is_read_as_langchain_reads_it(self) -> None:
        answer = AIMessage(
            [
                {"type": "server_tool_use", "id": "s1", "name": "web_search"},
                {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []},
                {"type": "text", "text": json.dumps({"contact": _EMAIL})},
            ],
            id="a1",
        )
        reviewed = apply_answer_edit(answer, _redacted(answer_payload(answer)))
        state = {
            "messages": [answer],
            "structured_response": end_execution(contact=_EMAIL),
        }

        assert reviewed is not None
        assert _base._structured_update(state, answer, reviewed) == {
            "structured_response": end_execution(contact="[email]")
        }


class TestRejectedFiles:
    def test_files_rejected_with_no_text_end_the_run(self) -> None:
        middleware = _middleware(_PRE, LogAction())
        uipath = MagicMock()
        uipath.guardrails.evaluate_guardrail.side_effect = EnrichedException(
            HTTPStatusError(
                "rejected",
                request=Request("POST", "https://x"),
                response=Response(400, request=Request("POST", "https://x")),
            )
        )
        middleware.detection_scope = DetectionScope.BOTH
        attachments = [_attachment()]

        with (
            patch.object(middleware, "_get_uipath", return_value=uipath),
            patch.object(_base, "detection_scope_includes_files", return_value=True),
            pytest.raises(AgentRuntimeError) as raised,
        ):
            middleware._evaluate_guardrail(NO_TEXT_PLACEHOLDER, attachments)

        assert raised.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        assert uipath.guardrails.evaluate_guardrail.call_count == 1


class TestImageOnlyInput:
    @pytest.mark.parametrize("action", ["block", "log", "escalate"])
    async def test_an_image_without_text_reaches_the_action(
        self, monkeypatch: pytest.MonkeyPatch, action: str
    ) -> None:
        """A Log check runs in the model call, the others in a node before it."""
        orchestrator = patch_uploads(monkeypatch)
        config = SimpleNamespace(tenant_name=None, base_url=None)
        monkeypatch.setattr(escalate_module, "UiPathConfig", config)
        middleware = UiPathPIIDetectionMiddleware(
            scopes=[GuardrailScope.LLM],
            action={
                "block": BlockAction(),
                "log": LogAction(),
                "escalate": EscalateAction(app_name="app", app_folder_path="Shared"),
            }[action],
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            stage=_PRE,
            detection_scope=DetectionScope.FILES,
        )
        model = _model()
        agent = create_agent(
            model, middleware=list(middleware), checkpointer=InMemorySaver()
        )
        state: Any = {"messages": [HumanMessage(content=[image_block(png())])]}
        thread: Any = {"configurable": {"thread_id": "t"}}

        with patch(
            "uipath.platform.guardrails.GuardrailsService.evaluate_guardrail",
            return_value=_failed_result(),
        ) as evaluate:
            if action == "block":
                with pytest.raises(AgentRuntimeError) as raised:
                    await agent.ainvoke(state, thread)
                assert raised.value.error_info.code == AgentRuntimeError.full_code(
                    AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
                )
            else:
                result = await agent.ainvoke(state, thread)
                assert ("__interrupt__" in result) is (action == "escalate")

        assert [upload.content for upload in orchestrator.uploads] == [png()]
        [call] = evaluate.call_args_list
        assert call.args[0] == NO_TEXT_PLACEHOLDER
        assert [a.id for a in call.kwargs["attachments"]] == orchestrator.ids
        assert len(model.seen) == (1 if action == "log" else 0)


def _failed_result() -> GuardrailValidationResult:
    return GuardrailValidationResult.model_validate(_FAILED)


def _attachment() -> Any:
    from uipath.platform.guardrails import GuardrailAttachment

    return GuardrailAttachment(
        id="0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60",
        file_name="a.pdf",
        mime_type="application/pdf",
    )
