"""Tests for the payload-handler middleware on the advanced agent."""

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from deepagents import create_deep_agent
from deepagents.middleware import SubAgentMiddleware
from langchain.agents.middleware import (
    ModelFallbackMiddleware,
    ModelRequest,
    ModelResponse,
    ToolErrorMiddleware,
)
from langchain.agents.structured_output import (
    AutoStrategy,
    StructuredOutputValidationError,
    ToolStrategy,
)
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.advanced.agent import (
    _PayloadHandlerMiddleware,
    _ProviderErrorMiddleware,
    _RefusalResponseMiddleware,
    _resolve_subagent_specs,
    create_advanced_agent,
)
from uipath_langchain.agent.advanced.job_attachments_middleware import (
    JobAttachmentsMiddleware,
)
from uipath_langchain.agent.advanced.subagent_files_middleware import (
    SubagentFilesSentMiddleware,
)
from uipath_langchain.agent.advanced.tool_choice import ToolChoiceMiddleware
from uipath_langchain.agent.advanced.unknown_tool_middleware import (
    UnknownToolMiddleware,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.chat.exceptions import ChatModelError

VALIDATED_TOOL_CONFIG = {"function_calling_config": {"mode": "VALIDATED"}}


@tool
def echo(text: str) -> str:
    """Echo the given text."""
    return text


def _gemini() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key="dummy")


def _request(
    model: Any,
    tool_choice: Any = None,
    response_format: Any = None,
    model_settings: dict[str, Any] | None = None,
) -> ModelRequest[Any]:
    return ModelRequest(
        model=model,
        messages=[],
        tools=[echo],
        tool_choice=tool_choice,
        response_format=response_format,
        model_settings=model_settings or {},
    )


def _response(*messages: AIMessage, structured: Any = None) -> ModelResponse[Any]:
    return ModelResponse(result=list(messages), structured_response=structured)


def _specs(subagents: Any, extra: Any, shared: Any = ()) -> list[dict[str, Any]]:
    """Resolved subagent specs as plain dicts, for key assertions."""
    return [
        dict(spec)
        for spec in _resolve_subagent_specs(subagents, list(shared), None, extra)
    ]


class TestToolConfigInjection:
    def test_gemini_without_tool_choice_gets_validated_mode(self) -> None:
        """A subagent turn carries no tool_choice, which is what leaves Vertex on AUTO."""
        prepared = _PayloadHandlerMiddleware()._prepare_request(_request(_gemini()))

        assert prepared.model_settings["tool_config"] == VALIDATED_TOOL_CONFIG

    def test_gemini_with_tool_choice_is_left_alone(self) -> None:
        prepared = _PayloadHandlerMiddleware()._prepare_request(
            _request(_gemini(), tool_choice="any")
        )

        assert "tool_config" not in prepared.model_settings

    def test_a_mode_chosen_upstream_is_left_alone(self) -> None:
        """A spent conversational turn sets NONE; AUTO here would allow tool calls."""
        chosen = {"function_calling_config": {"mode": "NONE"}}

        prepared = _PayloadHandlerMiddleware()._prepare_request(
            _request(_gemini(), model_settings={"tool_config": chosen})
        )

        assert prepared.model_settings["tool_config"] == chosen

    def test_response_format_is_left_alone(self) -> None:
        """create_agent derives tool_choice="any" from it, after this runs."""
        prepared = _PayloadHandlerMiddleware()._prepare_request(
            _request(_gemini(), response_format=ToolStrategy({"type": "object"}))
        )

        assert "tool_config" not in prepared.model_settings

    def test_a_response_format_request_binds_the_way_create_agent_binds_it(
        self,
    ) -> None:
        """The main agent's call: create_agent forces "any" for a ToolStrategy."""
        model = _gemini()
        prepared = _PayloadHandlerMiddleware()._prepare_request(
            _request(model, response_format=ToolStrategy({"type": "object"}))
        )

        model.bind_tools([echo], tool_choice="any", **prepared.model_settings)

    def test_injected_config_binds_without_conflicting(self) -> None:
        """langchain_google_genai raises when tool_choice and tool_config collide."""
        model = _gemini()
        prepared = _PayloadHandlerMiddleware()._prepare_request(_request(model))

        model.bind_tools([echo], tool_choice=None, **prepared.model_settings)

    def test_non_gemini_model_is_untouched(self) -> None:
        prepared = _PayloadHandlerMiddleware()._prepare_request(
            _request(GenericFakeChatModel(messages=iter([])))
        )

        assert prepared.model_settings == {}

    def test_existing_model_settings_are_preserved(self) -> None:
        request = ModelRequest(
            model=_gemini(),
            messages=[],
            tools=[echo],
            model_settings={"temperature": 0},
        )

        prepared = _PayloadHandlerMiddleware()._prepare_request(request)

        assert prepared.model_settings["temperature"] == 0
        assert prepared.model_settings["tool_config"] == VALIDATED_TOOL_CONFIG


class TestStopReasonCheck:
    def test_malformed_function_call_raises(self) -> None:
        """Gemini reports the malformation here; without this it reads as a final answer."""
        middleware = _PayloadHandlerMiddleware()
        response = _response(
            AIMessage(
                content="",
                response_metadata={"finish_reason": "MALFORMED_FUNCTION_CALL"},
            )
        )

        with pytest.raises(ChatModelError) as exc_info:
            middleware._validate_response(_request(_gemini()), response)

        assert "invalid function call" in exc_info.value.error_info.title.lower()

    def test_clean_finish_reason_passes(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        response = _response(
            AIMessage(content="done", response_metadata={"finish_reason": "STOP"})
        )

        middleware._validate_response(_request(_gemini()), response)

    def test_non_gemini_finish_reason_is_not_checked_as_gemini(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        response = _response(
            AIMessage(
                content="done",
                response_metadata={"finish_reason": "MALFORMED_FUNCTION_CALL"},
            )
        )

        middleware._validate_response(
            _request(GenericFakeChatModel(messages=iter([]))), response
        )


class TestEmptyAnswerRejection:
    def test_empty_message_without_tool_calls_raises(self) -> None:
        middleware = _PayloadHandlerMiddleware()

        with pytest.raises(AgentRuntimeError) as exc_info:
            middleware._validate_response(
                _request(GenericFakeChatModel(messages=iter([]))),
                _response(AIMessage(content="")),
            )

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.LLM_INVALID_RESPONSE
        )
        assert exc_info.value.error_info.category == UiPathErrorCategory.SYSTEM

    def test_whitespace_only_message_raises(self) -> None:
        middleware = _PayloadHandlerMiddleware()

        with pytest.raises(AgentRuntimeError):
            middleware._validate_response(
                _request(GenericFakeChatModel(messages=iter([]))),
                _response(AIMessage(content="   \n")),
            )

    def test_empty_message_with_tool_calls_passes(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        response = _response(
            AIMessage(
                content="",
                tool_calls=[{"name": "echo", "args": {"text": "x"}, "id": "1"}],
            )
        )

        middleware._validate_response(
            _request(GenericFakeChatModel(messages=iter([]))), response
        )

    def test_reasoning_only_message_passes(self) -> None:
        """A thinking turn has no text and no tool calls, but is not a dead end."""
        middleware = _PayloadHandlerMiddleware()
        response = _response(
            AIMessage(content=[{"type": "reasoning", "reasoning": "working on it"}])
        )

        middleware._validate_response(
            _request(GenericFakeChatModel(messages=iter([]))), response
        )

    def test_structured_response_passes(self) -> None:
        """A structured answer arrives with the text already consumed by the tool call."""
        middleware = _PayloadHandlerMiddleware()

        middleware._validate_response(
            _request(GenericFakeChatModel(messages=iter([]))),
            _response(AIMessage(content=""), structured={"result": "ok"}),
        )


class TestWrapModelCall:
    def test_sync_shapes_request_and_checks_response(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        seen: list[ModelRequest[Any]] = []

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            seen.append(request)
            return _response(AIMessage(content="hi"))

        middleware.wrap_model_call(_request(_gemini()), handler)

        assert seen[0].model_settings["tool_config"] == VALIDATED_TOOL_CONFIG

    async def test_async_shapes_request_and_checks_response(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        seen: list[ModelRequest[Any]] = []

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            seen.append(request)
            return _response(AIMessage(content="hi"))

        await middleware.awrap_model_call(_request(_gemini()), handler)

        assert seen[0].model_settings["tool_config"] == VALIDATED_TOOL_CONFIG

    async def test_async_raises_on_malformed_call(self) -> None:
        middleware = _PayloadHandlerMiddleware()

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            return _response(
                AIMessage(
                    content="",
                    response_metadata={"finish_reason": "MALFORMED_FUNCTION_CALL"},
                )
            )

        with pytest.raises(ChatModelError):
            await middleware.awrap_model_call(_request(_gemini()), handler)


_REFUSAL_TEXT = "I refuse to help with that."


def _refusal() -> AIMessage:
    return AIMessage(
        content=[{"type": "refusal", "refusal": _REFUSAL_TEXT}],
        response_metadata={"stop_reason": "refusal"},
    )


def _fake_request() -> ModelRequest[Any]:
    return _request(GenericFakeChatModel(messages=iter([])))


def _refusing_handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
    raise ModelRefusalError(raw_message=_refusal())


class _ScriptedModel(GenericFakeChatModel):
    """Replays a fixed script and accepts any tool binding."""

    model_name: str = "fake:refusals"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedModel":
        return self


class _RefusingAnthropic(ChatAnthropic):
    """A real ChatAnthropic whose provider call answers with a refusal, offline."""

    model_details: dict[str, Any] = {}
    calls: list[Any] = []

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.calls.append(messages)
        return ChatResult(generations=[ChatGeneration(message=_refusal())])

    async def _agenerate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return self._generate(messages, stop=stop, **kwargs)


class TestRefusalResponseMiddleware:
    def test_c3_c20_sync_refusal_returns_the_refused_message(self) -> None:
        refused = _refusal()

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            raise ModelRefusalError(raw_message=refused)

        response = _RefusalResponseMiddleware().wrap_model_call(
            _fake_request(), handler
        )

        assert len(response.result) == 1
        assert response.result[0] is refused

    async def test_c3_c20_async_refusal_returns_the_refused_message(self) -> None:
        refused = _refusal()

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            raise ModelRefusalError(raw_message=refused)

        response = await _RefusalResponseMiddleware().awrap_model_call(
            _fake_request(), handler
        )

        assert len(response.result) == 1
        assert response.result[0] is refused

    def test_c3_sync_successful_response_passes_through_unchanged(self) -> None:
        answered = _response(AIMessage(content="done"))

        response = _RefusalResponseMiddleware().wrap_model_call(
            _fake_request(), lambda request: answered
        )

        assert response is answered

    async def test_c3_async_successful_response_passes_through_unchanged(
        self,
    ) -> None:
        answered = _response(AIMessage(content="done"))

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            return answered

        response = await _RefusalResponseMiddleware().awrap_model_call(
            _fake_request(), handler
        )

        assert response is answered

    def test_c4_c22_sync_structured_output_error_is_raised_unchanged(self) -> None:
        source = StructuredOutputValidationError("out", ValueError("bad"), _refusal())

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            try:
                raise source
            except StructuredOutputValidationError:
                raise ModelRefusalError(raw_message=_refusal()) from None

        with pytest.raises(StructuredOutputValidationError) as exc_info:
            _RefusalResponseMiddleware().wrap_model_call(_fake_request(), handler)

        assert exc_info.value is source

    async def test_c4_c22_async_structured_output_error_is_raised_unchanged(
        self,
    ) -> None:
        source = StructuredOutputValidationError("out", ValueError("bad"), _refusal())

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            try:
                raise source
            except StructuredOutputValidationError:
                raise ModelRefusalError(raw_message=_refusal()) from None

        with pytest.raises(StructuredOutputValidationError) as exc_info:
            await _RefusalResponseMiddleware().awrap_model_call(
                _fake_request(), handler
            )

        assert exc_info.value is source

    def test_c4_c23_sync_refusal_without_a_message_propagates(self) -> None:
        refusal = ModelRefusalError(raw_message=None)

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            raise refusal

        with pytest.raises(ModelRefusalError) as exc_info:
            _RefusalResponseMiddleware().wrap_model_call(_fake_request(), handler)

        assert exc_info.value is refusal

    async def test_c4_c23_async_refusal_without_a_message_propagates(self) -> None:
        refusal = ModelRefusalError(raw_message=None)

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            raise refusal

        with pytest.raises(ModelRefusalError) as exc_info:
            await _RefusalResponseMiddleware().awrap_model_call(
                _fake_request(), handler
            )

        assert exc_info.value is refusal

    def test_c4_sync_unrelated_errors_propagate(self) -> None:
        failure = ValueError("provider down")

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            raise failure

        with pytest.raises(ValueError) as exc_info:
            _RefusalResponseMiddleware().wrap_model_call(_fake_request(), handler)

        assert exc_info.value is failure

    async def test_c4_async_unrelated_errors_propagate(self) -> None:
        failure = ValueError("provider down")

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            raise failure

        with pytest.raises(ValueError) as exc_info:
            await _RefusalResponseMiddleware().awrap_model_call(
                _fake_request(), handler
            )

        assert exc_info.value is failure


class TestRefusals:
    def test_c21_anthropic_refusal_raises_our_chat_model_error(self) -> None:
        request = _request(ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy"))

        with pytest.raises(ChatModelError) as exc_info:
            _RefusalResponseMiddleware().wrap_model_call(request, _refusing_handler)

        assert "refused" in exc_info.value.error_info.title.lower()

    @pytest.mark.parametrize("unforced_tool_choice", [False, True])
    @pytest.mark.parametrize(
        "response_format",
        [None, ToolStrategy({"title": "end", "type": "object"})],
        ids=["plain", "structured"],
    )
    async def test_c5_anthropic_main_agent_refusal_fails_the_run_as_a_user_error(
        self, unforced_tool_choice: bool, response_format: Any
    ) -> None:
        """The provider refusal wins over the missing-output-tool retry."""
        model = _RefusingAnthropic(
            model="claude-opus-5-5",
            api_key="unused",
            model_details={"shouldSkipForcedToolChoice": True},
            calls=[],
        )
        agent = create_advanced_agent(
            model=model,
            response_format=response_format,
            unforced_tool_choice=unforced_tool_choice,
        )

        with pytest.raises(ChatModelError) as exc_info:
            await agent.ainvoke({"messages": [HumanMessage(content="go")]})

        assert exc_info.value.error_info.code == "CHAT_MODEL.UNSUCCESSFUL_STOP_REASON"
        assert exc_info.value.error_info.category == UiPathErrorCategory.USER
        assert len(model.calls) == 1

    async def test_c6_c24_main_agent_run_ends_on_the_refusal(self) -> None:
        agent = create_advanced_agent(model=_ScriptedModel(messages=iter([_refusal()])))

        result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

        assert result["messages"][-1].content_blocks[0]["type"] == "refusal"

    async def test_c7_a_subagent_refusal_reaches_the_parent_as_the_task_result(
        self,
    ) -> None:
        worker: Any = {
            "name": "worker",
            "description": "does work",
            "system_prompt": "work",
            "model": _ScriptedModel(messages=iter([_refusal()])),
        }
        parent = _ScriptedModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "task",
                                "args": {
                                    "description": "go",
                                    "subagent_type": "worker",
                                },
                                "id": "dispatch-1",
                            }
                        ],
                    ),
                    AIMessage(content="the worker declined"),
                ]
            )
        )
        agent = create_advanced_agent(model=parent, subagents=[worker])

        result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

        (task_result,) = [
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "dispatch-1"
        ]
        assert "refuse" in str(task_result.content).lower()
        assert result["messages"][-1].content == "the worker declined"


_STRUCTURED: ToolStrategy[Any] = ToolStrategy(
    {
        "title": "end",
        "type": "object",
        "properties": {"done": {"type": "boolean"}},
        "required": ["done"],
    }
)
_FORMATS = ["plain", "structured"]


class TestRefusalFallback:
    @pytest.mark.parametrize("response_format", [None, _STRUCTURED], ids=_FORMATS)
    async def test_caller_fallback_answers_a_refused_turn(
        self, response_format: Any
    ) -> None:
        answer = (
            AIMessage(
                content="",
                tool_calls=[{"name": "end", "args": {"done": True}, "id": "out-1"}],
            )
            if response_format is not None
            else AIMessage(content="backup answer")
        )
        backup = _ScriptedModel(messages=iter([answer]))
        agent = create_advanced_agent(
            model=_ScriptedModel(messages=iter([_refusal()])),
            response_format=response_format,
            middleware=[ModelFallbackMiddleware(backup)],
        )

        result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

        if response_format is not None:
            assert result["structured_response"] == {"done": True}
        else:
            assert result["messages"][-1].content == "backup answer"

    async def test_a_refusal_the_fallback_cannot_answer_ends_the_run(self) -> None:
        backup = _ScriptedModel(messages=iter([_refusal()]))
        agent = create_advanced_agent(
            model=_ScriptedModel(messages=iter([_refusal()])),
            middleware=[ModelFallbackMiddleware(backup)],
        )

        result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

        assert result["messages"][-1].content_blocks[0]["type"] == "refusal"


class TestStructuredRefusal:
    def test_adapter_raises_a_structured_turn_refusal(self) -> None:
        refusal = ModelRefusalError(raw_message=_refusal())
        request = _fake_request().override(response_format=_STRUCTURED)

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            raise refusal

        with pytest.raises(ModelRefusalError) as exc_info:
            _RefusalResponseMiddleware().wrap_model_call(request, handler)

        assert exc_info.value is refusal

    async def test_a_structured_main_agent_refusal_fails_the_run(self) -> None:
        agent = create_advanced_agent(
            model=_ScriptedModel(messages=iter([_refusal()])),
            response_format=_STRUCTURED,
        )

        with pytest.raises(ModelRefusalError):
            await agent.ainvoke({"messages": [HumanMessage(content="go")]})


class TestRefusalWiring:
    @staticmethod
    def _deep_agent_kwargs(**options: Any) -> Any:
        with patch(
            "uipath_langchain.agent.advanced.agent._create_deep_agent",
            return_value=MagicMock(),
        ) as mock_create:
            create_advanced_agent(model=_ScriptedModel(messages=iter([])), **options)
        return mock_create.call_args.kwargs

    def test_c25_adapter_follows_only_the_unknown_tool_middleware(self) -> None:
        middleware = self._deep_agent_kwargs()["middleware"]

        assert isinstance(middleware[0], UnknownToolMiddleware)
        assert isinstance(middleware[1], _RefusalResponseMiddleware)
        assert sum(isinstance(m, _RefusalResponseMiddleware) for m in middleware) == 1

    def test_c25_adapter_wraps_the_payload_and_tool_choice_middleware(self) -> None:
        middleware = self._deep_agent_kwargs(unforced_tool_choice=True)["middleware"]
        adapter = next(
            i
            for i, m in enumerate(middleware)
            if isinstance(m, _RefusalResponseMiddleware)
        )
        payload = next(
            i
            for i, m in enumerate(middleware)
            if isinstance(m, _PayloadHandlerMiddleware)
        )

        assert adapter < payload
        assert isinstance(middleware[-1], ToolChoiceMiddleware)

    def test_c25_adapter_wraps_caller_middleware(self) -> None:
        caller = JobAttachmentsMiddleware()

        middleware = self._deep_agent_kwargs(middleware=[caller])["middleware"]

        assert isinstance(middleware[1], _RefusalResponseMiddleware)
        assert middleware.index(caller) > 1

    def test_c7_c25_general_purpose_subagent_keeps_upstream_refusals(self) -> None:
        (general_purpose,) = self._deep_agent_kwargs()["subagents"]

        assert not any(
            isinstance(m, _RefusalResponseMiddleware)
            for m in general_purpose["middleware"]
        )

    def test_c7_declared_subagent_keeps_upstream_refusals(self) -> None:
        worker: Any = {"name": "worker", "description": "d", "system_prompt": "p"}

        specs = self._deep_agent_kwargs(subagents=[worker])["subagents"]

        declared = next(s for s in specs if s["name"] == "worker")
        assert not any(
            isinstance(m, _RefusalResponseMiddleware) for m in declared["middleware"]
        )

    def test_c7_compiled_subagent_spec_is_passed_through_unchanged(self) -> None:
        compiled: Any = {
            "name": "compiled",
            "description": "d",
            "runnable": MagicMock(),
        }
        original = dict(compiled)

        specs = self._deep_agent_kwargs(subagents=[compiled])["subagents"]

        passed = next(s for s in specs if s["name"] == "compiled")
        assert passed == original

    def test_c7_resolved_specs_never_carry_the_adapter(self) -> None:
        worker: Any = {"name": "worker", "description": "d", "system_prompt": "p"}

        specs = _specs([worker], [_PayloadHandlerMiddleware()])

        assert not any(
            isinstance(m, _RefusalResponseMiddleware)
            for spec in specs
            for m in spec["middleware"]
        )


class TestMissedOutputToolRetry:
    """A structured-output turn with no tool call is retried once, then fails."""

    @staticmethod
    def _structured_request(response_format: Any = None) -> ModelRequest[Any]:
        return _request(
            GenericFakeChatModel(messages=iter([])),
            response_format=response_format
            or ToolStrategy({"title": "end", "type": "object"}),
        )

    @staticmethod
    def _stall_once(
        seen: list[ModelRequest[Any]],
    ) -> Callable[[ModelRequest[Any]], ModelResponse[Any]]:
        recovered = _response(AIMessage(content=""), structured={"result": "ok"})

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            seen.append(request)
            if len(seen) == 1:
                return _response(AIMessage(content="text"))
            return recovered

        return handler

    @pytest.mark.parametrize(
        "stalled",
        [
            AIMessage(content=""),
            AIMessage(content="The answer is 42."),
            AIMessage(content=[{"type": "reasoning", "reasoning": "thinking"}]),
        ],
        ids=["empty", "plain-text", "reasoning-only"],
    )
    def test_retries_once_and_returns_the_recovered_response(
        self, stalled: AIMessage
    ) -> None:
        middleware = _PayloadHandlerMiddleware()
        recovered = _response(AIMessage(content=""), structured={"result": "ok"})
        seen: list[ModelRequest[Any]] = []

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            seen.append(request)
            return _response(stalled) if len(seen) == 1 else recovered

        response = middleware.wrap_model_call(self._structured_request(), handler)

        assert response is recovered
        assert len(seen) == 2
        assert isinstance(seen[1].messages[-1], HumanMessage)
        assert seen[0].messages == []

    @pytest.mark.parametrize("tool_name", ["end_execution", "final_answer"])
    def test_retry_names_the_output_tool(self, tool_name: str) -> None:
        """Told only to "call a tool", the model calls the last tool it used again.

        The retry also fires mid-task, so it says to finish only once the task is done.
        """
        seen: list[ModelRequest[Any]] = []
        request = self._structured_request(
            ToolStrategy({"title": tool_name, "type": "object"})
        )

        _PayloadHandlerMiddleware().wrap_model_call(request, self._stall_once(seen))

        assert seen[1].messages[-1].content == (
            f"If the task is done, call {tool_name} now with the final output. "
            "If not, call the tool for the next step."
        )

    async def test_async_retry_names_the_output_tool(self) -> None:
        """The async wrapper has its own retry branch and must send the same nudge."""
        seen: list[ModelRequest[Any]] = []
        handler = self._stall_once(seen)
        request = self._structured_request(
            ToolStrategy({"title": "end_execution", "type": "object"})
        )

        async def ahandler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            return handler(request)

        await _PayloadHandlerMiddleware().awrap_model_call(request, ahandler)

        assert seen[1].messages[-1].content == (
            "If the task is done, call end_execution now with the final output. "
            "If not, call the tool for the next step."
        )

    def test_retry_names_every_output_tool_of_a_union(self) -> None:
        """Naming only the first schema hides the other valid way to finish."""

        class Approved(BaseModel):
            reason: str

        class Rejected(BaseModel):
            reason: str

        seen: list[ModelRequest[Any]] = []
        request = self._structured_request(ToolStrategy(Approved | Rejected))

        _PayloadHandlerMiddleware().wrap_model_call(request, self._stall_once(seen))

        assert seen[1].messages[-1].content == (
            "If the task is done, call Approved or Rejected now with the final "
            "output. If not, call the tool for the next step."
        )

    def test_retry_keeps_the_conversation_and_adds_the_nudge_last(self) -> None:
        """A retry that drops the history loses the task and the tool results."""
        history: list[AnyMessage] = [
            HumanMessage(content="Compute 2 + 2."),
            AIMessage(
                content="",
                tool_calls=[{"name": "echo", "args": {"text": "4"}, "id": "1"}],
            ),
            ToolMessage(content="4", tool_call_id="1"),
        ]
        seen: list[ModelRequest[Any]] = []
        request = self._structured_request().override(messages=history)

        _PayloadHandlerMiddleware().wrap_model_call(request, self._stall_once(seen))

        assert seen[0].messages == history
        assert seen[1].messages[:-1] == history
        assert isinstance(seen[1].messages[-1], HumanMessage)

    def test_retry_without_a_tool_strategy_keeps_the_generic_nudge(self) -> None:
        """A raw schema reaches middleware as an AutoStrategy, which has no tool names."""
        seen: list[ModelRequest[Any]] = []
        request = self._structured_request(
            AutoStrategy({"title": "end", "type": "object"})
        )

        _PayloadHandlerMiddleware().wrap_model_call(request, self._stall_once(seen))

        assert seen[1].messages[-1].content == (
            "Call a tool to continue. Terminal tool calls must contain the final output."
        )

    async def test_async_retries_once_and_returns_the_recovered_response(
        self,
    ) -> None:
        middleware = _PayloadHandlerMiddleware()
        recovered = _response(AIMessage(content=""), structured={"result": "ok"})
        calls = 0

        async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            nonlocal calls
            calls += 1
            return _response(AIMessage(content="text")) if calls == 1 else recovered

        response = await middleware.awrap_model_call(
            self._structured_request(), handler
        )

        assert response is recovered
        assert calls == 2

    def test_second_miss_raises(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        calls = 0

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            nonlocal calls
            calls += 1
            return _response(AIMessage(content="text"))

        with pytest.raises(AgentRuntimeError) as exc_info:
            middleware.wrap_model_call(self._structured_request(), handler)

        assert calls == 2
        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.LLM_INVALID_RESPONSE
        )

    def test_stop_reason_is_checked_on_the_retry_response(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        request = _request(
            _gemini(), response_format=ToolStrategy({"title": "end", "type": "object"})
        )
        calls = 0

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return _response(AIMessage(content="text"))
            return _response(
                AIMessage(
                    content="",
                    response_metadata={"finish_reason": "MALFORMED_FUNCTION_CALL"},
                )
            )

        with pytest.raises(ChatModelError):
            middleware.wrap_model_call(request, handler)

        assert calls == 2

    def test_tool_call_turn_is_not_retried(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        calls = 0

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            nonlocal calls
            calls += 1
            return _response(
                AIMessage(
                    content="",
                    tool_calls=[{"name": "echo", "args": {"text": "x"}, "id": "1"}],
                )
            )

        middleware.wrap_model_call(self._structured_request(), handler)

        assert calls == 1

    def test_without_response_format_a_text_turn_is_final(self) -> None:
        middleware = _PayloadHandlerMiddleware()
        calls = 0

        def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
            nonlocal calls
            calls += 1
            return _response(AIMessage(content="text"))

        middleware.wrap_model_call(
            _request(GenericFakeChatModel(messages=iter([]))), handler
        )

        assert calls == 1


class TestSubagentWiring:
    def test_general_purpose_spec_is_added_with_the_middleware(self) -> None:
        """deepagents builds this subagent itself, so its spec is the only seam."""
        middleware = _PayloadHandlerMiddleware()

        specs = _specs(None, [middleware])

        assert [spec["name"] for spec in specs] == ["general-purpose"]
        assert specs[0]["middleware"][1:] == [middleware]

    def test_an_empty_list_declares_no_subagents(self) -> None:
        """Only an unset list falls back to general-purpose."""
        assert _specs([], [_PayloadHandlerMiddleware()]) == []

    def test_general_purpose_spec_carries_the_shared_tools(self) -> None:
        specs = _specs(None, [_PayloadHandlerMiddleware()], shared=[echo])

        assert [tool.name for tool in specs[0]["tools"]] == [echo.name]

    def test_caller_subagents_keep_their_own_middleware(self) -> None:
        existing = _PayloadHandlerMiddleware()
        ours = _PayloadHandlerMiddleware()
        spec: Any = {
            "name": "researcher",
            "description": "d",
            "system_prompt": "p",
            "middleware": [existing],
        }

        specs = _specs([spec], [ours])

        researcher = next(s for s in specs if s["name"] == "researcher")
        assert researcher["middleware"][1:] == [existing, ours]

    def test_caller_general_purpose_override_is_not_duplicated(self) -> None:
        spec: Any = {
            "name": "general-purpose",
            "description": "custom",
            "system_prompt": "p",
        }

        specs = _specs([spec], [_PayloadHandlerMiddleware()])

        assert len(specs) == 1
        assert specs[0]["description"] == "custom"

    def test_compiled_subagent_is_passed_through(self) -> None:
        spec: Any = {"name": "compiled", "description": "d", "runnable": MagicMock()}

        specs = _specs([spec], [_PayloadHandlerMiddleware()])

        compiled = next(s for s in specs if s["name"] == "compiled")
        assert "middleware" not in compiled

    def test_builder_gives_the_middleware_to_agent_and_subagent(self) -> None:
        with patch(
            "uipath_langchain.agent.advanced.agent._create_deep_agent",
            return_value=MagicMock(),
        ) as mock_create:
            create_advanced_agent(model=GenericFakeChatModel(messages=iter([])))

        kwargs = mock_create.call_args.kwargs
        main = [
            m for m in kwargs["middleware"] if isinstance(m, _PayloadHandlerMiddleware)
        ]
        subagent = kwargs["subagents"][0]["middleware"]

        assert len(main) == 1
        assert main[0] in subagent


def test_bound_tools_are_filtered_to_basetools() -> None:
    """request.tools may hold provider built-in dicts alongside BaseTools."""
    request = ModelRequest(
        model=_gemini(),
        messages=[],
        tools=[echo, {"google_search": {}}],
    )

    prepared = _PayloadHandlerMiddleware()._prepare_request(request)

    assert prepared.model_settings["tool_config"] == VALIDATED_TOOL_CONFIG
    assert isinstance(request.tools[0], BaseTool)


def _general_purpose_spec(build: Callable[[], Any]) -> dict[str, Any]:
    """The general-purpose spec deepagents actually receives from ``build``.

    Nothing else here builds a real deep agent, so nothing else notices when a
    supplied spec stops matching the one deepagents would have assembled.
    """
    captured: dict[str, Any] = {}
    original = SubAgentMiddleware.__init__

    def record(self: Any, *args: Any, **kwargs: Any) -> None:
        captured["subagents"] = kwargs.get("subagents") or (args[0] if args else [])
        original(self, *args, **kwargs)

    with patch.object(SubAgentMiddleware, "__init__", record):
        build()
    return next(
        spec for spec in captured["subagents"] if spec["name"] == "general-purpose"
    )


class TestGeneralPurposeSubagentParity:
    """Supplying the spec opts out of deepagents' own, which is not identical."""

    def _build(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        model = GenericFakeChatModel(messages=iter([]))
        baseline = _general_purpose_spec(
            lambda: create_deep_agent(
                model=model, system_prompt="p", tools=[echo], subagents=[], **kwargs
            )
        )
        ours = _general_purpose_spec(
            lambda: create_advanced_agent(
                model=model, system_prompt="p", tools=[echo], **kwargs
            )
        )
        return baseline, ours

    def test_middleware_matches_deepagents_plus_ours(self) -> None:
        baseline, ours = self._build()

        added = {
            ToolErrorMiddleware.__name__,
            _ProviderErrorMiddleware.__name__,
            _PayloadHandlerMiddleware.__name__,
            JobAttachmentsMiddleware.__name__,
            SubagentFilesSentMiddleware().name,
            UnknownToolMiddleware.__name__,
        }
        names = [m.name for m in ours["middleware"]]
        assert [n for n in names if n not in added] == [
            m.name for m in baseline["middleware"]
        ]
        assert added - {_ProviderErrorMiddleware.__name__} <= set(names)
        assert _ProviderErrorMiddleware.__name__ not in names

    def test_provider_errors_are_mapped_in_the_subagent_with_the_flag_on(self) -> None:
        model = GenericFakeChatModel(messages=iter([]))
        ours = _general_purpose_spec(
            lambda: create_advanced_agent(
                model=model,
                system_prompt="p",
                tools=[echo],
                map_provider_errors=True,
            )
        )

        names = [m.name for m in ours["middleware"]]
        assert _ProviderErrorMiddleware.__name__ in names

    def test_skills_reach_the_subagent(self) -> None:
        """Restated on the spec: deepagents reads a supplied spec's skills from it."""
        baseline, ours = self._build(skills=["/skills"])

        assert "SkillsMiddleware" in [m.name for m in baseline["middleware"]]
        assert "SkillsMiddleware" in [m.name for m in ours["middleware"]]

    def test_prompt_and_tools_match(self) -> None:
        baseline, ours = self._build()

        assert ours["system_prompt"] == baseline["system_prompt"]
        assert [t.name for t in ours["tools"]] == [t.name for t in baseline["tools"]]
