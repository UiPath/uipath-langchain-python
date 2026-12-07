"""Tests for the payload-handler middleware on the advanced agent."""

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from deepagents import create_deep_agent
from deepagents.middleware import SubAgentMiddleware
from langchain.agents.middleware import (
    ModelRequest,
    ModelResponse,
    ToolErrorMiddleware,
)
from langchain.agents.structured_output import AutoStrategy, ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.advanced.agent import (
    _PayloadHandlerMiddleware,
    _ProviderErrorMiddleware,
    _resolve_subagent_specs,
    create_advanced_agent,
)
from uipath_langchain.agent.advanced.job_attachments_middleware import (
    JobAttachmentsMiddleware,
)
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
    model: Any, tool_choice: Any = None, response_format: Any = None
) -> ModelRequest[Any]:
    return ModelRequest(
        model=model,
        messages=[],
        tools=[echo],
        tool_choice=tool_choice,
        response_format=response_format,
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
