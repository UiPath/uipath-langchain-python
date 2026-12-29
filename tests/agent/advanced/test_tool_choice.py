"""Advanced agents on models that reject a forced tool choice (Opus 5.5).

Not mocked: create_agent derives tool_choice from response_format after middleware
runs, so only a real graph shows what the model is bound with.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.agents.factory import _supports_provider_strategy
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain.agents.structured_output import AutoStrategy, ToolStrategy
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from uipath_langchain.agent.advanced import tool_choice
from uipath_langchain.agent.advanced.agent import create_advanced_agent
from uipath_langchain.agent.advanced.tool_choice import ToolChoiceMiddleware
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.chat.exceptions import ChatModelError, ChatModelErrorCode

OUTPUT_SCHEMA = {
    "title": "end_execution",
    "description": "Return the final output.",
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


class _Model(GenericFakeChatModel):
    model_name: str = "claude-opus-5-5"
    model_details: dict[str, Any] = {}
    thinking: dict[str, Any] | None = None
    bindings: list[dict[str, Any]] = []
    calls: list[list[Any]] = []

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "anthropic", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bindings.append(
            {"tools": list(tools), "thinking": self.thinking, **kwargs}
        )
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _model(
    script: list[AIMessage],
    *,
    skip_forced: bool,
    thinking: dict[str, Any] | None = None,
    model_name: str | None = None,
) -> _Model:
    return _Model(
        model_name=model_name
        or ("claude-opus-5-5" if skip_forced else "claude-opus-4-8"),
        messages=iter(script),
        model_details={"shouldSkipForcedToolChoice": True} if skip_forced else {},
        thinking=thinking,
        bindings=[],
        calls=[],
    )


ADAPTIVE = {"type": "adaptive"}


def _end(answer: str, call_id: str = "end-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "end_execution", "args": {"answer": answer}, "id": call_id}
        ],
    )


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return query


def _run(model: BaseChatModel, **options: Any) -> dict[str, Any]:
    graph = create_advanced_agent(
        model=model,
        tools=[lookup],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
        **({"unforced_tool_choice": True} | options),
    )
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))


def _tool_names(binding: dict[str, Any]) -> list[str]:
    names = []
    for bound in binding["tools"]:
        if isinstance(bound, dict):
            names.append(bound.get("function", bound).get("name"))
        else:
            names.append(bound.name)
    return names


class TestSkipForcedModel:
    def test_output_tool_is_bound_without_forcing(self) -> None:
        """Opus 5.5 answers a forced tool_choice with a 400."""
        model = _model([_end("42")], skip_forced=True)

        _run(model)

        forced = _model([_end("42")], skip_forced=False)
        _run(forced)

        assert model.bindings[0]["tool_choice"] == "auto"
        assert sorted(_tool_names(model.bindings[0])) == sorted(
            _tool_names(forced.bindings[0])
        )

    def test_output_tool_call_ends_the_run_with_the_structured_response(
        self,
    ) -> None:
        model = _model([_end("42")], skip_forced=True)

        result = _run(model)

        assert result["structured_response"] == {"answer": "42"}
        assert [b["tool_choice"] for b in model.bindings] == ["auto"]
        assert len(model.calls) == 1
        reply = result["messages"][-1]
        assert isinstance(reply, ToolMessage)
        assert reply.tool_call_id == "end-1"

    def test_a_text_turn_is_nudged_and_the_retry_is_not_forced_either(
        self,
    ) -> None:
        """The retry from _PayloadHandlerMiddleware must go through the same path."""
        model = _model(
            [AIMessage(content="The answer is 42."), _end("42")], skip_forced=True
        )

        result = _run(model)

        assert result["structured_response"] == {"answer": "42"}
        assert len(model.calls) == 2
        assert [b["tool_choice"] for b in model.bindings] == ["auto", "auto"]
        assert isinstance(model.calls[1][-1], HumanMessage)
        assert "call end_execution now with the final output" in str(
            model.calls[1][-1].content
        )

    def test_two_text_turns_fail_the_run(self) -> None:
        model = _model(
            [AIMessage(content="thinking aloud"), AIMessage(content="still here")],
            skip_forced=True,
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            _run(model)

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.LLM_INVALID_RESPONSE
        )

    def test_two_output_calls_are_sent_back_as_errors_like_tool_strategy(
        self,
    ) -> None:
        both = AIMessage(
            content="",
            tool_calls=[
                {"name": "end_execution", "args": {"answer": "a"}, "id": "e1"},
                {"name": "end_execution", "args": {"answer": "b"}, "id": "e2"},
            ],
        )
        model = _model([both, _end("b", "e3")], skip_forced=True)

        result = _run(model)

        errors = [
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id in ("e1", "e2")
        ]
        assert len(errors) == 2
        assert all("Please fix your mistakes" in m.content for m in errors)
        assert [b["tool_choice"] for b in model.bindings] == ["auto", "auto"]
        assert result["structured_response"] == {"answer": "b"}


class TestForcedModel:
    def test_other_models_stay_forced(self) -> None:
        model = _model([_end("42")], skip_forced=False)

        result = _run(model)

        assert model.bindings[0]["tool_choice"] == "any"
        assert result["structured_response"] == {"answer": "42"}

    def test_skip_forced_models_stay_forced_unless_the_caller_opts_in(self) -> None:
        """The agents runtime turns this on per tenant with a feature flag."""
        model = _model([_end("42")], skip_forced=True)
        graph = create_advanced_agent(
            model=model, tools=[lookup], response_format=ToolStrategy(OUTPUT_SCHEMA)
        )

        asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))

        assert model.bindings[0]["tool_choice"] == "any"


def _run_thinking(model: BaseChatModel, **options: Any) -> dict[str, Any]:
    return _run(
        model,
        **({"unforced_tool_choice": False, "thinking_tool_choice": True} | options),
    )


def _lookup(query: str, call_id: str = "lookup-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": query}, "id": call_id}],
    )


class TestThinkingModel:
    """Claude with thinking on: a forced call 400s on Bedrock or is dropped by
    langchain_anthropic, so the call goes out unforced, and a text turn gets the
    thinking-off forced retry the standard agent uses."""

    def test_the_first_call_keeps_thinking_and_is_not_forced(self) -> None:
        model = _model([_end("42")], skip_forced=False, thinking=ADAPTIVE)

        result = _run_thinking(model)

        assert model.bindings[0]["tool_choice"] == "auto"
        assert model.bindings[0]["thinking"] == ADAPTIVE
        assert "end_execution" in _tool_names(model.bindings[0])
        assert result["structured_response"] == {"answer": "42"}

    def test_a_text_turn_is_retried_forced_with_thinking_off(self) -> None:
        model = _model(
            [AIMessage(content="The answer is 42."), _end("42")],
            skip_forced=False,
            thinking=ADAPTIVE,
        )

        result = _run_thinking(model)

        assert result["structured_response"] == {"answer": "42"}
        assert [b["tool_choice"] for b in model.bindings] == ["auto", "any"]
        assert model.bindings[1]["thinking"] is None
        retry = model.calls[1]
        assert isinstance(retry[-1], HumanMessage)
        assert retry[-2].content == "The answer is 42."

    def test_the_retry_has_every_tool_so_the_task_can_go_on(self) -> None:
        """A text turn mid-task is not always the answer."""
        model = _model(
            [AIMessage(content="Let me look that up."), _lookup("q"), _end("42")],
            skip_forced=False,
            thinking=ADAPTIVE,
        )

        result = _run_thinking(model)

        names = _tool_names(model.bindings[1])
        assert {"end_execution", "lookup"} <= set(names)
        assert len(names) == len(set(names))
        assert [b["tool_choice"] for b in model.bindings] == ["auto", "any", "auto"]
        assert model.bindings[2]["thinking"] == ADAPTIVE
        assert result["structured_response"] == {"answer": "42"}

    def test_the_stalled_text_turn_is_kept_before_the_retry_answer(self) -> None:
        """Like the standard agent, which keeps it in state."""
        model = _model(
            [AIMessage(content="The answer is 42."), _end("42")],
            skip_forced=False,
            thinking=ADAPTIVE,
        )

        result = _run_thinking(model)

        replies = [m for m in result["messages"] if isinstance(m, AIMessage)]
        assert [m.content for m in replies] == ["The answer is 42.", ""]
        assert replies[1].tool_calls[0]["name"] == "end_execution"

    def test_a_stalled_turn_and_its_retry_spend_two_iterations(self) -> None:
        """The standard agent counts both turns too."""
        model = _model(
            [
                AIMessage(content="Let me look that up."),
                _lookup("a", "lookup-1"),
                _lookup("b", "lookup-2"),
                _lookup("c", "lookup-3"),
                _end("42"),
            ],
            skip_forced=False,
            thinking=ADAPTIVE,
        )

        with pytest.raises(AgentRuntimeError) as error:
            _run_thinking(model, max_iterations=3)

        assert error.value.error_info.code == "AGENT_RUNTIME.TERMINATION_MAX_ITERATIONS"
        assert len(model.calls) == 3

    def test_models_without_thinking_stay_forced(self) -> None:
        model = _model([_end("42")], skip_forced=False)

        _run_thinking(model)

        assert model.bindings[0]["tool_choice"] == "any"

    def test_thinking_models_stay_forced_unless_the_caller_opts_in(self) -> None:
        model = _model([_end("42")], skip_forced=False, thinking=ADAPTIVE)

        _run(model, unforced_tool_choice=False)

        assert model.bindings[0]["tool_choice"] == "any"

    @pytest.mark.parametrize(
        "stall",
        [
            AIMessage(content=""),
            AIMessage(
                content=[{"type": "thinking", "thinking": "hm", "signature": "s"}]
            ),
        ],
        ids=["empty", "thinking_only"],
    )
    def test_a_reply_without_text_or_tool_calls_also_gets_the_forced_retry(
        self, stall: AIMessage
    ) -> None:
        model = _model([stall, _end("42")], skip_forced=False, thinking=ADAPTIVE)

        result = _run_thinking(model)

        assert [b["tool_choice"] for b in model.bindings] == ["auto", "any"]
        assert result["structured_response"] == {"answer": "42"}

    def test_thinking_models_stay_forced_when_only_the_unforced_flag_is_on(
        self,
    ) -> None:
        """The thinking path is its own opt-in, separate from the 5.5 one."""
        model = _model([_end("42")], skip_forced=False, thinking=ADAPTIVE)

        _run(model, unforced_tool_choice=True, thinking_tool_choice=False)

        assert model.bindings[0]["tool_choice"] == "any"

    def test_disabled_thinking_stays_forced(self) -> None:
        model = _model([_end("42")], skip_forced=False, thinking={"type": "disabled"})

        _run_thinking(model)

        assert model.bindings[0]["tool_choice"] == "any"

    def test_a_retry_that_also_answers_in_text_fails_after_one_nudge(self) -> None:
        model = _model(
            [AIMessage(content=f"Thinking {n}.") for n in range(4)] + [_end("42")],
            skip_forced=False,
            thinking=ADAPTIVE,
        )

        with pytest.raises(AgentRuntimeError) as error:
            _run_thinking(model)

        assert error.value.error_info.code.endswith(
            AgentRuntimeErrorCode.LLM_INVALID_RESPONSE.value
        )
        assert [b["tool_choice"] for b in model.bindings] == [
            "auto",
            "any",
            "auto",
            "any",
        ]

    def test_skip_forced_models_stay_forced_when_only_thinking_is_opted_in(
        self,
    ) -> None:
        """Only the unforced flag decides for a model that rejects forcing: the
        thinking path's forced retry would 400 there, so it leaves the call alone."""
        model = _model([_end("42")], skip_forced=True, thinking=ADAPTIVE)

        _run_thinking(model, unforced_tool_choice=False)

        assert [b["tool_choice"] for b in model.bindings] == ["any"]

    def test_models_that_reject_forcing_never_get_the_forced_retry(self) -> None:
        """Opus 5.5 rejects a forced call even with thinking off."""
        model = _model(
            [AIMessage(content="The answer is 42."), _end("42")],
            skip_forced=True,
            thinking=ADAPTIVE,
        )

        result = _run_thinking(model, unforced_tool_choice=True)

        assert [b["tool_choice"] for b in model.bindings] == ["auto", "auto"]
        assert result["structured_response"] == {"answer": "42"}


def test_the_sync_path_unforces_and_builds_the_structured_response() -> None:
    seen: list[ModelRequest[Any]] = []

    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(request)
        return ModelResponse(result=[_end("42")])

    request = ModelRequest(
        model=_model([], skip_forced=True),
        messages=[],
        tools=[lookup],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
    )

    response = ToolChoiceMiddleware().wrap_model_call(request, handler)

    assert seen[0].response_format is None
    assert seen[0].tool_choice == "auto"
    assert response.structured_response == {"answer": "42"}


def test_the_sync_path_retries_a_thinking_text_turn_forced() -> None:
    seen: list[ModelRequest[Any]] = []
    replies = [AIMessage(content="The answer is 42."), _end("42")]

    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(request)
        return ModelResponse(result=[replies.pop(0)])

    request = ModelRequest(
        model=_model([], skip_forced=False, thinking=ADAPTIVE),
        messages=[HumanMessage(content="go")],
        tools=[lookup],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
    )

    response = ToolChoiceMiddleware(skip_forced=False, thinking=True).wrap_model_call(
        request, handler
    )

    assert [r.tool_choice for r in seen] == ["auto", "any"]
    retry_model = seen[1].model
    assert isinstance(retry_model, _Model)
    assert retry_model.thinking is None
    assert [m.content for m in response.result if isinstance(m, AIMessage)] == [
        "The answer is 42.",
        "",
    ]
    assert response.structured_response == {"answer": "42"}


class _AnthropicModel(ChatAnthropic):
    """A real ChatAnthropic; records the request body instead of sending it."""

    model_details: dict[str, Any] = {}
    payloads: list[dict[str, Any]] = []
    replies: list[AIMessage] = []

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.payloads.append(self._get_request_payload(messages, stop=stop, **kwargs))
        reply = self.replies.pop(0) if self.replies else _end("42")
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return self._generate(messages, stop=stop, **kwargs)


def test_the_anthropic_request_is_unforced_and_keeps_the_tool_cache_breakpoint() -> (
    None
):
    """The prompt caching middleware only tags the last tool if it is a BaseTool."""
    model = _AnthropicModel(
        model="claude-opus-5-5",
        api_key="unused",
        model_details={"shouldSkipForcedToolChoice": True},
        payloads=[],
    )

    _run(model)

    payload = model.payloads[0]
    assert payload["tool_choice"] == {"type": "auto"}
    assert "end_execution" in [t["name"] for t in payload["tools"]]
    assert any("cache_control" in t for t in payload["tools"])


def test_the_anthropic_requests_send_thinking_unforced_then_forced_without_it() -> None:
    """langchain_anthropic drops a forced choice when thinking is on, so the first
    request must not rely on it, and the retry must really be forced."""
    model = _AnthropicModel(
        model="claude-opus-4-8",
        api_key="unused",
        thinking=ADAPTIVE,
        max_tokens=4000,
        payloads=[],
        replies=[AIMessage(content="The answer is 42.")],
    )

    result = _run_thinking(model)

    first, retry = model.payloads
    assert first["thinking"] == ADAPTIVE
    assert first["tool_choice"]["type"] == "auto"
    assert "thinking" not in retry
    assert retry["tool_choice"]["type"] == "any"
    names = [t["name"] for t in retry["tools"]]
    assert "end_execution" in names
    assert len(names) == len(set(names))
    assert result["structured_response"] == {"answer": "42"}


def _thinking_turn() -> AIMessage:
    return AIMessage(
        content=[
            {"type": "thinking", "thinking": "12 times 3.5", "signature": "sig"},
            {"type": "text", "text": "The answer is 42."},
        ],
        response_metadata={"stop_reason": "end_turn"},
    )


def _assistant_blocks(payload: dict[str, Any]) -> list[list[str]]:
    return [
        [block["type"] for block in message["content"]]
        if isinstance(message["content"], list)
        else ["text"]
        for message in payload["messages"]
        if message["role"] == "assistant"
    ]


def test_the_forced_retry_sends_no_thinking_block_from_the_stalled_turn() -> None:
    """A thinking block on a thinking-off request is a 400."""
    model = _AnthropicModel(
        model="claude-opus-4-8",
        api_key="unused",
        thinking=ADAPTIVE,
        max_tokens=4000,
        payloads=[],
        replies=[_thinking_turn()],
    )

    _run_thinking(model)

    assert _assistant_blocks(model.payloads[1]) == [["text"]]


def test_the_next_call_replays_the_kept_turn_with_its_thinking_first() -> None:
    """With thinking back on, the assistant turn holding the tool call must start
    with the thinking block, which only the kept stalled turn carries."""
    model = _AnthropicModel(
        model="claude-opus-4-8",
        api_key="unused",
        thinking=ADAPTIVE,
        max_tokens=4000,
        payloads=[],
        replies=[_thinking_turn(), _lookup("q")],
    )

    _run_thinking(model)

    after = model.payloads[2]
    assert after["thinking"] == ADAPTIVE
    assert [m["role"] for m in after["messages"]] == [
        "user",
        "assistant",
        "assistant",
        "user",
    ]
    assert _assistant_blocks(after) == [["thinking", "text"], ["tool_use"]]


def test_a_thinking_turn_cut_off_by_its_stop_reason_fails_without_a_retry() -> None:
    """Like the standard agent: a retry would resend the whole context and could
    hide the real error behind its own."""
    model = _AnthropicModel(
        model="claude-opus-4-8",
        api_key="unused",
        thinking=ADAPTIVE,
        max_tokens=4000,
        payloads=[],
        replies=[
            AIMessage(
                content="The answer is", response_metadata={"stop_reason": "max_tokens"}
            )
        ],
    )

    with pytest.raises(ChatModelError) as error:
        _run_thinking(model)

    assert error.value.error_info.code.endswith(
        ChatModelErrorCode.UNSUCCESSFUL_STOP_REASON.value
    )
    assert len(model.payloads) == 1


def test_the_sync_path_checks_the_stop_reason_before_retrying() -> None:
    seen: list[ModelRequest[Any]] = []

    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(request)
        return ModelResponse(
            result=[
                AIMessage(
                    content="The answer is",
                    response_metadata={"stop_reason": "max_tokens"},
                )
            ]
        )

    request = ModelRequest(
        model=_AnthropicModel(
            model="claude-opus-4-8",
            api_key="unused",
            thinking=ADAPTIVE,
            max_tokens=4000,
            payloads=[],
        ),
        messages=[HumanMessage(content="go")],
        tools=[lookup],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
    )

    with pytest.raises(ChatModelError) as error:
        ToolChoiceMiddleware(skip_forced=False, thinking=True).wrap_model_call(
            request, handler
        )

    assert error.value.error_info.code.endswith(
        ChatModelErrorCode.UNSUCCESSFUL_STOP_REASON.value
    )
    assert len(seen) == 1


SUBAGENT_SCHEMA = {
    "title": "subagent_answer",
    "description": "Return the subagent's answer.",
    "type": "object",
    "properties": {"value": {"type": "string"}},
    "required": ["value"],
}


def _delegate_structured() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "args": {"description": "work", "subagent_type": "structured"},
                "id": "delegate",
            }
        ],
    )


def _subagent_answer() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "subagent_answer", "args": {"value": "7"}, "id": "sub"}],
    )


def _structured_subagent_graph(
    model: BaseChatModel,
    response_format: Any,
    *,
    thinking_tool_choice: bool,
    unforced_tool_choice: bool = False,
) -> Any:
    return create_advanced_agent(
        model=model,
        tools=[lookup],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
        subagents=[
            {
                "name": "structured",
                "description": "Answers with a value.",
                "system_prompt": "Answer.",
                "response_format": response_format,
            }
        ],
        thinking_tool_choice=thinking_tool_choice,
        unforced_tool_choice=unforced_tool_choice,
    )


def _subagent_choices(model: _Model) -> list[Any]:
    return [
        b["tool_choice"] for b in model.bindings if "subagent_answer" in _tool_names(b)
    ]


@pytest.mark.parametrize(
    "response_format",
    [ToolStrategy(SUBAGENT_SCHEMA), AutoStrategy(SUBAGENT_SCHEMA)],
    ids=["tool_strategy", "auto_strategy"],
)
@pytest.mark.parametrize(
    ("thinking_tool_choice", "subagent_choice"), [(True, "auto"), (False, "any")]
)
def test_a_subagent_with_a_response_schema_follows_the_thinking_flag(
    thinking_tool_choice: bool, subagent_choice: str, response_format: Any
) -> None:
    """A structured subagent call on a thinking model is forced unless the flag is on,
    and a forced call with thinking on is the 400 this feature avoids. The code
    interpreter's task() passes an AutoStrategy, which create_agent turns into a
    forced ToolStrategy for a model without provider structured output."""
    model = _model(
        [_delegate_structured(), _subagent_answer(), _end("42")],
        skip_forced=False,
        thinking=ADAPTIVE,
        model_name="anthropic.claude-sonnet-5",
    )
    graph = _structured_subagent_graph(
        model, response_format, thinking_tool_choice=thinking_tool_choice
    )

    result = asyncio.run(
        graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})
    )

    assert _subagent_choices(model)[0] == subagent_choice
    assert result["structured_response"] == {"answer": "42"}


@pytest.mark.parametrize(
    ("model_name", "provider_strategy"),
    [("anthropic.claude-sonnet-5", False), ("anthropic.claude-opus-4-8", True)],
)
def test_langchains_provider_strategy_check_still_answers_as_we_rely_on(
    model_name: str, provider_strategy: bool
) -> None:
    """ToolChoiceMiddleware reads an AutoStrategy through this private langchain
    helper. A langchain upgrade that renames it or changes its answers fails here."""
    model = _model([], skip_forced=False, model_name=model_name)

    assert _supports_provider_strategy(model, tools=[lookup]) is provider_strategy


@pytest.mark.parametrize(
    "factory",
    [
        SimpleNamespace(),
        SimpleNamespace(_supports_provider_strategy=lambda model: False),
    ],
    ids=["helper_removed", "helper_signature_changed"],
)
def test_an_auto_strategy_subagent_stays_forced_without_langchains_helper(
    factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the helper, an AutoStrategy call is left as create_agent builds it."""
    monkeypatch.setattr(tool_choice, "langchain_factory", factory)
    model = _model(
        [_delegate_structured(), _subagent_answer(), _end("42")],
        skip_forced=False,
        thinking=ADAPTIVE,
        model_name="anthropic.claude-sonnet-5",
    )
    graph = _structured_subagent_graph(
        model, AutoStrategy(SUBAGENT_SCHEMA), thinking_tool_choice=True
    )

    result = asyncio.run(
        graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})
    )

    assert _subagent_choices(model) == ["any"]
    assert result["structured_response"] == {"answer": "42"}


def test_a_structured_subagent_on_a_skip_forced_model_stays_forced() -> None:
    """Like the main agent: only the unforced flag decides for these models."""
    model = _model(
        [_delegate_structured(), _subagent_answer(), _end("42")],
        skip_forced=True,
        thinking=ADAPTIVE,
    )
    graph = _structured_subagent_graph(
        model, ToolStrategy(SUBAGENT_SCHEMA), thinking_tool_choice=True
    )

    asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))

    assert _subagent_choices(model) == ["any"]


def test_a_structured_subagent_that_stalls_twice_still_gets_the_nudge() -> None:
    """The subagent's ToolChoiceMiddleware sits inside its payload handler."""
    model = _model(
        [
            _delegate_structured(),
            AIMessage(content="Thinking."),
            AIMessage(content="Still thinking."),
            _subagent_answer(),
            _end("42"),
        ],
        skip_forced=False,
        thinking=ADAPTIVE,
    )
    graph = _structured_subagent_graph(
        model, ToolStrategy(SUBAGENT_SCHEMA), thinking_tool_choice=True
    )

    result = asyncio.run(
        graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})
    )

    assert _subagent_choices(model) == ["auto", "any", "auto"]
    assert result["structured_response"] == {"answer": "42"}
