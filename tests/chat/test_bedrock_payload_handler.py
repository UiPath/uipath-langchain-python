"""Tests for BedrockInvokePayloadHandler and BedrockConversePayloadHandler."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from tests.settings import agent_hub_dummy_settings
from uipath_langchain.chat.chat_model_factory import get_chat_model
from uipath_langchain.chat.exceptions import ChatModelError
from uipath_langchain.chat.handlers.bedrock import (
    BedrockConversePayloadHandler,
    BedrockInvokePayloadHandler,
)
from uipath_langchain.chat.thinking import thinking_rejects_forced_tool_choice

# ---------------------------------------------------------------------------
# Fake model factories
# ---------------------------------------------------------------------------


def make_invoke_model(
    model_id: str | None = None, **model_kwargs_override: object
) -> object:
    """Return a ChatBedrock-like model with optional model_kwargs + model_id."""
    model = type("FakeChatBedrock", (), {"model_kwargs": {}})()
    model.model_kwargs = model_kwargs_override
    if model_id is not None:
        model.model_id = model_id
    return model


def make_converse_model(
    model_id: str | None = None, **fields_override: object
) -> object:
    """Return a ChatBedrockConverse-like model with optional request fields + model_id."""
    model = type(
        "FakeChatBedrockConverse", (), {"additional_model_request_fields": {}}
    )()
    model.additional_model_request_fields = fields_override
    if model_id is not None:
        model.model_id = model_id
    return model


def make_thinking_invoke_model() -> object:
    return make_invoke_model(thinking={"type": "enabled"})


def make_thinking_converse_model() -> object:
    return make_converse_model(thinking={"type": "enabled"})


_CLAUDE = "anthropic.claude-sonnet-4-5-20250929-v1:0"


def discovery_entry(
    subscription: str | None, byom_details: Any = None
) -> dict[str, Any]:
    return {
        "modelName": _CLAUDE,
        "vendor": "AwsBedrock",
        "apiFlavor": "AwsBedrockConverse" if byom_details else None,
        "modelFamily": "AnthropicClaude",
        "modelSubscriptionType": subscription,
        "byomDetails": byom_details,
        "modelDetails": {},
    }


@contextmanager
def discovered(*entries: dict[str, Any]) -> Iterator[None]:
    with (
        patch.dict(os.environ, {"UIPATH_LLM_SERVICE": "agenthub"}),
        patch.object(
            type(agent_hub_dummy_settings),
            "get_available_models",
            return_value=list(entries),
        ),
    ):
        yield


# ---------------------------------------------------------------------------
# BedrockInvokePayloadHandler — get_tool_binding_kwargs
# ---------------------------------------------------------------------------


class TestBedrockInvokeGetToolBindingKwargs:
    def setup_method(self) -> None:
        self.handler = BedrockInvokePayloadHandler(make_invoke_model())  # type: ignore[arg-type]

    def test_auto_no_flags(self) -> None:
        result = self.handler.get_tool_binding_kwargs([], "auto")
        assert result == {"tool_choice": "auto"}

    def test_any_parallel_true(self) -> None:
        result = self.handler.get_tool_binding_kwargs(
            [], "any", parallel_tool_calls=True
        )
        assert result == {"tool_choice": "any"}

    def test_any_parallel_false_sets_disable_flag(self) -> None:
        result = self.handler.get_tool_binding_kwargs(
            [], "any", parallel_tool_calls=False
        )
        assert result == {"tool_choice": "any", "disable_parallel_tool_use": True}

    def test_auto_parallel_false_sets_disable_flag(self) -> None:
        result = self.handler.get_tool_binding_kwargs(
            [], "auto", parallel_tool_calls=False
        )
        assert result == {"tool_choice": "auto", "disable_parallel_tool_use": True}

    def test_strict_mode_ignored(self) -> None:
        result = self.handler.get_tool_binding_kwargs([], "auto", strict_mode=True)
        assert "strict" not in result

    def test_thinking_downgrades_any_to_auto(self) -> None:
        handler = BedrockInvokePayloadHandler(make_thinking_invoke_model())  # type: ignore[arg-type]
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "auto"

    def test_thinking_does_not_downgrade_auto(self) -> None:
        handler = BedrockInvokePayloadHandler(make_thinking_invoke_model())  # type: ignore[arg-type]
        result = handler.get_tool_binding_kwargs([], "auto")
        assert result["tool_choice"] == "auto"

    def test_thinking_emits_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        handler = BedrockInvokePayloadHandler(make_thinking_invoke_model())  # type: ignore[arg-type]
        with caplog.at_level(logging.WARNING):
            handler.get_tool_binding_kwargs([], "any")
        assert any("tool_choice" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# BedrockConversePayloadHandler — get_tool_binding_kwargs
# ---------------------------------------------------------------------------


class TestBedrockConverseGetToolBindingKwargs:
    def setup_method(self) -> None:
        self.handler = BedrockConversePayloadHandler(make_converse_model())  # type: ignore[arg-type]

    def test_auto_no_flags(self) -> None:
        result = self.handler.get_tool_binding_kwargs([], "auto")
        assert result == {"tool_choice": "auto"}

    def test_any_no_flags(self) -> None:
        result = self.handler.get_tool_binding_kwargs([], "any")
        assert result == {"tool_choice": "any"}

    def test_strict_mode_included(self) -> None:
        result = self.handler.get_tool_binding_kwargs([], "auto", strict_mode=True)
        assert result == {"tool_choice": "auto", "strict": True}

    def test_any_strict_mode_included(self) -> None:
        result = self.handler.get_tool_binding_kwargs([], "any", strict_mode=True)
        assert result == {"tool_choice": "any", "strict": True}

    def test_parallel_tool_calls_ignored(self) -> None:
        result = self.handler.get_tool_binding_kwargs(
            [], "auto", parallel_tool_calls=False
        )
        assert "disable_parallel_tool_use" not in result

    def test_thinking_downgrades_any_to_auto(self) -> None:
        handler = BedrockConversePayloadHandler(make_thinking_converse_model())  # type: ignore[arg-type]
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "auto"

    def test_thinking_does_not_downgrade_auto(self) -> None:
        handler = BedrockConversePayloadHandler(make_thinking_converse_model())  # type: ignore[arg-type]
        result = handler.get_tool_binding_kwargs([], "auto")
        assert result["tool_choice"] == "auto"

    def test_thinking_emits_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        handler = BedrockConversePayloadHandler(make_thinking_converse_model())  # type: ignore[arg-type]
        with caplog.at_level(logging.WARNING):
            handler.get_tool_binding_kwargs([], "any")
        assert any("tool_choice" in r.message for r in caplog.records)

    def test_none_omits_tool_choice(self) -> None:
        result = self.handler.get_tool_binding_kwargs([], "none")
        assert "tool_choice" not in result

    def test_none_emits_log(self, caplog: pytest.LogCaptureFixture) -> None:
        """The model can still call a tool, so say so rather than drop it silently."""
        with caplog.at_level(logging.INFO):
            self.handler.get_tool_binding_kwargs([], "none")
        assert any("tool_choice" in r.message for r in caplog.records)

    def test_auto_emits_no_log(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO):
            self.handler.get_tool_binding_kwargs([], "auto")
        assert not caplog.records


# ---------------------------------------------------------------------------
# BedrockInvokePayloadHandler — check_stop_reason
# ---------------------------------------------------------------------------


class TestBedrockInvokeCheckStopReason:
    def setup_method(self) -> None:
        self.handler = BedrockInvokePayloadHandler(make_invoke_model())  # type: ignore[arg-type]

    def test_stop_sequence_no_raise(self) -> None:
        msg = AIMessage(
            content="ok", response_metadata={"stop_reason": "stop_sequence"}
        )
        self.handler.check_stop_reason(msg)

    def test_max_tokens_raises(self) -> None:
        msg = AIMessage(content="", response_metadata={"stop_reason": "max_tokens"})
        with pytest.raises(ChatModelError):
            self.handler.check_stop_reason(msg)

    def test_refusal_raises(self) -> None:
        msg = AIMessage(content="", response_metadata={"stop_reason": "refusal"})
        with pytest.raises(ChatModelError):
            self.handler.check_stop_reason(msg)

    def test_context_window_exceeded_raises(self) -> None:
        msg = AIMessage(
            content="",
            response_metadata={"stop_reason": "model_context_window_exceeded"},
        )
        with pytest.raises(ChatModelError):
            self.handler.check_stop_reason(msg)

    def test_no_stop_reason_no_raise(self) -> None:
        msg = AIMessage(content="ok", response_metadata={})
        self.handler.check_stop_reason(msg)

    def test_converse_camel_case_key_ignored(self) -> None:
        """Invoke handler must not react to stopReason (camelCase)."""
        msg = AIMessage(content="", response_metadata={"stopReason": "max_tokens"})
        self.handler.check_stop_reason(msg)  # should not raise


# ---------------------------------------------------------------------------
# BedrockConversePayloadHandler — check_stop_reason
# ---------------------------------------------------------------------------


class TestBedrockConverseCheckStopReason:
    def setup_method(self) -> None:
        self.handler = BedrockConversePayloadHandler(make_converse_model())  # type: ignore[arg-type]

    def test_end_turn_no_raise(self) -> None:
        msg = AIMessage(content="ok", response_metadata={"stopReason": "end_turn"})
        self.handler.check_stop_reason(msg)

    def test_max_tokens_raises(self) -> None:
        msg = AIMessage(content="", response_metadata={"stopReason": "max_tokens"})
        with pytest.raises(ChatModelError):
            self.handler.check_stop_reason(msg)

    def test_guardrail_intervened_raises(self) -> None:
        msg = AIMessage(
            content="", response_metadata={"stopReason": "guardrail_intervened"}
        )
        with pytest.raises(ChatModelError):
            self.handler.check_stop_reason(msg)

    def test_content_filtered_raises(self) -> None:
        msg = AIMessage(
            content="", response_metadata={"stopReason": "content_filtered"}
        )
        with pytest.raises(ChatModelError):
            self.handler.check_stop_reason(msg)

    def test_context_window_exceeded_raises(self) -> None:
        msg = AIMessage(
            content="",
            response_metadata={"stopReason": "model_context_window_exceeded"},
        )
        with pytest.raises(ChatModelError):
            self.handler.check_stop_reason(msg)

    def test_no_stop_reason_no_raise(self) -> None:
        msg = AIMessage(content="ok", response_metadata={})
        self.handler.check_stop_reason(msg)

    def test_invoke_snake_case_key_ignored(self) -> None:
        """Converse handler must not react to stop_reason (snake_case)."""
        msg = AIMessage(content="", response_metadata={"stop_reason": "max_tokens"})
        self.handler.check_stop_reason(msg)  # should not raise


# ---------------------------------------------------------------------------
# Null-safety: thinking_enabled detection
# ---------------------------------------------------------------------------


class TestBedrockInvokeThinkingNullSafety:
    """model_kwargs or its nested values may be None — must not raise."""

    def test_model_kwargs_is_none(self) -> None:
        model = type("FakeChatBedrock", (), {})()
        model.model_kwargs = None
        handler = BedrockInvokePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"

    def test_thinking_value_is_none(self) -> None:
        model = type("FakeChatBedrock", (), {})()
        model.model_kwargs = {"thinking": None}
        handler = BedrockInvokePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"

    def test_model_kwargs_attribute_missing(self) -> None:
        model = type("FakeChatBedrock", (), {})()
        handler = BedrockInvokePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"

    def test_thinking_value_is_non_dict_truthy(self) -> None:
        model = type("FakeChatBedrock", (), {})()
        model.model_kwargs = {"thinking": "enabled"}
        handler = BedrockInvokePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"


class TestBedrockConverseThinkingNullSafety:
    """additional_model_request_fields or its nested values may be None — must not raise."""

    def test_additional_fields_is_none(self) -> None:
        model = type("FakeChatBedrockConverse", (), {})()
        model.additional_model_request_fields = None
        handler = BedrockConversePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"

    def test_thinking_value_is_none(self) -> None:
        model = type("FakeChatBedrockConverse", (), {})()
        model.additional_model_request_fields = {"thinking": None}
        handler = BedrockConversePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"

    def test_thinking_value_is_non_dict_truthy(self) -> None:
        model = type("FakeChatBedrockConverse", (), {})()
        model.additional_model_request_fields = {"thinking": "enabled"}
        handler = BedrockConversePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"

    def test_additional_fields_attribute_missing(self) -> None:
        model = type("FakeChatBedrockConverse", (), {})()
        handler = BedrockConversePayloadHandler(model)
        result = handler.get_tool_binding_kwargs([], "any")
        assert result["tool_choice"] == "any"


# ---------------------------------------------------------------------------
# Bedrock downgrades forced tool_choice whenever thinking is active — any mode,
# any version (no version check). The ReAct loop's forced-extraction fallback then
# guarantees termination. Native keeps forcing; see test_tool_binding_kwargs.py.
# ---------------------------------------------------------------------------


class TestBedrockThinkingDowngrade:
    """Any thinking mode downgrades forced 'any' -> 'auto' on both Bedrock APIs."""

    @pytest.mark.parametrize("mode", ["enabled", "adaptive"])
    def test_converse_downgrades(self, mode: str) -> None:
        handler = BedrockConversePayloadHandler(
            make_converse_model(thinking={"type": mode})  # type: ignore[arg-type]
        )
        assert handler.get_tool_binding_kwargs([], "any")["tool_choice"] == "auto"

    @pytest.mark.parametrize("mode", ["enabled", "adaptive"])
    def test_invoke_downgrades(self, mode: str) -> None:
        handler = BedrockInvokePayloadHandler(
            make_invoke_model(thinking={"type": mode})  # type: ignore[arg-type]
        )
        assert handler.get_tool_binding_kwargs([], "any")["tool_choice"] == "auto"

    def test_no_thinking_keeps_forcing(self) -> None:
        handler = BedrockConversePayloadHandler(make_converse_model())  # type: ignore[arg-type]
        assert handler.get_tool_binding_kwargs([], "any")["tool_choice"] == "any"

    def test_disabled_thinking_keeps_forcing_converse(self) -> None:
        handler = BedrockConversePayloadHandler(
            make_converse_model(thinking={"type": "disabled"})  # type: ignore[arg-type]
        )
        assert handler.get_tool_binding_kwargs([], "any")["tool_choice"] == "any"

    def test_disabled_thinking_keeps_forcing_invoke(self) -> None:
        handler = BedrockInvokePayloadHandler(
            make_invoke_model(thinking={"type": "disabled"})  # type: ignore[arg-type]
        )
        assert handler.get_tool_binding_kwargs([], "any")["tool_choice"] == "any"


class TestThinkingRejectsForcedToolChoice:
    """The downgrade predicate: forcing is rejected iff active thinking is present,
    read from whichever transport carries the thinking dict."""

    @pytest.mark.parametrize(
        "thinking_type,expected",
        [
            ("enabled", True),
            ("adaptive", True),
            ("interleaved", True),
            ("disabled", False),
        ],
    )
    def test_mode_decides_rejection(self, thinking_type: str, expected: bool) -> None:
        model = make_invoke_model(thinking={"type": thinking_type})
        assert thinking_rejects_forced_tool_choice(model) is expected

    def test_reads_native_thinking_attribute(self) -> None:
        model = type("FakeChatAnthropic", (), {"thinking": {"type": "adaptive"}})()
        assert thinking_rejects_forced_tool_choice(model) is True

    def test_reads_converse_request_fields(self) -> None:
        model = make_converse_model(thinking={"type": "enabled"})
        assert thinking_rejects_forced_tool_choice(model) is True

    def test_false_when_thinking_absent(self) -> None:
        assert thinking_rejects_forced_tool_choice(make_invoke_model()) is False

    def test_false_when_thinking_not_dict(self) -> None:
        model = make_invoke_model(thinking="enabled")
        assert thinking_rejects_forced_tool_choice(model) is False


# ---------------------------------------------------------------------------
# BedrockConversePayloadHandler — apply_prompt_caching
# ---------------------------------------------------------------------------


class TestBedrockConversePromptCaching:
    _CACHE_CONTROL = {"cache_control": {"type": "ephemeral"}}

    @pytest.mark.parametrize(
        "model_id, expected",
        [
            ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", _CACHE_CONTROL),
            ("amazon.nova-pro-v1:0", {}),
            ("meta.llama3-1-70b-instruct-v1:0", {}),
        ],
    )
    def test_marks_only_claude(self, model_id: str, expected: dict[str, Any]) -> None:
        handler = BedrockConversePayloadHandler(make_converse_model(model_id))  # type: ignore[arg-type]
        assert handler.apply_prompt_caching([])[1] == expected

    @pytest.mark.parametrize(
        "subscription, byom_details, expected",
        [
            ("UiPathOwned", None, _CACHE_CONTROL),
            (None, None, {}),
            ("BYOMReplacedLikeForLike", None, {}),
            ("BYOMAdded", {"customerModel": "arn:aws:bedrock:us-east-1:1:x/y"}, {}),
        ],
    )
    def test_only_uipath_owned_entries_get_cache_control(
        self, subscription: str | None, byom_details: Any, expected: dict[str, Any]
    ) -> None:
        with discovered(discovery_entry(subscription, byom_details)):
            model = get_chat_model(_CLAUDE, client_settings=agent_hub_dummy_settings)
            handler = BedrockConversePayloadHandler(model)
            assert handler.apply_prompt_caching([])[1] == expected

    def test_byo_connection_gets_nothing_next_to_a_uipath_owned_entry(self) -> None:
        connection_id = "6f1d2c3b-0000-0000-0000-000000000001"
        byo = discovery_entry(
            "BYOMAdded", {"integrationServiceConnectionId": connection_id}
        )
        with discovered(discovery_entry("UiPathOwned"), byo):
            model = get_chat_model(
                _CLAUDE,
                byo_connection_id=connection_id,
                client_settings=agent_hub_dummy_settings,
            )
            handler = BedrockConversePayloadHandler(model)
            assert handler.apply_prompt_caching([])[1] == {}

    def test_failed_discovery_lookup_gets_nothing(self) -> None:
        with discovered(discovery_entry("UiPathOwned")):
            model = get_chat_model(_CLAUDE, client_settings=agent_hub_dummy_settings)
        with patch.object(
            type(agent_hub_dummy_settings),
            "get_available_models",
            side_effect=RuntimeError("discovery unavailable"),
        ):
            handler = BedrockConversePayloadHandler(model)
            assert handler.apply_prompt_caching([])[1] == {}
