"""Tests for chat/chat_model_factory.py module."""

import pytest


class TestDefaultMaxRetriesForwarding:
    """Pins ``DEFAULT_MAX_RETRIES`` to 5 and asserts the default reaches the
    ``uipath_langchain_client`` factory."""

    def test_default_max_retries_is_5(self):
        from uipath_langchain.chat.chat_model_factory import DEFAULT_MAX_RETRIES

        assert DEFAULT_MAX_RETRIES == 5

    def test_default_max_retries_forwarded_to_client_factory(self, mocker):
        from uipath_langchain.chat import chat_model_factory as outer_factory

        mock_factory = mocker.patch(
            "uipath_langchain.chat.chat_model_factory.get_chat_model_factory"
        )

        outer_factory.get_chat_model(
            "gpt-test",
            agenthub_config="cfg",
        )

        _, kwargs = mock_factory.call_args
        assert kwargs["max_retries"] == 5


class TestGetChatModelModelNotFound:
    """get_chat_model maps a discovery-miss to AgentStartupError."""

    @pytest.mark.parametrize("byo_connection_id", [None, "conn-1"])
    def test_maps_model_not_found_to_agent_startup_error(
        self, mocker, byo_connection_id
    ):
        from uipath.llm_client.utils.exceptions import ModelNotFoundError
        from uipath.runtime.errors import UiPathErrorCategory

        from uipath_langchain.agent.exceptions import (
            AgentStartupError,
            AgentStartupErrorCode,
        )
        from uipath_langchain.chat.chat_model_factory import (
            get_chat_model as dispatch_get_chat_model,
        )

        mocker.patch(
            "uipath_langchain.chat.chat_model_factory.get_chat_model_factory",
            side_effect=ModelNotFoundError("Model gpt-x not found."),
        )
        default_settings = mocker.patch(
            "uipath_langchain.chat.chat_model_factory.get_default_client_settings"
        )
        default_settings.return_value.get_available_models.return_value = [
            _hosted("gpt-5.6-luna")
        ]

        with pytest.raises(AgentStartupError) as exc_info:
            dispatch_get_chat_model(
                "gpt-x", byo_connection_id=byo_connection_id, agenthub_config="cfg"
            )

        info = exc_info.value.error_info
        assert info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.LLM_INVALID_MODEL
        )
        assert info.category == UiPathErrorCategory.DEPLOYMENT
        assert isinstance(exc_info.value.__cause__, ModelNotFoundError)
        assert ("gpt-5.6-luna" in info.detail) is (byo_connection_id is None)
        assert default_settings.called is (byo_connection_id is None)


_LICENSING = (
    "To see which UiPath-hosted models your plan includes, see "
    "https://docs.uipath.com/agents/automation-cloud/latest/user-guide/licensing"
)
_NO_LIST = (
    "The model 'gpt-x' is not available for your organization. "
    "Connect your own model (BYOM) instead. To see which UiPath-hosted models "
    "your plan includes, see "
    "https://docs.uipath.com/agents/automation-cloud/latest/user-guide/licensing"
)


def _hosted(name: str, **overrides: object) -> dict[str, object]:
    return {
        "modelName": name,
        "vendor": "OpenAi",
        "apiFlavor": None,
        "apiFlavors": ["OpenAiResponses", "OpenAiChatCompletions"],
        "capabilities": ["Chat"],
        "modelType": "RequestResponse",
        "isDeprecated": False,
        "isBlockedByPolicy": False,
        "modelSubscriptionType": "UiPathOwned",
        "byomDetails": None,
        **overrides,
    }


def _listed(names: str) -> str:
    return (
        "The model 'gpt-x' is not available for your organization. "
        f"Available models: {names} Select one of them in the agent "
        f"configuration, or connect your own model (BYOM). {_LICENSING}"
    )


class TestHostedModelNotAvailableDetail:
    """The non-BYO detail lists hosted chat models and points to BYOM."""

    def _detail(self, mocker, available_models, error=None, vendor_type=None) -> str:
        from uipath.llm_client.utils.exceptions import ModelNotFoundError

        from uipath_langchain.agent.exceptions import AgentStartupError
        from uipath_langchain.chat.chat_model_factory import (
            get_chat_model as dispatch_get_chat_model,
        )

        mocker.patch(
            "uipath_langchain.chat.chat_model_factory.get_chat_model_factory",
            side_effect=error or ModelNotFoundError("Model gpt-x not found."),
        )
        mocker.patch(
            "uipath_langchain.chat.chat_model_factory.get_default_client_settings",
            side_effect=AssertionError("default settings must not be built"),
        )
        settings = mocker.Mock()
        if isinstance(available_models, Exception):
            settings.get_available_models.side_effect = available_models
        else:
            settings.get_available_models.return_value = available_models

        with pytest.raises(AgentStartupError) as exc_info:
            dispatch_get_chat_model(
                "gpt-x",
                client_settings=settings,
                vendor_type=vendor_type,
                agenthub_config="cfg",
            )
        return exc_info.value.error_info.detail

    def test_lists_first_five_models_then_ellipsis(self, mocker):
        models = [_hosted(f"m{i}") for i in range(1, 8)]

        assert self._detail(mocker, models) == _listed("m1, m2, m3, m4, m5, ...")

    def test_lists_recorded_alpha_catalog(self, mocker):
        models = [
            _hosted("gpt-5.6-luna"),
            _hosted("gpt-6-luna", capabilities=["Chat", "Decisions"]),
            _hosted("anthropic.claude-haiku-4-5-20251001-v1:0", vendor="AwsBedrock"),
            _hosted("claude-haiku-5-5", vendor="VertexAi"),
            _hosted(
                "text-embedding-3-large",
                apiFlavors=["OpenAiEmbeddings"],
                capabilities=["Embeddings"],
            ),
            _hosted(
                "text-embedding-ada-002", apiFlavors=[], capabilities=["Embeddings"]
            ),
        ]

        assert self._detail(mocker, models) == _listed(
            "gpt-5.6-luna, gpt-6-luna, anthropic.claude-haiku-4-5-20251001-v1:0, "
            "claude-haiku-5-5."
        )

    def test_omits_entries_without_capabilities(self, mocker):
        entry = _hosted("text-embedding-3-large")
        del entry["capabilities"]

        assert self._detail(mocker, [entry, _hosted("luna")]) == _listed("luna.")

    def test_deprecated_entries_do_not_displace_current_models(self, mocker):
        retired = [
            _hosted(f"gpt-4o-2024-0{i}-13", isDeprecated=True) for i in range(1, 7)
        ]

        assert self._detail(mocker, [*retired, _hosted("luna")]) == _listed("luna.")

    def test_omits_byo_entries_without_a_hosted_counterpart(self, mocker):
        byo = {
            "modelSubscriptionType": "BYOMAdded",
            "byomDetails": {"integrationServiceConnectionId": "conn"},
        }
        models = [_hosted("byo-gpt", **byo), _hosted("byo-gpt", **byo), _hosted("luna")]

        assert self._detail(mocker, models) == _listed("luna.")

    def test_omits_blocked_and_non_request_response_entries(self, mocker):
        models = [
            _hosted("blocked", isBlockedByPolicy=True),
            _hosted("realtime", modelType="Realtime"),
            _hosted("luna"),
            _hosted("luna"),
        ]

        assert self._detail(mocker, models) == _listed("luna.")

    def test_applies_vendor_filter_case_insensitively(self, mocker):
        models = [
            _hosted("gpt-x", vendor="VertexAi"),
            _hosted("haiku", vendor="AwsBedrock"),
        ]

        assert self._detail(mocker, models, vendor_type="awsbedrock") == _listed(
            "haiku."
        )

    def test_omits_model_list_when_refresh_failed(self, mocker):
        from uipath.llm_client.utils.exceptions import ModelNotFoundError

        error = ModelNotFoundError("refreshing it failed")
        error.__cause__ = RuntimeError("discovery unavailable")

        assert self._detail(mocker, [_hosted("stale")], error=error) == _NO_LIST

    @pytest.mark.parametrize(
        "available_models",
        [
            [],
            [
                _hosted("text-embedding-3-large", capabilities=["Embeddings"]),
                _hosted("text-embedding-ada-002", capabilities=["Embeddings"]),
            ],
            RuntimeError("x"),
        ],
        ids=["empty", "only-embeddings", "fetch-fails"],
    )
    def test_omits_model_list_when_none_available(self, mocker, available_models):
        assert self._detail(mocker, available_models) == _NO_LIST
