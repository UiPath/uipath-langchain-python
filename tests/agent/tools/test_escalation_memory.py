"""Tests for escalation memory cache check and ingest."""

import builtins
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError
from uipath.agent.models.agent import AgentEscalationResourceConfig
from uipath.platform.common._bindings import (
    GenericResourceOverwrite,
    _resource_overwrites,
)
from uipath.platform.memory import (
    EscalationMemorySearchResponse,
    FieldMatching,
    SearchMode,
)

from uipath_langchain.agent.tools.escalation_memory import (
    ESCALATION_MEMORY_STRATEGY,
    MEMORY_CACHE_HIT_METRIC,
    MEMORY_CACHE_MISS_METRIC,
    EscalationMemoryFieldSetting,
    EscalationMemoryRetriever,
    EscalationMemorySettings,
    _build_search_fields,
    _cached_result_from_search_response,
    _check_escalation_memory_cache,
    _coerce_memory_settings,
    _get_agent_memory_space_feature,
    _get_escalation_memory_folder_path,
    _get_escalation_memory_settings,
    _get_escalation_memory_space_id,
    _get_escalation_memory_space_name,
    _get_memory_space_folder_override,
    _get_user_email,
    _get_user_id,
    _ingest_escalation_memory,
    _read_value,
    _record_custom_metric,
    _resolve_memory_space_id_by_name,
    _resolve_user_id,
    _safe_len,
    _serialize_search_response_for_trace,
    _stringify_search_value,
)

USER_GUID = "a543cbbd-f3f3-4868-bccf-f5142d2d3d7e"


class _FakeSpan:
    def __init__(self, name: str, attributes: dict[str, object]) -> None:
        self.name = name
        self.attributes = dict(attributes)
        self.recorded_errors: list[BaseException] = []
        self.statuses: list[tuple[object, ...]] = []

    def set_attribute(self, name: str, value: object) -> None:
        self.attributes[name] = value

    def record_exception(self, error: BaseException) -> None:
        self.recorded_errors.append(error)

    def set_status(self, *status: object) -> None:
        self.statuses.append(status)


class _FakeSpanContext:
    def __init__(self, span: _FakeSpan) -> None:
        self.span = span

    def __enter__(self) -> _FakeSpan:
        return self.span

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeTracer:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []

    def start_as_current_span(
        self, name: str, attributes: dict[str, object] | None = None
    ) -> _FakeSpanContext:
        span = _FakeSpan(name, attributes or {})
        self.spans.append(span)
        return _FakeSpanContext(span)


def _memory_resource(**overrides: object) -> AgentEscalationResourceConfig:
    values: dict[str, object] = {
        "name": "approval",
        "description": "Request approval",
        "channels": [],
    }
    values.update(overrides)
    return AgentEscalationResourceConfig(**values)


class TestGetEscalationMemorySpaceId:
    def test_returns_none_when_disabled(self) -> None:
        resource = _memory_resource(is_agent_memory_enabled=False)
        assert _get_escalation_memory_space_id(resource) is None

    def test_returns_space_id_from_extra_field(self) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=True,
            memorySpaceId="space-abc",
        )
        assert _get_escalation_memory_space_id(resource) == "space-abc"

    def test_returns_none_when_no_space_id(self) -> None:
        resource = _memory_resource(is_agent_memory_enabled=True)
        assert _get_escalation_memory_space_id(resource) is None

    def test_returns_space_id_when_escalation_memory_enabled_in_properties(
        self,
    ) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=False,
            properties={
                "memory": {
                    "isEnabled": True,
                    "memorySpaceId": "space-from-memory-properties",
                }
            },
        )

        assert (
            _get_escalation_memory_space_id(resource) == "space-from-memory-properties"
        )

    @patch("uipath_langchain.agent.tools.escalation_memory.get_execution_folder_path")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    def test_resolves_space_id_from_agent_memory_feature(
        self,
        mock_uipath_cls: MagicMock,
        mock_get_execution_folder_path: MagicMock,
    ) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=False,
            properties={"memory": {"isEnabled": True}},
        )
        agent = SimpleNamespace(
            features=[
                {
                    "$featureType": "memorySpace",
                    "isEnabled": True,
                    "memorySpaceName": "MemorySpace",
                    "folderPath": "solution_folder",
                    "dynamicFewShotSettings": {"isEnabled": False},
                }
            ]
        )
        mock_get_execution_folder_path.return_value = "/My Workspace"
        mock_sdk = MagicMock()
        mock_sdk.memory.list.return_value = SimpleNamespace(
            value=[SimpleNamespace(id="resolved-space-id")]
        )
        mock_uipath_cls.return_value = mock_sdk

        result = _get_escalation_memory_space_id(resource, agent)

        assert result == "resolved-space-id"
        mock_sdk.memory.list.assert_called_once_with(
            filter="name eq 'MemorySpace'",
            folder_path="/My Workspace",
        )

    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    def test_resolves_agent_memory_feature_with_resource_overwrite(
        self,
        mock_uipath_cls: MagicMock,
    ) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=False,
            properties={"memory": {"isEnabled": True}},
        )
        agent = SimpleNamespace(
            features=[
                {
                    "$featureType": "memorySpace",
                    "isEnabled": True,
                    "memorySpaceName": "MemorySpace",
                    "folderPath": "solution_folder",
                    "dynamicFewShotSettings": {"isEnabled": False},
                }
            ]
        )
        mock_sdk = MagicMock()
        mock_sdk.memory.list.return_value = SimpleNamespace(
            value=[SimpleNamespace(id="resolved-space-id")]
        )
        mock_uipath_cls.return_value = mock_sdk
        token = _resource_overwrites.set(
            {
                "memorySpace.MemorySpace": GenericResourceOverwrite(
                    resource_type="memorySpace",
                    name="MemorySpace",
                    folder_path="/My Workspace/Debug_escs",
                )
            }
        )

        try:
            result = _get_escalation_memory_space_id(resource, agent)
            folder_path = _get_escalation_memory_folder_path(resource, agent)
        finally:
            _resource_overwrites.reset(token)

        assert result == "resolved-space-id"
        assert folder_path == "/My Workspace/Debug_escs"
        mock_sdk.memory.list.assert_called_once_with(
            filter="name eq 'MemorySpace'",
            folder_path="/My Workspace/Debug_escs",
        )

    def test_skips_non_memory_and_disabled_agent_features(self) -> None:
        agent = SimpleNamespace(
            features=[
                {"$featureType": "context", "memorySpaceId": "ignored-context"},
                {
                    "$featureType": "memorySpace",
                    "isEnabled": False,
                    "memorySpaceId": "ignored-disabled",
                },
                {
                    "$featureType": "memorySpace",
                    "isEnabled": True,
                    "memorySpaceId": "selected-space",
                },
            ]
        )

        feature = _get_agent_memory_space_feature(agent)

        assert feature is not None
        assert _read_value(feature, "memorySpaceId") == "selected-space"

    def test_returns_space_id_from_agent_memory_feature(self) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=False,
            properties={"memory": {"isEnabled": True}},
        )
        agent = SimpleNamespace(
            features=[
                {
                    "$featureType": "memorySpace",
                    "isEnabled": True,
                    "memorySpaceId": "feature-space-id",
                }
            ]
        )

        assert _get_escalation_memory_space_id(resource, agent) == "feature-space-id"

    def test_returns_memory_space_name_from_properties(self) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=False,
            properties={
                "memory": {
                    "isEnabled": True,
                    "memorySpaceName": "MemorySpace",
                }
            },
        )

        assert _get_escalation_memory_space_name(resource) == "MemorySpace"

    def test_returns_memory_space_name_from_agent_memory_feature(self) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=False,
            properties={"memory": {"isEnabled": True}},
        )
        agent = SimpleNamespace(
            features=[
                {
                    "$featureType": "memorySpace",
                    "isEnabled": True,
                    "memorySpaceName": "MemorySpace",
                    "dynamicFewShotSettings": {"isEnabled": False},
                }
            ]
        )

        assert _get_escalation_memory_space_name(resource, agent) == "MemorySpace"

    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    def test_space_name_resolution_returns_none_when_lookup_fails(
        self,
        mock_uipath_cls: MagicMock,
    ) -> None:
        mock_sdk = MagicMock()
        mock_sdk.memory.list.side_effect = RuntimeError("lookup failed")
        mock_uipath_cls.return_value = mock_sdk

        result = _resolve_memory_space_id_by_name("MemorySpace", "/Memory")

        assert result is None

    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    def test_space_name_resolution_returns_none_when_lookup_is_empty(
        self,
        mock_uipath_cls: MagicMock,
    ) -> None:
        mock_sdk = MagicMock()
        mock_sdk.memory.list.return_value = SimpleNamespace(value=[])
        mock_uipath_cls.return_value = mock_sdk

        result = _resolve_memory_space_id_by_name("MemorySpace", "/Memory")

        assert result is None

    def test_folder_path_returns_none_when_memory_disabled(self) -> None:
        # No properties.memory.isEnabled and no isAgentMemoryEnabled -> disabled.
        resource = _memory_resource()

        assert _get_escalation_memory_folder_path(resource) is None

    def test_space_name_returns_none_when_memory_disabled(self) -> None:
        resource = _memory_resource()

        assert _get_escalation_memory_space_name(resource) is None


class TestGetMemorySpaceFolderOverride:
    def test_returns_none_without_matching_override(self) -> None:
        token = _resource_overwrites.set(
            {
                "memorySpace.OtherSpace": GenericResourceOverwrite(
                    resource_type="memorySpace",
                    name="OtherSpace",
                    folder_path="/Other",
                )
            }
        )

        try:
            result = _get_memory_space_folder_override("MemorySpace")
        finally:
            _resource_overwrites.reset(token)

        assert result is None

    def test_returns_none_when_matching_override_has_no_folder(self) -> None:
        token = _resource_overwrites.set(
            {
                "memorySpace.MemorySpace": GenericResourceOverwrite(
                    resource_type="memorySpace",
                    name="MemorySpace",
                    folder_path="",
                )
            }
        )

        try:
            result = _get_memory_space_folder_override("MemorySpace")
        finally:
            _resource_overwrites.reset(token)

        assert result is None


class TestGetEscalationMemorySettings:
    def test_returns_none_when_disabled(self) -> None:
        resource = _memory_resource(is_agent_memory_enabled=False)
        assert _get_escalation_memory_settings(resource) is None

    def test_returns_none_when_memory_properties_missing(self) -> None:
        resource = _memory_resource(is_agent_memory_enabled=True, properties={})
        assert _get_escalation_memory_settings(resource) is None

    def test_returns_typed_settings_from_properties(self) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=True,
            properties={
                "memory": {
                    "threshold": 0.7,
                    "searchMode": "Semantic",
                    "fieldSettings": [{"name": "question", "weight": 0.4}],
                }
            },
        )

        settings = _get_escalation_memory_settings(resource)

        assert settings is not None
        assert settings.threshold == 0.7
        assert settings.search_mode.value == "Semantic"
        assert settings.field_settings == [
            EscalationMemoryFieldSetting(name="question", weight=0.4)
        ]

    def test_returns_settings_when_escalation_memory_enabled_in_properties(
        self,
    ) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=False,
            properties={
                "memory": {
                    "isEnabled": True,
                    "threshold": 0.8,
                    "searchMode": "hybrid",
                    "fieldSettings": [{"name": "request_details", "weight": 1}],
                }
            },
        )

        settings = _get_escalation_memory_settings(resource)

        assert settings is not None
        assert settings.threshold == 0.8
        assert settings.search_mode.value == "Hybrid"
        assert settings.field_settings == [
            EscalationMemoryFieldSetting(name="request_details", weight=1)
        ]

    def test_normalizes_semantic_search_mode(self) -> None:
        settings = EscalationMemorySettings(searchMode="semantic")

        assert settings.search_mode.value == "Semantic"

    def test_field_matching_defaults_to_or_when_omitted(self) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=True,
            properties={
                "memory": {
                    "threshold": 0.8,
                    "searchMode": "hybrid",
                    "fieldSettings": [{"name": "customerAccount", "weight": 1}],
                }
            },
        )

        settings = _get_escalation_memory_settings(resource)

        assert settings is not None
        assert settings.field_matching is FieldMatching.Or

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("or", FieldMatching.Or),
            ("and", FieldMatching.And),
            ("Or", FieldMatching.Or),
            ("And", FieldMatching.And),
            ("AND", FieldMatching.And),
            (FieldMatching.And, FieldMatching.And),
        ],
    )
    def test_reads_field_matching_from_studio_web_json(
        self, raw: str | FieldMatching, expected: FieldMatching
    ) -> None:
        resource = _memory_resource(
            is_agent_memory_enabled=True,
            properties={
                "memory": {
                    "threshold": 0.8,
                    "searchMode": "hybrid",
                    "fieldSettings": [],
                    "fieldMatching": raw,
                }
            },
        )

        settings = _get_escalation_memory_settings(resource)

        assert settings is not None
        assert settings.field_matching is expected

    def test_rejects_unknown_field_matching(self) -> None:
        with pytest.raises(ValidationError):
            EscalationMemorySettings(fieldMatching="xor")


class TestGetUserEmail:
    def test_extracts_email_from_supported_shapes(self) -> None:
        assert _get_user_email(None) is None
        assert (
            _get_user_email({"emailAddress": "dict@example.com"}) == "dict@example.com"
        )
        assert _get_user_email({"email": "email@example.com"}) == "email@example.com"
        assert _get_user_email({"Email": "pascal@example.com"}) == "pascal@example.com"
        assert _get_user_email({"userName": "user@example.com"}) == "user@example.com"
        assert _get_user_email({"name": "Reviewer"}) is None
        assert (
            _get_user_email(SimpleNamespace(emailAddress="object@example.com"))
            == "object@example.com"
        )


class TestGetUserId:
    def test_extracts_user_id_from_supported_shapes(self) -> None:
        assert _get_user_id(None) is None
        assert _get_user_id({"identifier": USER_GUID}) == USER_GUID
        assert (
            _get_user_id({"identifier": "aad|cef1337c-3456-4ae9-81c9-30d033dc2bef"})
            is None
        )
        assert _get_user_id({"id": "dict-id"}) is None
        assert _get_user_id({"id": 4753819}) is None
        assert _get_user_id({"id": "4753819"}) is None
        assert _get_user_id({"userId": USER_GUID}) == USER_GUID
        assert _get_user_id({"userGlobalId": USER_GUID.upper()}) == USER_GUID
        assert _get_user_id(SimpleNamespace(identifier=USER_GUID)) == USER_GUID


class TestResolveUserId:
    @pytest.mark.asyncio
    async def test_returns_existing_user_id_without_api_call(self) -> None:
        assert await _resolve_user_id({"identifier": USER_GUID}) == USER_GUID

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPathConfig")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_resolves_email_to_guid_identifier(
        self,
        mock_uipath_cls: MagicMock,
        mock_config: MagicMock,
    ) -> None:
        mock_config.organization_id = "org-123"
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {"email": "reviewer@example.com", "identifier": USER_GUID}
        ]
        mock_sdk = MagicMock()
        mock_sdk.api_client.request_async = AsyncMock(return_value=mock_response)
        mock_uipath_cls.return_value = mock_sdk

        result = await _resolve_user_id(
            {"emailAddress": "reviewer@example.com", "id": 4753819}
        )

        assert result == USER_GUID
        mock_sdk.api_client.request_async.assert_awaited_once_with(
            "GET",
            "/identity_/api/Directory/Search/org-123",
            scoped="org",
            params={
                "startsWith": "reviewer@example.com",
                "sourceFilter": ["directoryUsers", "localUsers"],
            },
        )

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPathConfig")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_ignores_directory_identifier_that_is_not_guid(
        self,
        mock_uipath_cls: MagicMock,
        mock_config: MagicMock,
    ) -> None:
        mock_config.organization_id = "org-123"
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {
                "email": "reviewer@example.com",
                "identifier": "aad|cef1337c-3456-4ae9-81c9-30d033dc2bef",
            }
        ]
        mock_sdk = MagicMock()
        mock_sdk.api_client.request_async = AsyncMock(return_value=mock_response)
        mock_uipath_cls.return_value = mock_sdk

        result = await _resolve_user_id({"emailAddress": "reviewer@example.com"})

        assert result is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPathConfig")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_skips_directory_entries_for_different_email(
        self,
        mock_uipath_cls: MagicMock,
        mock_config: MagicMock,
    ) -> None:
        mock_config.organization_id = "org-123"
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {"email": "other@example.com", "identifier": USER_GUID}
        ]
        mock_sdk = MagicMock()
        mock_sdk.api_client.request_async = AsyncMock(return_value=mock_response)
        mock_uipath_cls.return_value = mock_sdk

        result = await _resolve_user_id({"emailAddress": "reviewer@example.com"})

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_user_has_no_email(self) -> None:
        assert await _resolve_user_id({"displayName": "Reviewer"}) is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPathConfig")
    async def test_returns_none_when_organization_id_is_missing(
        self,
        mock_config: MagicMock,
    ) -> None:
        mock_config.organization_id = None

        result = await _resolve_user_id({"emailAddress": "reviewer@example.com"})

        assert result is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPathConfig")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_returns_none_when_directory_lookup_fails(
        self,
        mock_uipath_cls: MagicMock,
        mock_config: MagicMock,
    ) -> None:
        mock_config.organization_id = "org-123"
        mock_sdk = MagicMock()
        mock_sdk.api_client.request_async = AsyncMock(
            side_effect=RuntimeError("directory unavailable")
        )
        mock_uipath_cls.return_value = mock_sdk

        result = await _resolve_user_id({"emailAddress": "reviewer@example.com"})

        assert result is None


class TestCheckEscalationMemoryCache:
    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory._record_custom_metric")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_returns_cached_answer(
        self, mock_uipath_cls: MagicMock, mock_record_metric: MagicMock
    ) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk

        cached_answer = MagicMock()
        cached_answer.output = {"action": "approve", "reason": "meets criteria"}
        cached_answer.outcome = "approved"

        mock_match = MagicMock()
        mock_match.answer = cached_answer

        mock_response = MagicMock()
        mock_response.results = [mock_match]
        mock_sdk.memory.escalation_search_async = AsyncMock(return_value=mock_response)

        result = await _check_escalation_memory_cache(
            "space-123", {"Content": "Is the sky blue?"}
        )

        assert result is not None
        assert result.output == {"action": "approve", "reason": "meets criteria"}
        assert result.outcome == "approved"
        mock_record_metric.assert_called_once_with(MEMORY_CACHE_HIT_METRIC, "space-123")

    @pytest.mark.asyncio
    async def test_retriever_search_succeeds_without_opentelemetry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original_import = builtins.__import__

        def import_without_otel(
            name: str,
            globals: dict[str, Any] | None = None,
            locals: dict[str, Any] | None = None,
            fromlist: tuple[str, ...] = (),
            level: int = 0,
        ) -> Any:
            if name == "opentelemetry":
                raise ImportError("opentelemetry unavailable")
            return original_import(name, globals, locals, fromlist, level)

        mock_sdk = MagicMock()
        mock_sdk.memory.escalation_search_async = AsyncMock(
            return_value={
                "results": [
                    {
                        "answer": {
                            "output": {"approved": True},
                            "outcome": "approved",
                        }
                    }
                ]
            }
        )
        monkeypatch.setattr(builtins, "__import__", import_without_otel)

        result = await EscalationMemoryRetriever(
            "space-123",
            uipath_sdk=mock_sdk,
        ).aretrieve({"Content": "Is the sky blue?"})

        assert result is not None
        assert result.output == {"approved": True}
        assert result.outcome == "approved"

    @pytest.mark.asyncio
    async def test_adds_memory_lookup_spans(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry import trace

        from uipath_langchain.agent.tools import escalation_memory

        fake_tracer = _FakeTracer()
        tracer_names: list[str] = []

        def get_tracer(name: str) -> _FakeTracer:
            tracer_names.append(name)
            return fake_tracer

        mock_sdk = MagicMock()
        mock_sdk.memory.escalation_search_async = AsyncMock(
            return_value={
                "results": [
                    {
                        "answer": {
                            "output": {
                                "action": "approve",
                                "reason": "meets criteria",
                            },
                            "outcome": "approved",
                        }
                    }
                ]
            }
        )
        mock_record_metric = MagicMock()
        monkeypatch.setattr(trace, "get_tracer", get_tracer)
        monkeypatch.setattr(
            escalation_memory, "UiPath", MagicMock(return_value=mock_sdk)
        )
        monkeypatch.setattr(
            escalation_memory,
            "_record_custom_metric",
            mock_record_metric,
        )

        result = await _check_escalation_memory_cache(
            "space-123",
            {"Content": "Is the sky blue?"},
            folder_path="/Memory/Folder",
            memory_space_name="MemorySpace",
        )

        assert result is not None
        # A single "Memory lookup" span; no "applyDynamicFewShot" child —
        # the Studio UI renders that span type with the episodic feedback
        # renderer, which cannot display escalation results.
        assert [span.name for span in fake_tracer.spans] == [
            "Find previous memories",
        ]
        assert tracer_names == ["uipath_langchain.memory"]
        (lookup_span,) = fake_tracer.spans
        assert lookup_span.attributes["openinference.span.kind"] == "agentMemoryLookup"
        assert lookup_span.attributes["type"] == "agentMemoryLookup"
        assert lookup_span.attributes["span_type"] == "agentMemoryLookup"
        assert lookup_span.attributes["uipath.custom_instrumentation"] is True
        assert lookup_span.attributes["memorySpaceName"] == "MemorySpace"
        assert lookup_span.attributes["memorySpaceId"] == "space-123"
        assert lookup_span.attributes["strategy"] == ESCALATION_MEMORY_STRATEGY
        assert lookup_span.attributes["fromMemory"] is True
        assert lookup_span.attributes["memoryItemsMatched"] == 1
        assert lookup_span.attributes["result"] == json.dumps(
            {
                "output": {
                    "action": "approve",
                    "reason": "meets criteria",
                },
                "outcome": "approved",
            }
        )
        request_payload = json.loads(str(lookup_span.attributes["request"]))
        assert request_payload["fields"][0]["keyPath"] == [
            "escalation-input",
            "Content",
        ]
        assert request_payload["fields"][0]["value"] == "Is the sky blue?"
        assert request_payload["definitionSystemPrompt"] == ""
        response_payload = json.loads(str(lookup_span.attributes["response"]))
        assert response_payload["results"][0]["answer"]["outcome"] == "approved"
        mock_record_metric.assert_called_once_with(MEMORY_CACHE_HIT_METRIC, "space-123")

    @pytest.mark.asyncio
    async def test_adds_memory_lookup_spans_on_cache_miss(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry import trace

        from uipath_langchain.agent.tools import escalation_memory

        fake_tracer = _FakeTracer()
        tracer_names: list[str] = []

        def get_tracer(name: str) -> _FakeTracer:
            tracer_names.append(name)
            return fake_tracer

        mock_sdk = MagicMock()
        mock_sdk.memory.escalation_search_async = AsyncMock(
            return_value={"results": []}
        )
        mock_record_metric = MagicMock()
        monkeypatch.setattr(trace, "get_tracer", get_tracer)
        monkeypatch.setattr(
            escalation_memory, "UiPath", MagicMock(return_value=mock_sdk)
        )
        monkeypatch.setattr(
            escalation_memory,
            "_record_custom_metric",
            mock_record_metric,
        )

        result = await _check_escalation_memory_cache(
            "space-123",
            {"Content": "Is the sky blue?"},
            folder_path="/Memory/Folder",
            memory_space_name="MemorySpace",
        )

        assert result is None
        assert tracer_names == ["uipath_langchain.memory"]
        (lookup_span,) = fake_tracer.spans
        assert lookup_span.attributes["memoryItemsMatched"] == 0
        assert lookup_span.attributes["memorySpaceName"] == "MemorySpace"
        assert lookup_span.attributes["strategy"] == ESCALATION_MEMORY_STRATEGY
        assert lookup_span.attributes["fromMemory"] is False
        assert "result" not in lookup_span.attributes
        request_payload = json.loads(str(lookup_span.attributes["request"]))
        assert request_payload["fields"][0]["value"] == "Is the sky blue?"
        response_payload = json.loads(str(lookup_span.attributes["response"]))
        assert response_payload == {"results": []}
        mock_record_metric.assert_called_once_with(
            MEMORY_CACHE_MISS_METRIC, "space-123"
        )

    @pytest.mark.asyncio
    async def test_sets_memory_lookup_spans_to_error_on_search_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry import trace

        fake_tracer = _FakeTracer()
        mock_sdk = MagicMock()
        mock_sdk.memory.escalation_search_async = AsyncMock(
            side_effect=RuntimeError("search down")
        )
        monkeypatch.setattr(trace, "get_tracer", lambda _name: fake_tracer)

        with pytest.raises(RuntimeError, match="search down"):
            await EscalationMemoryRetriever(
                "space-123",
                memory_space_name="MemorySpace",
                uipath_sdk=mock_sdk,
            ).aretrieve({"Content": "Is the sky blue?"})

        (lookup_span,) = fake_tracer.spans
        expected_status = (trace.StatusCode.ERROR, "RuntimeError('search down')")
        assert lookup_span.statuses == [expected_status]

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory._record_custom_metric")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_returns_cached_answer_when_sdk_response_has_string_answer(
        self, mock_uipath_cls: MagicMock, mock_record_metric: MagicMock
    ) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        mock_sdk.memory.escalation_search_async = AsyncMock(
            return_value=EscalationMemorySearchResponse.model_validate(
                {
                    "results": [
                        {
                            "answer": '{"Output": {"approved": true}, "Outcome": "approved"}'
                        }
                    ]
                }
            )
        )
        mock_sdk.memory.request_async = AsyncMock()

        result = await _check_escalation_memory_cache(
            "space-123",
            {"Content": "Is the sky blue?"},
            folder_path="/Memory/Folder",
        )

        assert result is not None
        assert result.output == {"approved": True}
        assert result.outcome == "approved"
        mock_sdk.memory.request_async.assert_not_awaited()
        mock_record_metric.assert_called_once_with(MEMORY_CACHE_HIT_METRIC, "space-123")

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory._record_custom_metric")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_falls_back_to_raw_search_when_sdk_rejects_answer(
        self, mock_uipath_cls: MagicMock, mock_record_metric: MagicMock
    ) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        validation_error: Exception | None = None
        try:
            EscalationMemorySearchResponse.model_validate(
                {"results": [{"answer": "not json"}]}
            )
        except Exception as error:
            validation_error = error
        assert validation_error is not None
        mock_sdk.memory.escalation_search_async = AsyncMock(
            side_effect=validation_error
        )
        mock_sdk.memory._escalation_search_spec.return_value = SimpleNamespace(
            method="POST",
            endpoint="/llmopstenant_/api/Memory/space-123/search",
            headers={"x-uipath-folderkey": "folder-key"},
        )
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"answer": '{"output": {"approved": true}, "outcome": "approved"}'}
            ]
        }
        mock_sdk.memory.request_async = AsyncMock(return_value=mock_response)

        result = await _check_escalation_memory_cache(
            "space-123",
            {"Content": "Is the sky blue?"},
            folder_path="/Memory/Folder",
        )

        assert result is not None
        assert result.output == {"approved": True}
        assert result.outcome == "approved"
        mock_sdk.memory.request_async.assert_awaited_once()
        sent_body = mock_sdk.memory.request_async.await_args.kwargs["json"]
        assert sent_body["memoryType"] == 1
        assert sent_body["fields"][0]["value"] == "Is the sky blue?"
        mock_record_metric.assert_called_once_with(MEMORY_CACHE_HIT_METRIC, "space-123")

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory._record_custom_metric")
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_returns_none_on_empty_results(
        self, mock_uipath_cls: MagicMock, mock_record_metric: MagicMock
    ) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        mock_response = MagicMock()
        mock_response.results = []
        mock_sdk.memory.escalation_search_async = AsyncMock(return_value=mock_response)

        result = await _check_escalation_memory_cache("space-123", {"key": "val"})
        assert result is None
        mock_record_metric.assert_called_once_with(
            MEMORY_CACHE_MISS_METRIC, "space-123"
        )

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_returns_none_on_failure(self, mock_uipath_cls: MagicMock) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        mock_sdk.memory.escalation_search_async = AsyncMock(
            side_effect=Exception("fail")
        )

        result = await _check_escalation_memory_cache("space-123", {"key": "val"})
        assert result is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory._record_custom_metric")
    async def test_treats_empty_search_fields_as_cache_miss(
        self, mock_record_metric: MagicMock
    ) -> None:
        result = await _check_escalation_memory_cache("space-123", {})

        assert result is None
        mock_record_metric.assert_called_once_with(
            MEMORY_CACHE_MISS_METRIC, "space-123"
        )

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory._record_custom_metric")
    async def test_treats_unmatched_configured_fields_as_cache_miss(
        self, mock_record_metric: MagicMock
    ) -> None:
        settings = EscalationMemorySettings(
            fieldSettings=[{"name": "other", "weight": 1.0}]
        )

        result = await _check_escalation_memory_cache(
            "space-123",
            {"key": "val"},
            memory_settings=settings,
        )

        assert result is None
        mock_record_metric.assert_called_once_with(
            MEMORY_CACHE_MISS_METRIC, "space-123"
        )

    def test_search_response_without_answer_is_cache_miss(self) -> None:
        result = _cached_result_from_search_response({"results": [{}]})

        assert result is None

    def test_search_response_with_invalid_json_answer_is_cache_miss(self) -> None:
        result = _cached_result_from_search_response(
            {"results": [{"answer": "not-json"}]}
        )

        assert result is None

    def test_search_response_without_output_is_cache_miss(self) -> None:
        result = _cached_result_from_search_response(
            {"results": [{"answer": {"outcome": "approved"}}]}
        )

        assert result is None


class TestBuildSearchFields:
    def test_search_settings_preserve_enum_search_mode(self) -> None:
        settings = EscalationMemorySettings(searchMode=SearchMode.Semantic)

        assert settings.search_mode is SearchMode.Semantic

    def test_search_mode_validator_returns_unknown_values(self) -> None:
        assert EscalationMemorySettings._normalize_search_mode("keyword") == "keyword"

    @pytest.mark.parametrize(
        ("field_matching", "expected"),
        [(FieldMatching.Or, "Or"), (FieldMatching.And, "And")],
    )
    def test_search_request_sends_field_matching_under_settings(
        self, field_matching: FieldMatching, expected: str
    ) -> None:
        retriever = EscalationMemoryRetriever(
            "space-123",
            memory_settings=EscalationMemorySettings(fieldMatching=field_matching),
        )

        request = retriever._build_search_request({"keep": "value"})
        body = request.model_dump(by_alias=True, exclude_none=True, mode="json")

        assert request.settings.result_count == 1
        assert body["settings"]["fieldMatching"] == expected

    def test_search_request_defaults_field_matching_to_or(self) -> None:
        request = EscalationMemoryRetriever("space-123")._build_search_request(
            {"keep": "value"}
        )

        assert request.settings.field_matching is FieldMatching.Or

    def test_search_request_includes_required_definition_prompt(self) -> None:
        request = EscalationMemoryRetriever("space-123")._build_search_request(
            {"keep": "value"}
        )

        assert request.definition_system_prompt == ""
        assert (
            request.model_dump(by_alias=True, exclude_none=True)[
                "definitionSystemPrompt"
            ]
            == ""
        )

    def test_filters_empty_and_unconfigured_fields(self) -> None:
        settings = EscalationMemorySettings(
            fieldSettings=[
                {"name": "keep", "weight": 0.25},
                {"name": "empty", "weight": 1.0},
            ]
        )

        fields = _build_search_fields(
            {
                "keep": {"answer": True},
                "empty": None,
                "ignored": "value",
            },
            settings,
        )

        assert len(fields) == 1
        assert fields[0].key_path == ["escalation-input", "keep"]
        assert fields[0].value == '{"answer": true}'
        assert fields[0].settings.weight == 0.25

    @pytest.mark.parametrize(
        ("value", "same_value_text", "similar_text"),
        [
            (True, "True", "true"),
            (False, "False", "false"),
            (500.0, "500.0", "500.0"),
            (["b", "a"], '["b", "a"]', '["b", "a"]'),
            ({"b": 1, "a": True}, '{"b": 1, "a": true}', '{"a": true, "b": 1}'),
            ("48213377", "48213377", "48213377"),
        ],
    )
    def test_same_value_is_searched_with_the_saved_text(
        self, value: Any, same_value_text: str, similar_text: str
    ) -> None:
        def search_text(threshold: float, field_threshold: float | None) -> str:
            settings = EscalationMemorySettings.model_validate(
                {
                    "threshold": threshold,
                    "fieldSettings": [
                        {"name": "arg", "weight": 1, "threshold": field_threshold}
                    ],
                }
            )
            return _build_search_fields({"arg": value}, settings)[0].value

        assert search_text(0.8, 1.0) == same_value_text
        assert search_text(1.0, None) == same_value_text
        assert search_text(0.8, None) == similar_text
        assert search_text(1.0, 0.8) == similar_text

    def test_field_threshold_reaches_the_search_request(self) -> None:
        memory = {
            "isEnabled": True,
            "threshold": 0.8,
            "searchMode": "hybrid",
            "fieldMatching": "and",
            "fieldSettings": [
                {"id": "1", "name": "question", "weight": 1},
                {"id": "2", "name": "policyNumber", "weight": 1, "threshold": 1},
            ],
        }

        request = EscalationMemoryRetriever(
            "space-123", memory_settings=EscalationMemorySettings.model_validate(memory)
        )._build_search_request(
            {"question": "Who is the holder?", "policyNumber": "48213377"}
        )

        payload = request.model_dump(mode="json", by_alias=True, exclude_none=True)
        assert payload["settings"]["threshold"] == 0.8
        assert payload["settings"]["fieldMatching"] == "And"
        assert [field["settings"] for field in payload["fields"]] == [
            {"weight": 1.0},
            {"weight": 1.0, "threshold": 1.0},
        ]

    @pytest.mark.parametrize("arguments", [{}, {"policyNumber": None}])
    @pytest.mark.parametrize(
        ("field_matching", "threshold", "searches"),
        [("and", 1, False), ("and", 0.9, True), ("and", None, True), ("or", 1, True)],
    )
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_empty_argument_that_must_be_the_same_skips_the_search(
        self,
        mock_uipath_cls: MagicMock,
        field_matching: str,
        threshold: float | None,
        searches: bool,
        arguments: dict[str, Any],
    ) -> None:
        search_async = AsyncMock(return_value={"results": []})
        mock_uipath_cls.return_value.memory.escalation_search_async = search_async
        settings = EscalationMemorySettings.model_validate(
            {
                "fieldMatching": field_matching,
                "fieldSettings": [
                    {"name": "question"},
                    {"name": "policyNumber", "threshold": threshold},
                ],
            }
        )

        result = await _check_escalation_memory_cache(
            "space-123",
            {"question": "Who is the holder?", **arguments},
            memory_settings=settings,
        )

        assert result is None
        assert search_async.await_count == (1 if searches else 0)


class TestIngestEscalationMemory:
    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_calls_ingest(self, mock_uipath_cls: MagicMock) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        mock_sdk.memory.escalation_ingest_async = AsyncMock()

        await _ingest_escalation_memory(
            "space-123",
            answer='{"approved": true}',
            attributes='{"input": "test"}',
            parent_span_id="abc123",
            trace_id="def456",
            user_id=USER_GUID,
        )

        mock_sdk.memory.escalation_ingest_async.assert_called_once()
        request = mock_sdk.memory.escalation_ingest_async.call_args.kwargs["request"]
        assert request.span_id == "abc123"
        assert request.trace_id == "def456"
        assert request.user_id == USER_GUID

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_calls_ingest_without_user_id(
        self, mock_uipath_cls: MagicMock
    ) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        mock_sdk.memory.escalation_ingest_async = AsyncMock()

        await _ingest_escalation_memory(
            "space-123",
            answer='{"approved": true}',
            attributes='{"input": "test"}',
            parent_span_id="abc123",
            trace_id="def456",
        )

        request = mock_sdk.memory.escalation_ingest_async.call_args.kwargs["request"]
        assert request.user_id is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_calls_ingest_without_invalid_user_id(
        self, mock_uipath_cls: MagicMock
    ) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        mock_sdk.memory.escalation_ingest_async = AsyncMock()

        await _ingest_escalation_memory(
            "space-123",
            answer='{"approved": true}',
            attributes='{"input": "test"}',
            parent_span_id="abc123",
            trace_id="def456",
            user_id="aad|cef1337c-3456-4ae9-81c9-30d033dc2bef",
        )

        request = mock_sdk.memory.escalation_ingest_async.call_args.kwargs["request"]
        assert request.user_id is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.escalation_memory.UiPath")
    async def test_graceful_on_failure(self, mock_uipath_cls: MagicMock) -> None:
        mock_sdk = MagicMock()
        mock_uipath_cls.return_value = mock_sdk
        mock_sdk.memory.escalation_ingest_async = AsyncMock(
            side_effect=Exception("fail")
        )

        # Should not raise
        await _ingest_escalation_memory(
            "space-123",
            answer="yes",
            attributes="{}",
            parent_span_id="abc123",
            trace_id="def456",
            user_id="reviewer@example.com",
        )

    @pytest.mark.asyncio
    async def test_adds_memory_write_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry import trace

        from uipath_langchain.agent.tools import escalation_memory

        fake_tracer = _FakeTracer()
        tracer_names: list[str] = []

        def get_tracer(name: str) -> _FakeTracer:
            tracer_names.append(name)
            return fake_tracer

        mock_sdk = MagicMock()
        mock_sdk.memory.escalation_ingest_async = AsyncMock()
        monkeypatch.setattr(trace, "get_tracer", get_tracer)
        monkeypatch.setattr(
            escalation_memory, "UiPath", MagicMock(return_value=mock_sdk)
        )

        await _ingest_escalation_memory(
            "space-123",
            answer='{"approved": true}',
            attributes='{"input": "test"}',
            parent_span_id="abc123",
            trace_id="def456",
            user_id=USER_GUID,
            memory_space_name="MemorySpace",
        )

        assert tracer_names == ["uipath_langchain.memory"]
        assert [span.name for span in fake_tracer.spans] == ["Save escalation memory"]
        (write_span,) = fake_tracer.spans
        assert write_span.attributes["openinference.span.kind"] == "agentMemoryStore"
        assert write_span.attributes["type"] == "agentMemoryStore"
        assert write_span.attributes["span_type"] == "agentMemoryStore"
        assert write_span.attributes["uipath.custom_instrumentation"] is True
        assert write_span.attributes["memorySpaceName"] == "MemorySpace"
        assert write_span.attributes["memorySpaceId"] == "space-123"
        assert write_span.attributes["strategy"] == ESCALATION_MEMORY_STRATEGY
        assert write_span.attributes["fromMemory"] is False
        assert write_span.attributes["savedToMemory"] is True
        # "inputs" captures what was saved as a JSON string the exporter
        # parses back into an object; the Studio UI shows inputs/outputs
        # in the Results tab of "agentMemoryStore" spans.
        saved_inputs = write_span.attributes["inputs"]
        assert isinstance(saved_inputs, str)
        saved = json.loads(saved_inputs)
        assert saved["answer"] == '{"approved": true}'
        assert saved["attributes"] == '{"input": "test"}'
        assert json.loads(str(write_span.attributes["outputs"])) == {
            "savedToMemory": True
        }

    @pytest.mark.asyncio
    async def test_sets_memory_write_span_to_error_on_ingest_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry import trace

        from uipath_langchain.agent.tools import escalation_memory

        fake_tracer = _FakeTracer()
        monkeypatch.setattr(trace, "get_tracer", lambda _name: fake_tracer)
        error = Exception("fail")
        mock_sdk = MagicMock()
        mock_sdk.memory.escalation_ingest_async = AsyncMock(side_effect=error)
        monkeypatch.setattr(
            escalation_memory, "UiPath", MagicMock(return_value=mock_sdk)
        )

        # Should swallow the error so a failed ingest never breaks the run.
        await _ingest_escalation_memory(
            "space-123",
            answer="yes",
            attributes="{}",
            parent_span_id="abc123",
            trace_id="def456",
        )

        (write_span,) = fake_tracer.spans
        assert write_span.attributes["savedToMemory"] is False
        assert json.loads(str(write_span.attributes["outputs"])) == {
            "savedToMemory": False
        }
        assert write_span.recorded_errors == [error]
        assert write_span.statuses

    @pytest.mark.asyncio
    async def test_ingest_succeeds_without_opentelemetry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from uipath_langchain.agent.tools import escalation_memory

        original_import = builtins.__import__

        def import_without_otel(
            name: str,
            globals: dict[str, Any] | None = None,
            locals: dict[str, Any] | None = None,
            fromlist: tuple[str, ...] = (),
            level: int = 0,
        ) -> Any:
            if name == "opentelemetry":
                raise ImportError("opentelemetry unavailable")
            return original_import(name, globals, locals, fromlist, level)

        mock_sdk = MagicMock()
        mock_sdk.memory.escalation_ingest_async = AsyncMock()
        monkeypatch.setattr(builtins, "__import__", import_without_otel)
        monkeypatch.setattr(
            escalation_memory, "UiPath", MagicMock(return_value=mock_sdk)
        )

        # The ingest must still run when tracing is unavailable (no-op span).
        await _ingest_escalation_memory(
            "space-123",
            answer='{"approved": true}',
            attributes='{"input": "test"}',
            parent_span_id="abc123",
            trace_id="def456",
            user_id=USER_GUID,
        )

        mock_sdk.memory.escalation_ingest_async.assert_called_once()


class TestEscalationMemoryUtilities:
    def test_serialize_search_response_for_trace_uses_model_dump(self) -> None:
        class SearchResponse(BaseModel):
            model_config = ConfigDict(populate_by_name=True)

            system_prompt_injection: str = ""

        payload = _serialize_search_response_for_trace(
            SearchResponse(system_prompt_injection="cached")
        )

        assert json.loads(payload) == {"system_prompt_injection": "cached"}

    def test_safe_len_returns_zero_when_len_fails(self) -> None:
        class BadLen:
            def __len__(self) -> int:
                raise RuntimeError("len unavailable")

        assert _safe_len(BadLen()) == 0

    def test_record_custom_metric_creates_and_reuses_counter(self, monkeypatch) -> None:
        from opentelemetry import metrics, trace

        counters: list[tuple[str, int, dict[str, str]]] = []
        events: list[tuple[str, dict[str, object]]] = []

        class Counter:
            def __init__(self, name: str) -> None:
                self.name = name

            def add(self, value: int, attributes: dict[str, str]) -> None:
                counters.append((self.name, value, attributes))

        class Meter:
            def __init__(self) -> None:
                self.created: list[str] = []

            def create_counter(self, name: str) -> Counter:
                self.created.append(name)
                return Counter(name)

        class Span:
            def is_recording(self) -> bool:
                return True

            def add_event(self, name: str, attributes: dict[str, object]) -> None:
                events.append((name, attributes))

        meter = Meter()
        monkeypatch.setattr(metrics, "get_meter", lambda _name: meter)
        monkeypatch.setattr(trace, "get_current_span", lambda: Span())

        from uipath_langchain.agent.tools import escalation_memory

        escalation_memory._metric_counters.clear()
        _record_custom_metric(MEMORY_CACHE_HIT_METRIC, "space-123")
        _record_custom_metric(MEMORY_CACHE_HIT_METRIC, "space-123")

        assert meter.created == [MEMORY_CACHE_HIT_METRIC]
        assert counters == [
            (MEMORY_CACHE_HIT_METRIC, 1, {"memorySpaceId": "space-123"}),
            (MEMORY_CACHE_HIT_METRIC, 1, {"memorySpaceId": "space-123"}),
        ]
        assert events == [
            (
                "customMetric",
                {
                    "name": MEMORY_CACHE_HIT_METRIC,
                    "value": 1,
                    "memorySpaceId": "space-123",
                },
            ),
            (
                "customMetric",
                {
                    "name": MEMORY_CACHE_HIT_METRIC,
                    "value": 1,
                    "memorySpaceId": "space-123",
                },
            ),
        ]

    def test_record_custom_metric_is_best_effort(self, monkeypatch) -> None:
        from opentelemetry import metrics

        monkeypatch.setattr(
            metrics,
            "get_meter",
            MagicMock(side_effect=RuntimeError("metrics unavailable")),
        )

        from uipath_langchain.agent.tools import escalation_memory

        escalation_memory._metric_counters.clear()
        _record_custom_metric(MEMORY_CACHE_MISS_METRIC, "space-123")

    def test_coerce_memory_settings_from_supported_shapes(self) -> None:
        class MemoryModel(BaseModel):
            threshold: float = 0.6
            searchMode: str = "Semantic"
            fieldSettings: list[dict[str, object]] = [
                {"name": "model-field", "weight": 0.5}
            ]

        class MemoryObject:
            threshold = 0.8
            searchMode = "Hybrid"
            fieldSettings = [{"name": "object-field", "weight": 0.9}]
            fieldMatching = "and"

        existing = EscalationMemorySettings(threshold=0.1)
        assert _coerce_memory_settings(existing) is existing
        assert _coerce_memory_settings(MemoryModel()).field_settings == [
            EscalationMemoryFieldSetting(name="model-field", weight=0.5)
        ]
        object_settings = _coerce_memory_settings(MemoryObject())
        assert object_settings.threshold == 0.8
        assert object_settings.field_matching is FieldMatching.And
        assert _coerce_memory_settings(MemoryModel()).field_matching is FieldMatching.Or
        assert object_settings.field_settings == [
            EscalationMemoryFieldSetting(name="object-field", weight=0.9)
        ]

    def test_read_value_from_supported_shapes(self) -> None:
        class ExtraModel(BaseModel):
            model_config = ConfigDict(extra="allow")

        assert _read_value(None, "missing") is None
        assert _read_value({"present": "yes"}, "present") == "yes"
        assert _read_value({"other": "yes"}, "missing") is None
        assert _read_value(ExtraModel(extra_value="yes"), "extra_value") == "yes"
        assert _read_value(SimpleNamespace(present="yes"), "present") == "yes"
        assert _read_value(SimpleNamespace(), "missing") is None

    def test_stringify_search_value(self) -> None:
        assert _stringify_search_value(None) == ""
        assert _stringify_search_value("text") == "text"
        assert _stringify_search_value({"b": 2, "a": 1}) == '{"a": 1, "b": 2}'
        assert _stringify_search_value(("tuple", 1)) == "('tuple', 1)"
