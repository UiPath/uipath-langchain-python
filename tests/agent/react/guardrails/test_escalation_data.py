"""Tests for the Escalate task-data, outcome and edit helpers of low-code guardrails."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.react.guardrails._escalation_data import (
    _parse_reviewed_data,
    _process_llm_escalation_response,
)
from uipath_langchain.agent.react.guardrails._execution_stage import ExecutionStage
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState


class TestHelperFunctions:
    """Tests for _parse_reviewed_data."""

    # ── _parse_reviewed_data ──────────────────────────────────────────────

    def test_parse_reviewed_data_valid_json_string(self):
        """Valid JSON string is parsed."""
        result = _parse_reviewed_data('{"key": "value"}')
        assert result == {"key": "value"}

    def test_parse_reviewed_data_json_array(self):
        """JSON array string is parsed."""
        result = _parse_reviewed_data("[1, 2, 3]")
        assert result == [1, 2, 3]

    def test_parse_reviewed_data_json_simple_string(self):
        """JSON quoted string is parsed."""
        result = _parse_reviewed_data('"hello"')
        assert result == "hello"

    def test_parse_reviewed_data_invalid_json(self):
        """Invalid JSON string is returned as-is."""
        result = _parse_reviewed_data("not json {")
        assert result == "not json {"

    def test_parse_reviewed_data_plain_string(self):
        """Plain string (not JSON) is returned as-is."""
        result = _parse_reviewed_data("plain text")
        assert result == "plain text"

    def test_parse_reviewed_data_empty_string(self):
        """Empty string returns empty string (falsy)."""
        result = _parse_reviewed_data("")
        assert result == ""

    def test_parse_reviewed_data_none(self):
        """None returns None."""
        result = _parse_reviewed_data(None)
        assert result is None

    def test_parse_reviewed_data_dict_passthrough(self):
        """Already-parsed dict is returned as-is."""
        data = {"key": "value"}
        result = _parse_reviewed_data(data)
        assert result is data

    def test_parse_reviewed_data_list_passthrough(self):
        """Already-parsed list is returned as-is."""
        data = [1, 2, 3]
        result = _parse_reviewed_data(data)
        assert result is data


_FILE_ID = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"
_FILE_ID_2 = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"
_ESCALATE_MODULE = "uipath_langchain.agent.guardrails.actions.escalate_action"
_FILES_MODULE = "uipath_langchain.agent.attachments.escalation_files"


def _attachment(file_name="cv.pdf", attachment_id=_FILE_ID):
    return {"id": attachment_id, "file_name": file_name, "mime_type": "application/pdf"}


def _link(file_name="cv%2Epdf", attachment_id=_FILE_ID):
    return (
        f"https://alpha.uipath.com/org-id/agents_/attachments/tenant-id/"
        f"{attachment_id}?name={file_name}"
    )


class TestEscalationFilesHelpers:
    def test_download_url_follows_the_agents_page_template(self):
        from uipath_langchain.agent.attachments.escalation_files import (
            attachment_download_url,
        )

        with patch(f"{_FILES_MODULE}.UiPathConfig") as mock_config:
            mock_config.base_url = "https://alpha.uipath.com/org-id/tenant-id"
            mock_config.organization_id = "org-id"
            mock_config.tenant_id = "tenant-id"

            url = attachment_download_url(_FILE_ID, "a~b.c.pdf")

        assert url == _link("a%7Eb%2Ec%2Epdf")

    def test_download_url_encodes_the_id_and_tenant(self):
        from uipath_langchain.agent.attachments.escalation_files import (
            attachment_download_url,
        )

        with patch(f"{_FILES_MODULE}.UiPathConfig") as mock_config:
            mock_config.base_url = "https://alpha.uipath.com/org-id/tenant-id"
            mock_config.organization_id = "org-id"
            mock_config.tenant_id = "ten/ant"

            url = attachment_download_url("a/b", "x.pdf")

        assert url is not None
        assert "/attachments/ten%2Fant/a%2Fb?name=x%2Epdf" in url

    @pytest.mark.parametrize("missing", ["base_url", "organization_id", "tenant_id"])
    def test_download_url_is_none_when_config_is_missing(self, missing):
        from uipath_langchain.agent.attachments.escalation_files import (
            attachment_download_url,
        )

        with patch(f"{_FILES_MODULE}.UiPathConfig") as mock_config:
            mock_config.base_url = "https://alpha.uipath.com/org-id/tenant-id"
            mock_config.organization_id = "org-id"
            mock_config.tenant_id = "tenant-id"
            setattr(mock_config, missing, None)

            assert attachment_download_url(_FILE_ID, "x.pdf") is None

    def test_unwrap_passes_malformed_json_through_with_a_warning(self, caplog):
        from uipath_langchain.agent.react.guardrails._escalation_data import (
            _unwrap_reviewed,
        )

        data = {"ReviewedInputs": "{not json"}

        with caplog.at_level("WARNING", logger=_ESCALATE_MODULE):
            assert (
                _unwrap_reviewed(
                    data, GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, True
                )
                is data
            )

        assert caplog.records

    @pytest.mark.parametrize(
        ("stage", "field", "inner"),
        [
            (ExecutionStage.PRE_EXECUTION, "ReviewedInputs", "Input"),
            (ExecutionStage.POST_EXECUTION, "ReviewedOutputs", "Output"),
        ],
    )
    def test_unwrap_leaves_raw_payloads_that_merely_contain_the_key_alone(
        self, caplog, stage, field, inner
    ):
        from uipath_langchain.agent.react.guardrails._escalation_data import (
            _unwrap_reviewed,
        )

        data = {field: json.dumps({inner: 1, "other": 2})}

        with caplog.at_level("WARNING", logger=_ESCALATE_MODULE):
            assert _unwrap_reviewed(data, GuardrailScope.AGENT, stage, True) is data

        assert caplog.records

    @pytest.mark.parametrize(
        ("stage", "field", "inner"),
        [
            (ExecutionStage.PRE_EXECUTION, "ReviewedInputs", "Input"),
            (ExecutionStage.POST_EXECUTION, "ReviewedOutputs", "Output"),
        ],
    )
    def test_unwrap_accepts_a_wrapper_whose_files_row_was_deleted(
        self, stage, field, inner
    ):
        from uipath_langchain.agent.react.guardrails._escalation_data import (
            _unwrap_reviewed,
        )

        data = {field: json.dumps({inner: "x"}), "Reason": "ok"}

        assert _unwrap_reviewed(data, GuardrailScope.AGENT, stage, True) == {
            field: '"x"',
            "Reason": "ok",
        }

    def test_unwrap_ignores_the_other_stage_field(self):
        from uipath_langchain.agent.react.guardrails._escalation_data import (
            _unwrap_reviewed,
        )

        data = {"ReviewedInputs": json.dumps({"Files": {}, "Input": "x"})}

        assert (
            _unwrap_reviewed(
                data, GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION, True
            )
            is data
        )

    @pytest.mark.parametrize("data", [None, {}])
    def test_unwrap_keeps_empty_data(self, data):
        from uipath_langchain.agent.react.guardrails._escalation_data import (
            _unwrap_reviewed,
        )

        assert (
            _unwrap_reviewed(
                data, GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, True
            )
            is data
        )

    def test_with_files_survives_an_unserialisable_payload(self, caplog):
        from uipath_langchain.agent.attachments.escalation_files import with_files

        content: list[str | dict[str, Any]] = [{"not": {1, 2}}]

        with caplog.at_level("WARNING", logger=_FILES_MODULE):
            assert with_files(content, [_attachment()], "Input") is content

        assert caplog.records


def _parallel_results() -> list[AnyMessage]:
    return [
        SystemMessage("You are a helpful agent."),
        HumanMessage("Look up both customers."),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "lookup", "args": {"id": 1}, "id": "c1"},
                {"name": "lookup", "args": {"id": 2}, "id": "c2"},
            ],
        ),
        ToolMessage("jane.doe@example.com", tool_call_id="c1"),
        ToolMessage("No email on file", tool_call_id="c2"),
    ]


class TestLlmEscalationResponse:
    @pytest.mark.parametrize(
        "shown",
        [
            json.dumps("No email on file"),
            json.dumps({"Files": {"a.pdf": "https://x"}, "Input": "No email on file"}),
        ],
        ids=["text", "with-files"],
    )
    def test_an_approval_as_an_earlier_version_showed_it_changes_nothing(
        self, shown: str
    ) -> None:
        """A task created before the upgrade showed only the last result."""
        state = AgentGuardrailsGraphState(messages=_parallel_results())
        reviewed = {"Inputs": shown, "ReviewedInputs": json.dumps("No email on file")}

        result = _process_llm_escalation_response(
            state, reviewed, ExecutionStage.PRE_EXECUTION
        )

        assert result == {}
