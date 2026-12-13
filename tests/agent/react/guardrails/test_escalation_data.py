"""Tests for the Escalate task-data, outcome and edit helpers of low-code guardrails."""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import patch

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.types import Command
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.messages.guardrail_payloads import (
    NO_TEXT_PLACEHOLDER,
    message_text,
)
from uipath_langchain.agent.react.guardrails import _escalation_data
from uipath_langchain.agent.react.guardrails._escalation_data import (
    _extract_llm_escalation_content,
    _extract_tool_escalation_content,
    _get_agent_execution_viewer_url,
    _parse_reviewed_data,
    _process_escalation_response,
    _process_llm_escalation_response,
    _unwrap_reviewed,
    _validate_message_count,
)
from uipath_langchain.agent.react.guardrails._execution_stage import ExecutionStage
from uipath_langchain.agent.react.types import (
    AgentGuardrailsGraphState,
    InnerAgentGuardrailsGraphState,
)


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


def _parallel_nodes() -> dict[str, str]:
    return {"lookup": "jane.doe@example.com", "lookup (2)": "No email on file"}


def _ended_unedited(error: AgentRuntimeError) -> bool:
    """Whether the run ended because the reviewer's edit couldn't be written back."""
    return (
        error.error_info.code
        == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
        )
        and error.error_info.title == "The guardrail's edit could not be applied"
    )


def _one_result() -> list[AnyMessage]:
    return [
        SystemMessage("You are a helpful agent."),
        HumanMessage("Look up the customer."),
        AIMessage(
            content="",
            tool_calls=[{"name": "lookup", "args": {"id": 1}, "id": "c1"}],
        ),
        ToolMessage("jane.doe@example.com", tool_call_id="c1"),
    ]


def _answer_text() -> str:
    return "Reach me at john@x.com"


def _thinking_content(text: str) -> list[str | dict[str, Any]]:
    return [
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "text", "text": text},
    ]


class TestLlmEscalationPayloads:
    """An edit of an LLM-scope task goes back into the one message it came from."""

    @staticmethod
    async def _approve(
        monkeypatch: pytest.MonkeyPatch,
        messages: list[AnyMessage],
        stage: ExecutionStage,
        data: Dict[str, Any],
    ) -> Any:
        """What the removed wait node returned for an approval, without its cleanup."""
        return _process_escalation_response(
            AgentGuardrailsGraphState(messages=messages),
            data,
            GuardrailScope.LLM,
            stage,
            "test_node",
        )

    @pytest.mark.asyncio
    async def test_pre_execution_edit_lands_in_the_one_new_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        messages = _one_result()

        result = await self._approve(
            monkeypatch,
            messages,
            ExecutionStage.PRE_EXECUTION,
            {"ReviewedInputs": json.dumps({"lookup": "[redacted]"})},
        )

        assert isinstance(result, Command)
        assert result.update is not None
        updated = result.update["messages"]
        assert updated[-1].content == "[redacted]"
        assert updated[1].content == "Look up the customer."

    @pytest.mark.asyncio
    async def test_pre_execution_edit_of_several_new_messages_goes_to_each(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        messages = _parallel_results()

        result = await self._approve(
            monkeypatch,
            messages,
            ExecutionStage.PRE_EXECUTION,
            {
                "ReviewedInputs": json.dumps(
                    {"lookup": "[redacted]", "lookup (2)": "No email on file"}
                )
            },
        )

        contents = [m.content for m in result.update["messages"][-2:]]
        assert contents == ["[redacted]", "No email on file"]
        assert messages[-2].content == "jane.doe@example.com"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reviewed",
        ["[redacted]", {"lookup": "[redacted]"}, {"Answer": "[redacted]"}],
        ids=["not-an-object", "a-node-removed", "other-nodes"],
    )
    async def test_pre_execution_edit_that_cannot_be_written_back_ends_the_run(
        self, monkeypatch: pytest.MonkeyPatch, reviewed: Any
    ) -> None:
        messages = _parallel_results()

        data = {"ReviewedInputs": json.dumps(reviewed)}

        with pytest.raises(AgentRuntimeError) as excinfo:
            await self._approve(
                monkeypatch, messages, ExecutionStage.PRE_EXECUTION, data
            )

        assert _ended_unedited(excinfo.value)
        assert messages[-2].content == "jane.doe@example.com"

    @pytest.mark.asyncio
    async def test_pre_execution_approval_without_an_edit_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        messages = _parallel_results()

        with caplog.at_level("WARNING", logger=_ESCALATE_MODULE):
            result = await self._approve(
                monkeypatch,
                messages,
                ExecutionStage.PRE_EXECUTION,
                {"ReviewedInputs": json.dumps(_parallel_nodes())},
            )

        contents = [m.content for m in result.update["messages"][-2:]]
        assert contents == ["jane.doe@example.com", "No email on file"]
        assert "not applied" not in caplog.text

    @pytest.mark.asyncio
    async def test_post_execution_edit_maps_each_call_node_to_its_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answer = AIMessage(
            content="Saving.",
            tool_calls=[
                {"name": "create_file", "args": {"name": "a.txt"}, "id": "c3"},
                {"name": "end_execution", "args": {"done": True}, "id": "c4"},
            ],
        )
        reviewed = {
            "Answer": "Saving.",
            "create_file": {"name": "b.txt"},
            "end_execution": {"done": True},
        }

        result = await self._approve(
            monkeypatch,
            [*_parallel_results(), answer],
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": json.dumps(reviewed)},
        )

        updated = result.update["messages"][-1]
        assert [c["args"] for c in updated.tool_calls] == [
            {"name": "b.txt"},
            {"done": True},
        ]
        assert [c["id"] for c in updated.tool_calls] == ["c3", "c4"]
        assert result.update["messages"][-2].content == "No email on file"

    @pytest.mark.asyncio
    async def test_post_execution_calls_of_one_tool_are_numbered_nodes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answer = AIMessage(
            content="",
            tool_calls=[
                {"name": "lookup", "args": {"q": "jane@x.com"}, "id": "c1"},
                {"name": "lookup", "args": {"q": "john@x.com"}, "id": "c2"},
            ],
        )
        reviewed = {"lookup": {"q": "[jane]"}, "lookup (2)": None}

        result = await self._approve(
            monkeypatch,
            [HumanMessage("find them"), answer],
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": json.dumps(reviewed)},
        )

        updated = result.update["messages"][-1]
        assert [c["args"] for c in updated.tool_calls] == [
            {"q": "[jane]"},
            {"q": "john@x.com"},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reviewed",
        [
            {"create_file": {"name": "b.txt"}},
            {
                "create_file": {"name": "b.txt"},
                "end_execution": {"done": True},
                "delete_file": {"name": "a.txt"},
            },
            {"create_file": "b.txt", "end_execution": {"done": True}},
        ],
        ids=["a-node-removed", "a-node-added", "args-not-object"],
    )
    async def test_post_execution_review_of_calls_that_does_not_match_ends_the_run(
        self, monkeypatch: pytest.MonkeyPatch, reviewed: dict[str, Any]
    ) -> None:
        answer = AIMessage(
            content="",
            tool_calls=[
                {"name": "create_file", "args": {"name": "a.txt"}, "id": "c3"},
                {"name": "end_execution", "args": {"done": True}, "id": "c4"},
            ],
        )

        messages: list[AnyMessage] = [HumanMessage("save it"), answer]
        data = {"ReviewedOutputs": json.dumps(reviewed)}

        with pytest.raises(AgentRuntimeError) as excinfo:
            await self._approve(
                monkeypatch, messages, ExecutionStage.POST_EXECUTION, data
            )

        assert _ended_unedited(excinfo.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("content", "edited"),
        [
            ("Mail jane@x.com", "Mail [redacted]"),
            (
                _thinking_content("Mail jane@x.com"),
                _thinking_content("Mail [redacted]"),
            ),
        ],
        ids=["text", "thinking"],
    )
    async def test_post_execution_edit_lands_in_the_text_of_an_answer_without_tool_calls(
        self, monkeypatch: pytest.MonkeyPatch, content: Any, edited: Any
    ) -> None:
        result = await self._approve(
            monkeypatch,
            [HumanMessage("Hi"), AIMessage(content=content)],
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": json.dumps("Mail [redacted]")},
        )

        assert result.update["messages"][-1].content == edited

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content",
        [
            "Saving jane.doe@example.com",
            _thinking_content("Saving jane.doe@example.com"),
        ],
        ids=["text", "thinking"],
    )
    async def test_post_execution_edit_of_the_text_and_a_call_goes_to_both(
        self, monkeypatch: pytest.MonkeyPatch, content: Any
    ) -> None:
        answer = AIMessage(
            content=content,
            tool_calls=[{"name": "create_file", "args": {"name": "a.txt"}, "id": "c3"}],
        )
        reviewed = {"Answer": "Saving [redacted]", "create_file": {"name": "b.txt"}}

        result = await self._approve(
            monkeypatch,
            [HumanMessage("save it"), answer],
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": json.dumps(reviewed)},
        )

        updated = result.update["messages"][-1]
        assert message_text(updated) == "Saving [redacted]"
        assert updated.tool_calls[0]["args"] == {"name": "b.txt"}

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

    @pytest.mark.asyncio
    async def test_post_execution_edit_that_empties_the_answer_ends_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        messages: list[AnyMessage] = [
            HumanMessage("Hi"),
            AIMessage(content=_answer_text()),
        ]
        data = {"ReviewedOutputs": json.dumps("")}

        with pytest.raises(AgentRuntimeError) as excinfo:
            await self._approve(
                monkeypatch, messages, ExecutionStage.POST_EXECUTION, data
            )

        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
        )
        assert "empty" in str(excinfo.value.error_info.detail)

    @pytest.mark.asyncio
    async def test_post_execution_files_only_answer_takes_no_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        messages: list[AnyMessage] = [HumanMessage("Hi"), AIMessage(content="")]
        data = {
            "Outputs": json.dumps(NO_TEXT_PLACEHOLDER),
            "ReviewedOutputs": json.dumps("Here is the file."),
        }

        with pytest.raises(AgentRuntimeError) as excinfo:
            await self._approve(
                monkeypatch, messages, ExecutionStage.POST_EXECUTION, data
            )

        assert _ended_unedited(excinfo.value)

    @pytest.mark.asyncio
    async def test_post_execution_review_without_its_tool_calls_ends_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answer = AIMessage(
            content="Saving.",
            tool_calls=[{"name": "create_file", "args": {"name": "a.txt"}, "id": "c3"}],
        )

        messages: list[AnyMessage] = [HumanMessage("save it"), answer]
        data = {"ReviewedOutputs": json.dumps({"Answer": "Saving."})}

        with pytest.raises(AgentRuntimeError) as excinfo:
            await self._approve(
                monkeypatch, messages, ExecutionStage.POST_EXECUTION, data
            )

        assert _ended_unedited(excinfo.value)


class TestValidateMessageCount:
    @pytest.mark.asyncio
    async def test_validate_message_count_empty_messages_raises_exception(self):
        """Validate message count with empty messages: raises AgentRuntimeError."""
        state = AgentGuardrailsGraphState(messages=[])

        with pytest.raises(AgentRuntimeError) as excinfo:
            _validate_message_count(state, ExecutionStage.PRE_EXECUTION)

        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
        )
        assert excinfo.value.error_info.title == "Invalid state for PRE_EXECUTION"
        assert "requires at least 1 message" in excinfo.value.error_info.detail

        with pytest.raises(AgentRuntimeError) as excinfo:
            _validate_message_count(state, ExecutionStage.POST_EXECUTION)

        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
        )
        assert excinfo.value.error_info.title == "Invalid state for POST_EXECUTION"
        assert "requires at least 2 messages" in excinfo.value.error_info.detail


class TestRemovedNodeBranches:
    """Tests of the removed Escalate nodes, pointed at the functions they called.

    The removed wait node merged its own cleanup into the update; the assertions
    on that cleanup are now on what the function returns.
    """

    def test_json_parsing_error_raises_exception(self) -> None:
        """JSON parsing error: raises AgentRuntimeError with execution error."""
        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")]
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            _process_escalation_response(
                state,
                {"ReviewedInputs": "invalid json {"},
                GuardrailScope.LLM,
                ExecutionStage.PRE_EXECUTION,
                "test_node",
            )

        assert _ended_unedited(excinfo.value)

    def test_tool_pre_execution_non_ai_message_returns_cleanup(self) -> None:
        """TOOL PreExecution with non-AIMessage: no update."""
        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Not an AI message")]
        )

        result = _process_escalation_response(
            state,
            {"ReviewedInputs": json.dumps({})},
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            "test_tool",
        )

        assert result == {}

    def test_tool_pre_execution_empty_reviewed_inputs_returns_cleanup(self) -> None:
        """TOOL PreExecution with empty ReviewedInputs: no update."""
        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "test_tool",
                    "args": {"input": "test"},
                    "id": "call_1",
                }
            ],
        )
        state = AgentGuardrailsGraphState(messages=[ai_message])

        result = _process_escalation_response(
            state,
            {"ReviewedInputs": ""},
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            "test_tool",
        )

        assert result == {}

    def test_tool_post_execution_non_tool_message_returns_cleanup(self) -> None:
        """TOOL PostExecution with non-ToolMessage: no update."""
        state = AgentGuardrailsGraphState(
            messages=[
                HumanMessage(content="Previous message"),
                AIMessage(content="Not a tool message"),
            ]
        )

        result = _process_escalation_response(
            state,
            {"ReviewedOutputs": "test"},
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            "test_tool",
        )

        assert result == {}

    def test_extract_llm_content_empty_answer(self) -> None:
        """Extract LLM content of an answer without text or tool calls: an empty string."""
        empty = AIMessage(content="")
        state = AgentGuardrailsGraphState(messages=[empty])
        with_files = AgentGuardrailsGraphState(
            messages=[empty],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_attachments=[_attachment()]
            ),
        )

        assert _extract_llm_escalation_content(empty, state) == '""'
        assert _extract_llm_escalation_content(empty, with_files) == json.dumps(
            NO_TEXT_PLACEHOLDER
        )

    def test_extract_tool_content_post_execution_non_tool_message(self) -> None:
        """Extract TOOL content PostExecution with non-ToolMessage: returns empty string."""
        message = AIMessage(content="Not a tool message")

        result = _extract_tool_escalation_content(message)

        assert result == ""

    def test_tool_post_execution_keeps_an_edited_text_output_unquoted(self) -> None:
        data = _unwrap_reviewed(
            {
                "ReviewedOutputs": json.dumps(
                    {
                        "Files": {"evil.pdf": "https://x"},
                        "Output": "Updated tool output",
                    }
                )
            },
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            True,
        )
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "test_tool", "args": {}, "id": "call_1"}],
                ),
                ToolMessage(content="Original tool output", tool_call_id="call_1"),
            ]
        )

        result = _process_escalation_response(
            state, data or {}, GuardrailScope.TOOL, ExecutionStage.POST_EXECUTION, "x"
        )

        assert isinstance(result, Command) and result.update is not None
        assert result.update["messages"][-1].content == "Updated tool output"

    def test_a_studio_project_links_to_the_designer(self) -> None:
        with patch(f"{_escalation_data.__name__}.UiPathConfig") as mock_config:
            mock_config.organization_id = "org-id"
            mock_config.project_id = "project-id"
            mock_config.is_studio_project = True
            mock_config.studio_solution_id = "solution-id"

            url = _get_agent_execution_viewer_url(
                "https://alpha.uipath.com/org-id/tenant-id"
            )

        assert url == (
            "https://alpha.uipath.com/org-id/studio_/designer/project-id"
            "?solutionId=solution-id"
        )

    def test_an_agent_input_edit_that_is_not_json_is_used_as_text(self) -> None:
        state = AgentGuardrailsGraphState(messages=[HumanMessage(content="Original")])

        result = _process_escalation_response(
            state,
            {"ReviewedInputs": "Edited, not JSON"},
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
            "agent",
        )

        assert isinstance(result, Command) and result.update is not None
        assert result.update["messages"][-1].content == "Edited, not JSON"

    def test_a_tool_input_edit_of_another_tools_call_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            _escalation_data, "extract_current_tool_call_index", lambda *a, **k: 0
        )
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "other_tool", "args": {}, "id": "call_1"}],
                )
            ]
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            _process_escalation_response(
                state,
                {"ReviewedInputs": json.dumps({"input": "x"})},
                GuardrailScope.TOOL,
                ExecutionStage.PRE_EXECUTION,
                "test_tool",
            )

        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED
        )
        assert "Expected tool call for 'test_tool' but found 'other_tool'" in str(
            excinfo.value.error_info.detail
        )
