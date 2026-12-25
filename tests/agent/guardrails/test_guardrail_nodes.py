"""Tests for guardrail node creation and routing."""

import json
import uuid
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from _pytest.monkeypatch import MonkeyPatch
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from uipath.core.guardrails import (
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails import BuiltInValidatorGuardrail, GuardrailAttachment

from uipath_langchain.agent.attachments.job_attachments import files_sent_key
from uipath_langchain.agent.guardrails.guardrail_nodes import (
    _create_guardrail_node,
    create_agent_init_guardrail_node,
    create_agent_terminate_guardrail_node,
    create_llm_guardrail_node,
    create_tool_guardrail_node,
)
from uipath_langchain.agent.guardrails.types import (
    ExecutionStage,
)
from uipath_langchain.agent.messages.guardrail_payloads import NO_TEXT_PLACEHOLDER
from uipath_langchain.agent.react.types import (
    AgentGuardrailsGraphState,
    InnerAgentGuardrailsGraphState,
)

from ..attachments.fake_uploads import FakeUploads, mcp_image, patch_uploads, png


class FakeGuardrails:
    def __init__(self, result):
        self._result = result
        self.last_text = None
        self.last_guardrail = None
        self.last_attachments = None
        self.call_count = 0

    def evaluate_guardrail(
        self,
        text,
        guardrail,
        *,
        attachments=None,
        termination_mode=None,
        scope=None,
        execution_stage=None,
        action_type=None,
    ):
        self.call_count += 1
        self.last_text = text
        self.last_guardrail = guardrail
        self.last_attachments = attachments
        self.last_termination_mode = termination_mode
        return self._result


class FakeUiPath:
    def __init__(self, result):
        self.guardrails = FakeGuardrails(result)


def _patch_uipath(
    monkeypatch,
    *,
    result: GuardrailValidationResultType = GuardrailValidationResultType.PASSED,
    reason: str = "",
):
    """Create a fake UiPath instance with a guardrail validation result.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        result: The validation result type.
        reason: The reason for the validation result.

    Returns:
        FakeUiPath instance with the specified validation result.
    """
    validation_result = GuardrailValidationResult(
        result=result,
        reason=reason,
    )
    fake = FakeUiPath(validation_result)
    monkeypatch.setattr(
        "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
        lambda: fake,
    )
    return fake


class TestLlmGuardrailNodes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "llm_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "llm_post_execution_example"),
        ],
        ids=["pre-success", "post-success"],
    )
    async def test_llm_success_pre_and_post(
        self,
        monkeypatch,
        execution_stage: ExecutionStage,
        expected_name,
    ):
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="validation passed",
        )
        node_name, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )
        assert node_name == expected_name
        state = AgentGuardrailsGraphState(messages=self._turn(execution_stage))
        cmd = await node(state)
        assert cmd.goto == "ok"
        assert cmd.update == {
            "inner_state": {
                "guardrail_validation_result": True,
                "guardrail_validation_details": "validation passed",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "llm_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "llm_post_execution_example"),
        ],
        ids=["pre-fail", "post-fail"],
    )
    async def test_llm_failure_pre_and_post(
        self,
        monkeypatch,
        execution_stage: ExecutionStage,
        expected_name,
    ):
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="policy_violation",
        )
        node_name, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )
        assert node_name == expected_name
        state = AgentGuardrailsGraphState(messages=self._turn(execution_stage))
        cmd = await node(state)
        assert cmd.goto == "nope"
        assert cmd.update == {
            "inner_state": {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "policy_violation",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }

    @staticmethod
    def _turn(execution_stage: ExecutionStage) -> list[AnyMessage]:
        """A turn with text to check: the user's input, then the model's answer."""
        if execution_stage == ExecutionStage.PRE_EXECUTION:
            return [SystemMessage("system prompt"), HumanMessage("payload")]
        return [HumanMessage("question"), AIMessage("payload")]

    @staticmethod
    async def _checked_text(
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        messages: list[AnyMessage],
    ) -> str:
        fake = _patch_uipath(monkeypatch)
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )
        cmd = await node(AgentGuardrailsGraphState(messages=messages))
        assert cmd.goto == "ok"
        assert fake.guardrails.call_count == 1
        return fake.guardrails.last_text

    @staticmethod
    def _parallel_turn() -> list[AnyMessage]:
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

    @pytest.mark.asyncio
    async def test_pre_reads_the_user_input_on_the_first_call(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        text = await self._checked_text(
            monkeypatch,
            ExecutionStage.PRE_EXECUTION,
            [SystemMessage("You are a helpful agent."), HumanMessage("Hello")],
        )

        assert json.loads(text) == {"User prompt": "Hello"}

    @pytest.mark.asyncio
    async def test_pre_reads_every_parallel_result_and_not_the_user_input_again(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        text = await self._checked_text(
            monkeypatch, ExecutionStage.PRE_EXECUTION, self._parallel_turn()
        )

        assert json.loads(text) == {
            "lookup": "jane.doe@example.com",
            "lookup (2)": "No email on file",
        }

    @pytest.mark.asyncio
    async def test_post_reads_the_text_first_then_the_tool_call_arguments(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        answer = AIMessage(
            content="Saving both files.",
            tool_calls=[
                {"name": "create_file", "args": {"name": "a.txt"}, "id": "c1"},
                {"name": "end_execution", "args": {"done": True}, "id": "c2"},
            ],
        )

        text = await self._checked_text(
            monkeypatch,
            ExecutionStage.POST_EXECUTION,
            [HumanMessage("Hello"), answer],
        )

        assert json.loads(text) == {
            "Answer": "Saving both files.",
            "create_file": {"name": "a.txt"},
            "end_execution": {"done": True},
        }

    @pytest.mark.asyncio
    async def test_post_reads_an_answer_without_tool_calls_as_its_text(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        text = await self._checked_text(
            monkeypatch,
            ExecutionStage.POST_EXECUTION,
            [HumanMessage("Hello"), AIMessage(content="Thinking it over.")],
        )

        assert text == "Thinking it over."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,messages",
        [
            (
                ExecutionStage.PRE_EXECUTION,
                [HumanMessage("Hello"), AIMessage(content="Let me think.")],
            ),
            (ExecutionStage.PRE_EXECUTION, []),
            (
                ExecutionStage.POST_EXECUTION,
                [HumanMessage("Hello"), AIMessage(content="")],
            ),
            (ExecutionStage.POST_EXECUTION, [HumanMessage("Hello")]),
        ],
        ids=[
            "pre-nothing-new",
            "pre-no-messages",
            "post-empty-answer",
            "post-no-answer",
        ],
    )
    async def test_with_neither_text_nor_files_the_check_passes_unevaluated(
        self,
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        messages: list[AnyMessage],
    ) -> None:
        fake = _patch_uipath(monkeypatch, reason="evaluated")
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )

        cmd = await node(AgentGuardrailsGraphState(messages=messages))

        assert cmd.goto == "ok"
        assert fake.guardrails.call_count == 0
        assert cmd.update["inner_state"]["guardrail_validation_details"] == ""


class TestAgentInitGuardrailNodes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "agent_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "agent_post_execution_example"),
        ],
        ids=["pre-success", "post-success"],
    )
    async def test_agent_init_success_pre_and_post(
        self,
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        expected_name: str,
    ) -> None:
        """Agent init node: routes to success and passes message payload to evaluator."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        fake = _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="validation passed",
        )

        node_name, node = create_agent_init_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )
        assert node_name == expected_name

        state = AgentGuardrailsGraphState(messages=[HumanMessage("payload")])
        cmd = await node(state)
        assert cmd.goto == "ok"
        assert cmd.update == {
            "inner_state": {
                "guardrail_validation_result": True,
                "guardrail_validation_details": "validation passed",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }
        assert fake.guardrails.last_text == "payload"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "agent_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "agent_post_execution_example"),
        ],
        ids=["pre-fail", "post-fail"],
    )
    async def test_agent_init_failure_pre_and_post(
        self,
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        expected_name: str,
    ) -> None:
        """Agent init node: routes to failure and sets guardrail_validation_result."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="policy_violation",
        )

        node_name, node = create_agent_init_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )
        assert node_name == expected_name

        state = AgentGuardrailsGraphState(messages=[SystemMessage("payload")])
        cmd = await node(state)
        assert cmd.goto == "nope"
        assert cmd.update == {
            "inner_state": {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "policy_violation",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "messages",
        [[], [HumanMessage("")], [HumanMessage("  \n\t")]],
        ids=["no-messages", "empty-input", "blank-input"],
    )
    async def test_agent_init_without_text_passes_without_an_evaluation(
        self, monkeypatch: MonkeyPatch, messages: list[AnyMessage]
    ) -> None:
        """The guardrails API rejects a blank input with HTTP 400 (AL-810): a run
        started without text input must not fail on it."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        fake = _patch_uipath(monkeypatch)

        _, node = create_agent_init_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        cmd = await node(AgentGuardrailsGraphState(messages=messages))

        assert cmd.goto == "ok"
        assert cmd.update["inner_state"]["guardrail_validation_result"] is True
        assert fake.guardrails.call_count == 0


class TestAgentTerminateGuardrailNodes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "agent_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "agent_post_execution_example"),
        ],
        ids=["pre-success", "post-success"],
    )
    async def test_agent_terminate_success_pre_and_post(
        self,
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        expected_name: str,
    ) -> None:
        """Agent terminate node: routes to success and passes agent_result payload to evaluator."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        fake = _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="validation passed",
        )

        node_name, node = create_agent_terminate_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )
        assert node_name == expected_name

        agent_result = {"ok": True}
        state = AgentGuardrailsGraphState(
            messages=[],
            inner_state=InnerAgentGuardrailsGraphState(agent_result=agent_result),
        )
        cmd = await node(state)
        assert cmd.goto == "ok"
        assert cmd.update == {
            "inner_state": {
                "guardrail_validation_result": True,
                "guardrail_validation_details": "validation passed",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }
        assert fake.guardrails.last_text == str(agent_result)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "agent_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "agent_post_execution_example"),
        ],
        ids=["pre-fail", "post-fail"],
    )
    async def test_agent_terminate_failure_pre_and_post(
        self,
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        expected_name: str,
    ) -> None:
        """Agent terminate node: routes to failure and sets guardrail_validation_result."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="policy_violation",
        )

        node_name, node = create_agent_terminate_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
        )
        assert node_name == expected_name

        state = AgentGuardrailsGraphState(
            messages=[],
            inner_state=InnerAgentGuardrailsGraphState(agent_result={"ok": False}),
        )
        cmd = await node(state)
        assert cmd.goto == "nope"
        assert cmd.update == {
            "inner_state": {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "policy_violation",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }


class TestToolGuardrailNodes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "tool_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "tool_post_execution_example"),
        ],
        ids=["pre-success", "post-success"],
    )
    async def test_tool_success_pre_and_post(
        self,
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        expected_name: str,
    ) -> None:
        """Tool node: routes to success and passes the expected payload to evaluator."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        fake = _patch_uipath(
            monkeypatch, result=GuardrailValidationResultType.PASSED, reason=""
        )

        node_name, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        assert node_name == expected_name

        if execution_stage == ExecutionStage.PRE_EXECUTION:
            state = AgentGuardrailsGraphState(
                messages=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "my_tool", "args": {"x": 1}, "id": "call_1"}
                        ],
                    )
                ]
            )
            cmd = await node(state)
            assert cmd.goto == "ok"
            assert cmd.update == {
                "inner_state": {
                    "guardrail_validation_result": True,
                    "guardrail_validation_details": "",
                    "guardrail_validation_error_type": None,
                    "guardrail_flagged_file_names": None,
                    "guardrail_attachments": None,
                }
            }
            assert json.loads(fake.guardrails.last_text or "{}") == {"x": 1}
        else:
            state = AgentGuardrailsGraphState(
                messages=[ToolMessage(content="tool output", tool_call_id="call_1")]
            )
            cmd = await node(state)
            assert cmd.goto == "ok"
            assert cmd.update == {
                "inner_state": {
                    "guardrail_validation_result": True,
                    "guardrail_validation_details": "",
                    "guardrail_validation_error_type": None,
                    "guardrail_flagged_file_names": None,
                    "guardrail_attachments": None,
                }
            }
            assert fake.guardrails.last_text == "tool output"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "execution_stage,expected_name",
        [
            (ExecutionStage.PRE_EXECUTION, "tool_pre_execution_example"),
            (ExecutionStage.POST_EXECUTION, "tool_post_execution_example"),
        ],
        ids=["pre-fail", "post-fail"],
    )
    async def test_tool_failure_pre_and_post(
        self,
        monkeypatch: MonkeyPatch,
        execution_stage: ExecutionStage,
        expected_name: str,
    ) -> None:
        """Tool node: routes to failure and sets guardrail_validation_result."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="policy_violation",
        )

        node_name, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=execution_stage,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        assert node_name == expected_name

        if execution_stage == ExecutionStage.PRE_EXECUTION:
            state = AgentGuardrailsGraphState(
                messages=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "my_tool", "args": {"x": 1}, "id": "call_1"}
                        ],
                    )
                ]
            )
        else:
            state = AgentGuardrailsGraphState(
                messages=[ToolMessage(content="tool output", tool_call_id="call_1")]
            )

        cmd = await node(state)
        assert cmd.goto == "nope"
        assert cmd.update == {
            "inner_state": {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "policy_violation",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }

    @pytest.mark.asyncio
    async def test_tool_with_empty_output_passes_without_an_evaluation(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        fake = _patch_uipath(monkeypatch)

        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        state = AgentGuardrailsGraphState(
            messages=[ToolMessage(content="", tool_call_id="call_1")]
        )

        cmd = await node(state)

        assert cmd.goto == "ok"
        assert fake.guardrails.call_count == 0


class TestGuardrailHelperFunctions:
    """Tests for the refactored helper functions."""

    @pytest.mark.asyncio
    async def test_evaluate_deterministic_guardrail_pre_execution(self, monkeypatch):
        """Test deterministic guardrail evaluation for PRE_EXECUTION."""
        from uipath.core.guardrails import DeterministicGuardrail

        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _evaluate_deterministic_guardrail,
        )

        # Mock the service
        mock_result = GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED,
            reason="",
        )
        mock_service = MagicMock()
        mock_service.evaluate_pre_deterministic_guardrail.return_value = mock_result

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.DeterministicGuardrailsService",
            lambda: mock_service,
        )

        guardrail = MagicMock(spec=DeterministicGuardrail)
        state = AgentGuardrailsGraphState(messages=[])
        input_extractor = MagicMock(return_value={"test": "data"})
        output_extractor = MagicMock()

        result = _evaluate_deterministic_guardrail(
            state,
            guardrail,
            ExecutionStage.PRE_EXECUTION,
            input_extractor,
            output_extractor,
        )

        assert result.result == GuardrailValidationResultType.PASSED
        mock_service.evaluate_pre_deterministic_guardrail.assert_called_once_with(
            input_data={"test": "data"}, guardrail=guardrail
        )

    @pytest.mark.asyncio
    async def test_evaluate_deterministic_guardrail_post_execution(self, monkeypatch):
        """Test deterministic guardrail evaluation for POST_EXECUTION."""
        from uipath.core.guardrails import DeterministicGuardrail

        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _evaluate_deterministic_guardrail,
        )

        # Mock the service
        mock_result = GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="violation",
        )
        mock_service = MagicMock()
        mock_service.evaluate_post_deterministic_guardrail.return_value = mock_result

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.DeterministicGuardrailsService",
            lambda: mock_service,
        )

        guardrail = MagicMock(spec=DeterministicGuardrail)
        state = AgentGuardrailsGraphState(messages=[])
        input_extractor = MagicMock(return_value={"input": "data"})
        output_extractor = MagicMock(return_value={"output": "data"})

        result = _evaluate_deterministic_guardrail(
            state,
            guardrail,
            ExecutionStage.POST_EXECUTION,
            input_extractor,
            output_extractor,
        )

        assert result.result == GuardrailValidationResultType.VALIDATION_FAILED
        assert result.reason == "violation"
        mock_service.evaluate_post_deterministic_guardrail.assert_called_once_with(
            input_data={"input": "data"},
            output_data={"output": "data"},
            guardrail=guardrail,
        )

    @pytest.mark.asyncio
    async def test_evaluate_builtin_guardrail(self, monkeypatch):
        """Test built-in guardrail evaluation."""
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _evaluate_builtin_guardrail,
        )

        fake = _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="validation passed",
        )

        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)

        result, used = await _evaluate_builtin_guardrail(guardrail, "generated payload")

        assert used is None
        assert result.result == GuardrailValidationResultType.PASSED
        assert fake.guardrails.last_text == "generated payload"
        assert fake.guardrails.last_guardrail is guardrail
        assert fake.guardrails.last_attachments is None

    @pytest.mark.asyncio
    async def test_evaluate_builtin_guardrail_forwards_attachments(self, monkeypatch):
        """Attachment references reach the SDK call."""
        from uipath.platform.guardrails import GuardrailAttachment

        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _evaluate_builtin_guardrail,
        )

        fake = _patch_uipath(monkeypatch)
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        attachment = GuardrailAttachment(
            id="7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10",
            file_name="a.csv",
            mime_type="text/csv",
        )

        await _evaluate_builtin_guardrail(guardrail, "payload", [attachment])

        assert fake.guardrails.last_attachments == [attachment]

    def test_create_validation_command_success(self):
        """Test validation command creation for successful validation."""
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED,
            reason="validation passed",
        )
        command = _create_validation_command(result, "success_node", "failure_node")

        assert command.goto == "success_node"
        assert command.update == {
            "inner_state": {
                "guardrail_validation_result": True,
                "guardrail_validation_details": "validation passed",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }

    def test_create_validation_command_failure(self):
        """Test validation command creation for failed validation."""
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="policy_violation",
        )
        command = _create_validation_command(result, "success_node", "failure_node")

        assert command.goto == "failure_node"
        assert command.update == {
            "inner_state": {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "policy_violation",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }

    @pytest.mark.parametrize(
        "error_type",
        [
            GuardrailValidationErrorType.PROVIDER_ERROR,
            GuardrailValidationErrorType.INTERNAL_ERROR,
            GuardrailValidationErrorType.RATE_LIMIT_EXCEEDED,
        ],
    )
    def test_create_validation_command_error_routes_to_failure_with_labelled_details(
        self, error_type: GuardrailValidationErrorType
    ):
        """A guardrail that could not be evaluated still fails closed, with labelled details."""
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="`temperature` is deprecated for this model.",
            error_type=error_type,
        )
        command = _create_validation_command(result, "success_node", "failure_node")

        assert command.goto == "failure_node"
        assert command.update == {
            "inner_state": {
                "guardrail_validation_result": False,
                "guardrail_validation_details": (
                    f"Guardrail could not be evaluated ({error_type.value}): "
                    "`temperature` is deprecated for this model."
                ),
                "guardrail_validation_error_type": error_type.value,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
            }
        }

    def test_create_validation_command_success_with_span_id(self):
        """Test validation command includes guardrail_span_id when span_id is present."""
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED,
            reason="validation passed",
        )
        result.span_id = "span-123"
        command = _create_validation_command(result, "success_node", "failure_node")

        assert command.goto == "success_node"
        assert command.update == {
            "inner_state": {
                "guardrail_validation_result": True,
                "guardrail_validation_details": "validation passed",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
                "guardrail_span_id": "span-123",
            }
        }

    def test_create_validation_command_failure_with_span_id(self):
        """Test validation command includes guardrail_span_id on failure when span_id is present."""
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="policy_violation",
        )
        result.span_id = "span-456"
        command = _create_validation_command(result, "success_node", "failure_node")

        assert command.goto == "failure_node"
        assert command.update == {
            "inner_state": {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "policy_violation",
                "guardrail_validation_error_type": None,
                "guardrail_flagged_file_names": None,
                "guardrail_attachments": None,
                "guardrail_span_id": "span-456",
            }
        }

    def test_create_validation_command_without_span_id(self):
        """Test validation command excludes guardrail_span_id when span_id is absent."""
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED,
            reason="validation passed",
        )
        command = _create_validation_command(result, "success_node", "failure_node")

        assert command.goto == "success_node"
        assert command.update is not None
        assert "guardrail_span_id" not in command.update["inner_state"]

    def test_create_validation_command_feature_disabled_raises_exception(self):
        """Test that FEATURE_DISABLED result raises AgentRuntimeError."""
        from uipath.runtime.errors import UiPathErrorCategory

        from uipath_langchain.agent.exceptions import AgentRuntimeError
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.FEATURE_DISABLED,
            reason="Guardrail feature is disabled",
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            _create_validation_command(result, "success_node", "failure_node")

        assert exc_info.value.error_info.title == "Guardrail validation error"
        assert "Guardrail feature is disabled" in exc_info.value.error_info.detail
        assert exc_info.value.error_info.category == UiPathErrorCategory.DEPLOYMENT

    def test_create_validation_command_entitlements_missing_raises_exception(self):
        """Test that ENTITLEMENTS_MISSING result raises AgentRuntimeError."""
        from uipath.runtime.errors import UiPathErrorCategory

        from uipath_langchain.agent.exceptions import AgentRuntimeError
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _create_validation_command,
        )

        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.ENTITLEMENTS_MISSING,
            reason="Guardrail entitlement is missing",
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            _create_validation_command(result, "success_node", "failure_node")

        assert exc_info.value.error_info.title == "Guardrail validation error"
        assert "Guardrail entitlement is missing" in exc_info.value.error_info.detail
        assert exc_info.value.error_info.category == UiPathErrorCategory.DEPLOYMENT

    @pytest.mark.asyncio
    async def test_unsupported_guardrail_type_raises_error(self):
        """Test that unsupported guardrail types raise an error."""
        from uipath_langchain.agent.exceptions import AgentRuntimeError
        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            create_llm_guardrail_node,
        )

        # Create a mock that doesn't match any supported type
        guardrail = MagicMock()  # No spec, so isinstance checks will fail
        guardrail.name = "UnsupportedGuardrail"

        node_name, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        state = AgentGuardrailsGraphState(messages=[HumanMessage("test")])

        with pytest.raises(AgentRuntimeError) as exc_info:
            await node(state)

        error_message = str(exc_info.value)
        assert "is not supported" in error_message
        assert "MagicMock" in error_message
        assert "DeterministicGuardrail" in error_message
        assert "BuiltInValidatorGuardrail" in error_message


class TestGuardrailNodeMetadata:
    """Tests for guardrail node __metadata__ attribute for observability."""

    def test_llm_guardrail_node_has_metadata(self):
        """Test that LLM guardrail node has __metadata__ attribute."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"
        guardrail.description = "Test description"

        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        assert hasattr(node, "__metadata__")
        assert isinstance(node.__metadata__, dict)

    def test_llm_guardrail_node_metadata_fields(self):
        """Test that LLM guardrail node has correct metadata fields."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"
        guardrail.description = "Test description"

        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["guardrail"] == guardrail
        assert metadata["scope"] == "Llm"
        assert metadata["execution_stage"] == "preExecution"
        assert metadata["tool_name"] is None
        assert metadata["tool_type"] is None

    def test_tool_guardrail_node_has_tool_name(self):
        """Test that TOOL scope guardrail has tool_name in metadata."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"

        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["scope"] == "Tool"
        assert metadata["tool_name"] == "my_tool"

    def test_tool_guardrail_node_has_tool_type(self):
        """Test that TOOL scope guardrail has tool_type in metadata."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"

        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
            tool_type="process",
        )

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["tool_type"] == "process"

    def test_tool_guardrail_node_tool_type_defaults_to_none(self):
        """Test that tool_type defaults to None when not provided."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"

        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["tool_type"] is None

    def test_agent_init_guardrail_node_metadata(self):
        """Test that AGENT init guardrail has correct scope in metadata."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"

        _, node = create_agent_init_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["scope"] == "Agent"
        assert metadata["execution_stage"] == "postExecution"

    @pytest.mark.asyncio
    async def test_builtin_guardrail_payload_populated_pre_execution(self, monkeypatch):
        """Test that payload.input is populated for builtin guardrail at PRE_EXECUTION."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="",
        )

        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        state = AgentGuardrailsGraphState(messages=[HumanMessage("test input")])
        await node(state)

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["payload"]["input"] == json.dumps({"User prompt": "test input"})
        assert metadata["payload"]["output"] is None

    @pytest.mark.asyncio
    async def test_builtin_guardrail_payload_populated_post_execution(
        self, monkeypatch
    ):
        """Test that payload.output is populated for builtin guardrail at POST_EXECUTION."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="",
        )

        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "tool", "args": {"x": 1}, "id": "1"}],
                )
            ]
        )
        await node(state)

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert json.loads(metadata["payload"]["output"]) == {"tool": {"x": 1}}
        assert metadata["payload"]["input"] is None

    @pytest.mark.asyncio
    async def test_tool_guardrail_payload_populated_pre_execution(self, monkeypatch):
        """Test that payload.input is populated for tool guardrail at PRE_EXECUTION."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="",
        )

        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )

        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "my_tool", "args": {"param": "value"}, "id": "call_1"}
                    ],
                )
            ]
        )
        await node(state)

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["payload"]["input"] == '{"param": "value"}'
        assert metadata["payload"]["output"] is None

    @pytest.mark.asyncio
    async def test_tool_guardrail_payload_populated_post_execution(self, monkeypatch):
        """Test that payload.output is populated for tool guardrail at POST_EXECUTION."""
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "TestGuardrail"
        _patch_uipath(
            monkeypatch,
            result=GuardrailValidationResultType.PASSED,
            reason="",
        )

        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )

        state = AgentGuardrailsGraphState(
            messages=[ToolMessage(content="tool output data", tool_call_id="call_1")]
        )
        await node(state)

        metadata = getattr(node, "__metadata__", None)
        assert metadata is not None
        assert metadata["payload"]["output"] == "tool output data"
        assert metadata["payload"]["input"] is None


class TestGuardrailNodeAttachments:
    """Built-in guardrail nodes forward attachment references to the judge: the run's
    registry at Agent and LLM scope, the files one tool call mentions at Tool scope."""

    _UUID = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"

    @staticmethod
    def _judge_guardrail() -> MagicMock:
        from uipath.platform.guardrails.guardrails import EnumParameterValue

        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        guardrail.validator_type = "llm_as_judge"
        guardrail.validator_parameters = [
            EnumParameterValue.model_validate(
                {"$parameterType": "enum", "id": "detectionScope", "value": "Both"}
            )
        ]
        return guardrail

    @staticmethod
    def _patch_resolver(monkeypatch, attachments):
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.resolve_guardrail_attachments",
            AsyncMock(return_value=attachments),
        )

    def _state_with_attachment(self):
        from uipath.platform.attachments import Attachment

        return AgentGuardrailsGraphState(
            messages=[HumanMessage("payload")],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments={
                    self._UUID: Attachment(
                        id=uuid.UUID(self._UUID),
                        full_name="Tickets.csv",
                        mime_type="text/csv",
                    )
                }
            ),
        )

    @pytest.mark.asyncio
    async def test_agent_init_node_forwards_resolved_attachments(self, monkeypatch):
        """An Agent-scope PRE guardrail sees the file supplied as agent input."""
        from uipath.platform.guardrails import GuardrailAttachment

        fake = _patch_uipath(monkeypatch, reason="ok")
        attachment = GuardrailAttachment(
            id=self._UUID,
            file_name="Tickets.csv",
            mime_type="text/csv",
        )
        self._patch_resolver(monkeypatch, [attachment])

        _, node = create_agent_init_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        cmd = await node(self._state_with_attachment())

        assert cmd.goto == "ok"
        assert fake.guardrails.last_attachments == [attachment]

    @pytest.mark.asyncio
    async def test_llm_node_forwards_resolved_attachments(self, monkeypatch):
        from uipath.platform.guardrails import GuardrailAttachment

        fake = _patch_uipath(monkeypatch, reason="ok")
        attachment = GuardrailAttachment(
            id=self._UUID,
            file_name="Tickets.csv",
            mime_type="text/csv",
        )
        self._patch_resolver(monkeypatch, [attachment])

        _, node = create_llm_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        await node(self._state_with_attachment())

        assert fake.guardrails.last_attachments == [attachment]

    def _tool_pre_state(self, args):
        return AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "my_tool", "args": args, "id": "c1"}],
                )
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._state_with_attachment().inner_state.job_attachments
            ),
        )

    def _tool_post_state(self, content):
        return AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "my_tool", "args": {}, "id": "c1"}],
                ),
                ToolMessage(content=content, tool_call_id="c1"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._state_with_attachment().inner_state.job_attachments
            ),
        )

    @pytest.mark.asyncio
    async def test_tool_pre_node_judges_the_current_call_when_a_tool_is_called_twice(
        self, monkeypatch
    ):
        """One AI message, two calls to the same tool: after the first call's ToolMessage
        lands, the second evaluation must judge the second call's arguments and file,
        not the first call's (the tool node selects the call the same way)."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        other = "00000000-0000-4000-8000-000000000001"
        first_args = {"attachment": {"ID": other}, "question": "first"}
        second_args = {"attachment": {"ID": self._UUID}, "question": "second"}
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "my_tool", "args": first_args, "id": "c1"},
                        {"name": "my_tool", "args": second_args, "id": "c2"},
                    ],
                ),
                ToolMessage(content="first done", tool_call_id="c1"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._state_with_attachment().inner_state.job_attachments
            ),
        )

        _, node = create_tool_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        cmd = await node(state)

        assert cmd.goto == "ok"
        assert json.loads(fake.guardrails.last_text) == second_args
        assert [a.id for a in fake.guardrails.last_attachments] == [self._UUID]

    @pytest.mark.asyncio
    async def test_tool_post_node_judges_the_answered_call_when_a_tool_is_called_twice(
        self, monkeypatch
    ):
        """After the second of two calls returns, the post evaluation reads that
        call's result (the last ToolMessage), which here names the file."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        second_result = json.dumps(
            {
                "file": {
                    "ID": self._UUID,
                    "FullName": "Tickets.csv",
                    "MimeType": "text/csv",
                }
            }
        )
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "my_tool", "args": {"n": 1}, "id": "c1"},
                        {"name": "my_tool", "args": {"n": 2}, "id": "c2"},
                    ],
                ),
                ToolMessage(content="first done", tool_call_id="c1"),
                ToolMessage(content=second_result, tool_call_id="c2"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._state_with_attachment().inner_state.job_attachments
            ),
        )

        _, node = create_tool_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        await node(state)

        assert fake.guardrails.last_text == second_result
        assert [a.id for a in fake.guardrails.last_attachments] == [self._UUID]

    @pytest.mark.asyncio
    async def test_tool_pre_node_forwards_attachments_referenced_in_tool_args(
        self, monkeypatch
    ):
        """Before the tool runs, the judge reads the file the call names. The model
        passes ``{"ID": ...}`` only, so name and type come from the run's registry."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        args = {"attachment": {"ID": self._UUID}, "question": "summarize"}

        _, node = create_tool_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        cmd = await node(self._tool_pre_state(args))

        assert cmd.goto == "ok"
        assert json.loads(fake.guardrails.last_text) == args
        assert [
            a.model_dump(by_alias=True) for a in fake.guardrails.last_attachments
        ] == [{"id": self._UUID, "fileName": "Tickets.csv", "mimeType": "text/csv"}]

    @pytest.mark.asyncio
    async def test_tool_pre_node_ignores_registry_when_args_reference_nothing(
        self, monkeypatch
    ):
        """A tool call without a file forwards nothing even though the run holds one;
        otherwise every tool call would ship every file to the backend."""
        fake = _patch_uipath(monkeypatch, reason="ok")

        _, node = create_tool_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        await node(self._tool_pre_state({"q": 1}))

        assert fake.guardrails.last_attachments == []

    @pytest.mark.asyncio
    async def test_tool_post_node_forwards_attachment_returned_by_the_tool(
        self, monkeypatch
    ):
        """After the tool runs, the judge reads the file the result names."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        content = json.dumps(
            {
                "file": {
                    "ID": self._UUID,
                    "FullName": "Tickets.csv",
                    "MimeType": "text/csv",
                }
            }
        )

        _, node = create_tool_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        await node(self._tool_post_state(content))

        assert fake.guardrails.last_text == content
        assert [a.id for a in fake.guardrails.last_attachments] == [self._UUID]

    @pytest.mark.asyncio
    async def test_tool_post_node_with_plain_text_result_forwards_nothing(
        self, monkeypatch
    ):
        fake = _patch_uipath(monkeypatch, reason="ok")

        _, node = create_tool_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        await node(self._tool_post_state("tool output"))

        assert fake.guardrails.last_attachments == []

    @pytest.mark.asyncio
    async def test_node_without_an_attachment_source_reads_the_whole_registry(
        self, monkeypatch
    ):
        """No source means the guardrail judges the conversation so far."""
        from uipath.platform.guardrails import GuardrailScope

        fake = _patch_uipath(monkeypatch, reason="ok")

        _, node = _create_guardrail_node(
            self._judge_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
            lambda state: "payload",
            "ok",
            "nope",
        )
        cmd = await node(self._state_with_attachment())

        assert cmd.goto == "ok"
        assert [a.id for a in fake.guardrails.last_attachments] == [self._UUID]

    @pytest.mark.asyncio
    async def test_a_raising_attachment_source_says_nothing_about_files(
        self, monkeypatch
    ):
        """A source that blows up degrades to the text check: ``None``, not ``[]``,
        which would let a files-only guardrail pass unread."""
        from uipath.platform.guardrails import GuardrailScope

        fake = _patch_uipath(monkeypatch, reason="ok")

        def broken(_state):
            raise RuntimeError("boom")

        _, node = _create_guardrail_node(
            self._judge_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.POST_EXECUTION,
            lambda state: "payload",
            "ok",
            "nope",
            attachment_source=broken,
        )
        cmd = await node(self._state_with_attachment())

        assert cmd.goto == "ok"
        assert fake.guardrails.last_text == "payload"
        assert fake.guardrails.last_attachments is None

    @pytest.mark.asyncio
    async def test_tool_post_node_evaluates_without_files_when_the_result_cannot_be_read(
        self, monkeypatch
    ):
        """A file must never fail the run: if the result extractor blows up, the judge
        still sees the text payload, just without attachments."""
        fake = _patch_uipath(monkeypatch, reason="ok")

        def broken(_state):
            raise RuntimeError("boom")

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes._extract_tool_output_data",
            broken,
        )

        _, node = create_tool_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        cmd = await node(self._tool_post_state('{"ID": "not-json-but-mentions-ID"'))

        assert cmd.goto == "ok"
        assert fake.guardrails.last_text == '{"ID": "not-json-but-mentions-ID"'
        assert fake.guardrails.last_attachments is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "factory", [create_agent_init_guardrail_node, create_llm_guardrail_node]
    )
    async def test_agent_and_llm_pre_nodes_forward_files_scoped_attachments(
        self, monkeypatch, factory
    ):
        """Pre-execution at Agent and LLM scope with ``detectionScope = Files`` still hands
        the run's files to the judge (real resolver, nothing patched)."""
        from uipath.platform.guardrails.guardrails import EnumParameterValue

        fake = _patch_uipath(monkeypatch, reason="ok")
        guardrail = self._judge_guardrail()
        guardrail.validator_parameters = [
            EnumParameterValue.model_validate(
                {"$parameterType": "enum", "id": "detectionScope", "value": "Files"}
            )
        ]

        _, node = factory(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        await node(self._state_with_attachment())

        assert [a.id for a in fake.guardrails.last_attachments] == [self._UUID]

    _IN = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"
    _OUT = "5d1e2f3a-4b5c-4d6e-8f70-819a2b3c4d5e"

    @staticmethod
    def _scoped_guardrail(detection_scope: str) -> MagicMock:
        from uipath.platform.guardrails.guardrails import EnumParameterValue

        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Protected code"
        guardrail.validator_type = "intellectual_property"
        guardrail.validator_parameters = [
            EnumParameterValue.model_validate(
                {
                    "$parameterType": "enum",
                    "id": "detectionScope",
                    "value": detection_scope,
                }
            )
        ]
        return guardrail

    def _registry_with_input_and_output(self):
        from uipath.platform.attachments import Attachment

        return {
            self._IN: Attachment(
                id=uuid.UUID(self._IN), full_name="in.pdf", mime_type="application/pdf"
            ),
            self._OUT: Attachment(
                id=uuid.UUID(self._OUT), full_name="out.py", mime_type="text/x-python"
            ),
        }

    def _reference(self, attachment_id: str, name: str) -> dict[str, str]:
        return {"ID": attachment_id, "FullName": name, "MimeType": "text/x-python"}

    def _terminate_state(self, agent_result):
        return AgentGuardrailsGraphState(
            messages=[HumanMessage("payload")],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._registry_with_input_and_output(),
                agent_result=agent_result,
            ),
        )

    def _llm_post_state(self, tool_calls):
        return AgentGuardrailsGraphState(
            messages=[HumanMessage("go"), AIMessage(content="", tool_calls=tool_calls)],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._registry_with_input_and_output()
            ),
        )

    @staticmethod
    def _terminate_node(guardrail):
        _, node = create_agent_terminate_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        return node

    @pytest.mark.asyncio
    async def test_terminate_node_sends_only_the_files_the_output_references(
        self, monkeypatch
    ):
        """The input file is in the registry but not in the output, so it is not
        judged again as if the agent had produced it."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        result = {"summary": "done", "code": self._reference(self._OUT, "out.py")}

        node = self._terminate_node(self._scoped_guardrail("Both"))
        cmd = await node(self._terminate_state(result))

        assert cmd.goto == "ok"
        assert fake.guardrails.last_text == str(result)
        assert [
            a.model_dump(by_alias=True) for a in fake.guardrails.last_attachments
        ] == [{"id": self._OUT, "fileName": "out.py", "mimeType": "text/x-python"}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "agent_result",
        [{"summary": "no file here"}, None],
        ids=["no-reference", "no-result"],
    )
    async def test_terminate_node_with_no_referenced_file_sends_an_empty_list(
        self, monkeypatch, agent_result
    ):
        fake = _patch_uipath(monkeypatch, reason="ok")

        node = self._terminate_node(self._scoped_guardrail("Files"))
        await node(self._terminate_state(agent_result))

        assert fake.guardrails.last_attachments == []

    @pytest.mark.asyncio
    async def test_terminate_node_puts_an_empty_attachments_list_on_the_wire(
        self, httpx_mock, monkeypatch
    ):
        base = "https://cloud.uipath.com/org/tenant"
        monkeypatch.setenv("UIPATH_URL", base)
        monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "test-token")
        monkeypatch.setenv("UIPATH_TRACING_ENABLED", "False")
        httpx_mock.add_response(
            url=f"{base}/agentsruntime_/api/execution/guardrails/validate",
            method="POST",
            json={"result": "PASSED", "details": "no files were supplied"},
        )
        guardrail = BuiltInValidatorGuardrail.model_validate(
            {
                "$guardrailType": "builtInValidator",
                "id": "ip-code-files",
                "name": "Protected code in files",
                "description": "",
                "enabledForEvals": True,
                "selector": {"scopes": ["Agent"]},
                "validatorType": "intellectual_property",
                "validatorParameters": [
                    {"$parameterType": "enum", "id": "detectionScope", "value": "Files"}
                ],
            }
        )

        cmd = await self._terminate_node(guardrail)(
            self._terminate_state({"summary": "no file here"})
        )

        assert cmd.goto == "ok"
        [request] = httpx_mock.get_requests()
        assert json.loads(request.content)["attachments"] == []

    @pytest.mark.asyncio
    async def test_terminate_node_skips_an_id_the_run_never_held(self, monkeypatch):
        fake = _patch_uipath(monkeypatch, reason="ok")
        unknown = str(uuid.uuid4())

        node = self._terminate_node(self._scoped_guardrail("Files"))
        await node(self._terminate_state({"code": self._reference(unknown, "x.py")}))

        assert fake.guardrails.last_attachments == []

    @pytest.mark.asyncio
    async def test_terminate_node_flags_the_referenced_file_by_name(self, monkeypatch):
        validation = GuardrailValidationResult.model_validate(
            {
                "result": GuardrailValidationResultType.VALIDATION_FAILED,
                "reason": "protected code",
                "flaggedAttachmentIds": [self._OUT.upper()],
            }
        )
        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FakeUiPath(validation),
        )

        node = self._terminate_node(self._scoped_guardrail("Files"))
        cmd = await node(
            self._terminate_state({"code": self._reference(self._OUT, "out.py")})
        )

        assert cmd.goto == "nope"
        assert cmd.update["inner_state"]["guardrail_flagged_file_names"] == ["out.py"]

    @pytest.mark.asyncio
    async def test_llm_post_node_sends_the_file_the_tool_call_references(
        self, monkeypatch
    ):
        fake = _patch_uipath(monkeypatch, reason="ok")
        args = {"summary": "done", "code": self._reference(self._OUT, "out.py")}

        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        await node(
            self._llm_post_state([{"name": "end_execution", "args": args, "id": "c1"}])
        )

        assert json.loads(fake.guardrails.last_text) == {"end_execution": args}
        assert [a.file_name for a in fake.guardrails.last_attachments] == ["out.py"]

    @pytest.mark.asyncio
    async def test_llm_post_node_with_inline_file_content_sends_an_empty_list(
        self, monkeypatch
    ):
        """Create-file content is text the LLM wrote; it is judged as the payload, and
        no registered file is attached to it."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        args = {"fileName": "out.py", "content": "import pygame"}

        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.POST_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        await node(
            self._llm_post_state([{"name": "create_file", "args": args, "id": "c1"}])
        )

        assert fake.guardrails.last_attachments == []

    _NEW = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
    _CHECK = files_sent_key(
        "llm_pre_execution_protected_code", _scoped_guardrail("Files")
    )

    def _llm_pre_state(
        self,
        *new: AnyMessage,
        analyzed: str = _IN,
        held_since: bool = False,
        sent: tuple[str, ...] = (),
        prompt: str = "Screen the CV.",
    ) -> AgentGuardrailsGraphState:
        """Before the next model call; with ``new``, after the model's first answer.

        The user prompt embeds the input files as JSON, as a low-code agent's does.
        With ``held_since`` the run has held a third file since that answer; with
        ``sent`` an earlier input check sent those files."""
        from uipath.platform.attachments import Attachment

        prompt = (
            f"{prompt} CV: {json.dumps(self._reference(self._IN.upper(), 'in'))} "
            f"Code: {json.dumps(self._reference(self._OUT, 'out.py'))}"
        )
        call = {"name": "analyze", "args": {"f": {"ID": analyzed}}, "id": "c1"}
        answered = [AIMessage(content="", tool_calls=[call]), *new] if new else []
        registry = self._registry_with_input_and_output()
        if held_since:
            registry[self._NEW] = Attachment(
                id=uuid.UUID(self._NEW),
                full_name="new.pdf",
                mime_type="application/pdf",
            )
        return AgentGuardrailsGraphState(
            messages=[SystemMessage("system"), HumanMessage(prompt), *answered],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=registry,
                guardrail_files_sent={self._CHECK: list(sent)} if sent else {},
            ),
        )

    async def _llm_pre_check(
        self,
        monkeypatch: MonkeyPatch,
        state: AgentGuardrailsGraphState,
        guardrail: Any = None,
    ) -> tuple[str, list[GuardrailAttachment], Any]:
        """The text and the files the LLM input check sent, and its command."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        _, node = create_llm_guardrail_node(
            guardrail=guardrail or self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        command = await node(state)
        text, attachments = fake.guardrails.last_text, fake.guardrails.last_attachments
        assert text is not None
        assert attachments is not None
        return text, attachments, command

    @staticmethod
    def _recorded(command: Any) -> Any:
        return command.update["inner_state"].get("guardrail_files_sent")

    @staticmethod
    def _text_result() -> ToolMessage:
        return ToolMessage("It is a CV.", name="analyze", tool_call_id="c1")

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_every_held_file_first_and_records_them(
        self, monkeypatch
    ):
        _, sent, command = await self._llm_pre_check(monkeypatch, self._llm_pre_state())

        assert [a.id for a in sent] == [self._IN, self._OUT]
        assert self._recorded(command) == {self._CHECK: [self._IN, self._OUT]}

    @pytest.mark.asyncio
    async def test_llm_pre_node_does_not_resend_the_files_it_sent(self, monkeypatch):
        state = self._llm_pre_state(self._text_result(), sent=(self._IN, self._OUT))

        text, sent, command = await self._llm_pre_check(monkeypatch, state)

        assert json.loads(text) == {"analyze": "It is a CV."}
        assert sent == []
        assert self._recorded(command) is None

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_the_file_a_tool_result_brings_once(
        self, monkeypatch
    ):
        from uipath_langchain.agent.react.reducers import merge_objects

        content = json.dumps({"report": self._reference(self._NEW, "new.pdf")})
        result = ToolMessage(content, name="analyze", tool_call_id="c1")
        state = self._llm_pre_state(result, held_since=True, sent=(self._IN, self._OUT))

        _, sent, command = await self._llm_pre_check(monkeypatch, state)
        state.inner_state = merge_objects(
            state.inner_state, command.update["inner_state"]
        )
        _, again, _ = await self._llm_pre_check(monkeypatch, state)

        assert [a.file_name for a in sent] == ["new.pdf"]
        assert self._recorded(command) == {self._CHECK: [self._NEW]}
        assert again == []

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_a_file_held_after_a_message_named_it(
        self, monkeypatch
    ):
        """A user names a file the run doesn't hold, and the run holds it later. Its id
        in an earlier message is no check of the file."""
        state = self._llm_pre_state(
            self._text_result(),
            analyzed=self._NEW,
            held_since=True,
            sent=(self._IN, self._OUT),
            prompt=f"Screen the CV, then read {self._NEW}.",
        )

        _, sent, _ = await self._llm_pre_check(monkeypatch, state)

        assert [a.file_name for a in sent] == ["new.pdf"]

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_the_files_of_a_history_on_its_first_check(
        self, monkeypatch
    ):
        state = self._llm_pre_state(
            self._text_result(),
            AIMessage("The CV is fine."),
            HumanMessage("And the next one?"),
        )

        text, sent, _ = await self._llm_pre_check(monkeypatch, state)

        assert json.loads(text) == {"User prompt": "And the next one?"}
        assert [a.id for a in sent] == [self._IN, self._OUT]

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_the_files_a_new_user_message_carries(
        self, monkeypatch
    ):
        attached = {"id": self._NEW, "full_name": "new.pdf", "mime_type": "text/csv"}
        state = self._llm_pre_state(
            self._text_result(),
            AIMessage("The CV is fine."),
            HumanMessage(
                "And this one?", additional_kwargs={"attachments": [attached]}
            ),
            held_since=True,
            sent=(self._IN, self._OUT),
        )

        _, sent, _ = await self._llm_pre_check(monkeypatch, state)

        assert [a.file_name for a in sent] == ["new.pdf"]

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_five_files_then_the_rest(self, monkeypatch):
        from uipath.platform.attachments import Attachment

        ids = [str(uuid.uuid4()) for _ in range(7)]
        state = self._llm_pre_state(self._text_result())
        state.inner_state.job_attachments = {
            key: Attachment(
                id=uuid.UUID(key), full_name=f"{i}.pdf", mime_type="application/pdf"
            )
            for i, key in enumerate(ids)
        }

        _, first, command = await self._llm_pre_check(monkeypatch, state)
        state.inner_state.guardrail_files_sent = self._recorded(command)
        _, second, _ = await self._llm_pre_check(monkeypatch, state)

        assert [a.id for a in first] == ids[:5]
        assert [a.id for a in second] == ids[5:]

    @pytest.mark.asyncio
    async def test_llm_pre_node_keeps_a_record_per_guardrail(self, monkeypatch):
        """A guardrail added later checks every held file, whatever another sent."""
        added = self._scoped_guardrail("Files")
        added.name = "Added"
        state = self._llm_pre_state(self._text_result(), sent=(self._IN, self._OUT))

        _, sent, command = await self._llm_pre_check(monkeypatch, state, added)

        assert [a.id for a in sent] == [self._IN, self._OUT]
        assert self._recorded(command) == {
            files_sent_key("llm_pre_execution_added", added): [self._IN, self._OUT]
        }

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_the_files_again_once_a_guardrail_checks_otherwise(
        self, monkeypatch
    ):
        """Same name, files and text now: the files were never checked that way."""
        state = self._llm_pre_state(self._text_result(), sent=(self._IN, self._OUT))

        _, sent, command = await self._llm_pre_check(
            monkeypatch, state, self._scoped_guardrail("Both")
        )

        assert [a.id for a in sent] == [self._IN, self._OUT]
        assert self._CHECK not in self._recorded(command)

    @pytest.mark.asyncio
    async def test_llm_pre_node_leaves_a_failed_checks_files_to_its_action(
        self, monkeypatch
    ):
        fake = _patch_uipath(
            monkeypatch, result=GuardrailValidationResultType.VALIDATION_FAILED
        )
        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        command = await node(self._llm_pre_state())

        assert command.goto == "nope"
        assert fake.guardrails.last_attachments
        assert self._recorded(command) is None
        assert command.update["inner_state"]["guardrail_files_sent_pending"] == {
            self._CHECK: [self._IN, self._OUT]
        }

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_every_held_file_when_its_record_cannot_be_read(
        self, monkeypatch
    ):
        state = self._llm_pre_state(self._text_result())
        state.inner_state.guardrail_files_sent = {self._CHECK: 5}  # type: ignore[dict-item]

        _, sent, _ = await self._llm_pre_check(monkeypatch, state)

        assert [a.id for a in sent] == [self._IN, self._OUT]

    @pytest.mark.asyncio
    async def test_llm_pre_node_retried_on_the_text_records_no_file(self, monkeypatch):
        import httpx
        from uipath.platform.errors import EnrichedException

        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )
        passed = GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED, reason=""
        )

        class RejectingFiles:
            def evaluate_guardrail(self, text, guardrail, *, attachments=None, **_):
                if attachments:
                    raise rejection
                return passed

        class FakeUiPath:
            guardrails = RejectingFiles()

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FakeUiPath(),
        )
        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Both"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        command = await node(self._llm_pre_state())

        assert command.goto == "ok"
        assert self._recorded(command) is None

    async def _inline_media_check(
        self,
        monkeypatch: MonkeyPatch,
        state: AgentGuardrailsGraphState,
        guardrail: Any,
        *,
        result: GuardrailValidationResultType = GuardrailValidationResultType.PASSED,
    ) -> tuple[Any, FakeUploads, Any]:
        """The service, the uploads and the command of one LLM input check."""
        fake = _patch_uipath(monkeypatch, result=result, reason="ok")
        uploads = patch_uploads(monkeypatch)
        monkeypatch.setattr(fake, "attachments", uploads, raising=False)
        monkeypatch.setattr(fake, "jobs", uploads, raising=False)
        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        return fake.guardrails, uploads, await node(state)

    @staticmethod
    def _tool_returned(*content: Any) -> AgentGuardrailsGraphState:
        """Before the model reads what a tool returned, in a run without files."""
        call = {"name": "read_card", "args": {}, "id": "c1"}
        return AgentGuardrailsGraphState(
            messages=[
                HumanMessage("Read the card."),
                AIMessage(content="", tool_calls=[call]),
                ToolMessage(list(content), name="read_card", tool_call_id="c1"),
            ]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result", "goto", "record"),
        [
            (GuardrailValidationResultType.PASSED, "ok", "guardrail_files_sent"),
            (
                GuardrailValidationResultType.VALIDATION_FAILED,
                "nope",
                "guardrail_files_sent_pending",
            ),
        ],
        ids=["passed", "failed"],
    )
    async def test_llm_pre_node_checks_an_image_a_tool_returned_without_text(
        self,
        monkeypatch: MonkeyPatch,
        result: GuardrailValidationResultType,
        goto: str,
        record: str,
    ) -> None:
        service, uploads, command = await self._inline_media_check(
            monkeypatch,
            self._tool_returned(mcp_image()),
            self._scoped_guardrail("Files"),
            result=result,
        )

        [(name, content)] = uploads.files
        inner_state = command.update["inner_state"]
        assert content == png("a card")
        assert service.call_count == 1
        assert service.last_text == NO_TEXT_PLACEHOLDER
        assert service.last_attachments == [
            GuardrailAttachment(
                id=uploads.ids[0], file_name=name, mime_type="image/png"
            )
        ]
        assert command.goto == goto
        assert inner_state[record] == {self._CHECK: uploads.ids}
        assert "job_attachments" not in inner_state

    @pytest.mark.asyncio
    async def test_llm_pre_node_sends_inline_media_ahead_of_the_held_files(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        from uipath.platform.attachments import Attachment

        held = [str(uuid.uuid4()) for _ in range(5)]
        state = self._tool_returned({"type": "text", "text": "Here."}, mcp_image())
        state.inner_state.job_attachments = {
            key: Attachment(
                id=uuid.UUID(key), full_name=f"{i}.pdf", mime_type="application/pdf"
            )
            for i, key in enumerate(held)
        }
        guardrail = self._scoped_guardrail("Both")

        service, uploads, command = await self._inline_media_check(
            monkeypatch, state, guardrail
        )
        assert json.loads(service.last_text) == {"read_card": "Here."}
        assert [a.id for a in service.last_attachments] == [*uploads.ids, *held[:4]]

        state.inner_state.guardrail_files_sent = self._recorded(command)
        state.messages += [AIMessage("A card."), HumanMessage("Thanks.")]
        service, uploads, _ = await self._inline_media_check(
            monkeypatch, state, guardrail
        )
        assert uploads.files == []
        assert [a.id for a in service.last_attachments] == held[4:]

    @pytest.mark.asyncio
    async def test_llm_pre_node_ends_the_run_on_an_image_given_as_a_url(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        from uipath_langchain.agent.exceptions import (
            AgentRuntimeError,
            AgentRuntimeErrorCode,
        )

        fake = _patch_uipath(monkeypatch, reason="ok")
        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        with pytest.raises(AgentRuntimeError) as raised:
            await node(
                self._tool_returned(
                    {"type": "image", "url": "https://example.com/card.png"}
                )
            )

        assert raised.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        assert "'Protected code'" in raised.value.error_info.detail
        assert fake.guardrails.call_count == 0

    @staticmethod
    def _patch_rejecting_service(
        monkeypatch: MonkeyPatch, rejects: Callable[[GuardrailAttachment], bool]
    ) -> tuple[list[list[str]], FakeUploads]:
        """A service that answers 400 to a request with a file it ``rejects``, and
        finds a violation in any other file; the ids of each request, the uploads."""
        import httpx
        from uipath.platform.errors import EnrichedException

        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )
        requests: list[list[str]] = []

        def evaluate_guardrail(
            text: str, guardrail: Any, *, attachments: Any = None, **_: Any
        ) -> GuardrailValidationResult:
            requests.append([a.id for a in attachments or []])
            if any(rejects(a) for a in attachments or []):
                raise rejection
            return GuardrailValidationResult(
                result=GuardrailValidationResultType.VALIDATION_FAILED
                if attachments
                else GuardrailValidationResultType.PASSED,
                reason="",
            )

        uploads = patch_uploads(monkeypatch)
        client = SimpleNamespace(
            guardrails=SimpleNamespace(evaluate_guardrail=evaluate_guardrail),
            attachments=uploads,
            jobs=uploads,
        )
        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath", lambda: client
        )
        return requests, uploads

    def _an_image_beside(
        self, *held_names: str, text: str = "Here."
    ) -> AgentGuardrailsGraphState:
        """A tool returned text and an image, in a run that holds these files."""
        from uipath.platform.attachments import Attachment

        state = self._tool_returned({"type": "text", "text": text}, mcp_image())
        state.inner_state.job_attachments = {
            str(key): Attachment(id=key, full_name=name, mime_type="application/pdf")
            for name in held_names
            for key in [uuid.uuid4()]
        }
        return state

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text", ["Here.", ""], ids=["with-text", "no-text"])
    async def test_llm_pre_node_still_checks_the_image_when_a_held_file_is_rejected(
        self, monkeypatch: MonkeyPatch, text: str
    ) -> None:
        """The service takes a name of at most 260 UTF-16 units: 140 emoji are 280."""
        requests, uploads = self._patch_rejecting_service(
            monkeypatch, lambda a: len(a.file_name.encode("utf-16-le")) // 2 > 260
        )
        state = self._an_image_beside("\N{GRINNING FACE}" * 140, text=text)
        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Both"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        command = await node(state)

        [held] = state.inner_state.job_attachments
        assert requests == [[*uploads.ids, held], uploads.ids]
        assert command.goto == "nope"
        [recorded] = command.update["inner_state"][
            "guardrail_files_sent_pending"
        ].values()
        assert recorded == uploads.ids

    @pytest.mark.asyncio
    @pytest.mark.parametrize("held_names", [(), ("cv.pdf",)], ids=["alone", "held"])
    async def test_llm_pre_node_ends_the_run_when_the_service_rejects_the_image(
        self, monkeypatch: MonkeyPatch, held_names: tuple[str, ...]
    ) -> None:
        from uipath_langchain.agent.exceptions import (
            AgentRuntimeError,
            AgentRuntimeErrorCode,
        )

        requests, uploads = self._patch_rejecting_service(monkeypatch, lambda a: True)
        state = self._an_image_beside(*held_names)
        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Both"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        with pytest.raises(AgentRuntimeError) as raised:
            await node(state)

        assert raised.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        assert "'Protected code'" in raised.value.error_info.detail
        held = list(state.inner_state.job_attachments)
        assert requests == [*([[*uploads.ids, *held]] if held else []), uploads.ids]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scope", ["Text", "Both"], ids=["text", "byo"])
    async def test_llm_pre_node_uploads_nothing_for_a_guardrail_that_reads_text_only(
        self, monkeypatch: MonkeyPatch, scope: str
    ) -> None:
        guardrail = self._scoped_guardrail(scope)
        if scope == "Both":
            guardrail.byo_validator_name = "my-validator"

        service, uploads, command = await self._inline_media_check(
            monkeypatch,
            self._tool_returned({"type": "text", "text": "Here."}, mcp_image()),
            guardrail,
        )

        assert uploads.files == []
        assert service.call_count == 1
        assert not service.last_attachments
        assert command.goto == "ok"

    @pytest.mark.asyncio
    async def test_llm_pre_node_reads_an_image_tagged_with_a_held_file_as_that_file(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        tagged = {
            "type": "image",
            "base64": "iVBORw0=",
            "mime_type": "image/png",
            "extras": {"uipath_attachment_id": self._IN},
        }
        state = self._tool_returned(tagged)
        state.inner_state.job_attachments = self._registry_with_input_and_output()

        service, uploads, _ = await self._inline_media_check(
            monkeypatch, state, self._scoped_guardrail("Files")
        )

        assert uploads.files == []
        assert [a.id for a in service.last_attachments] == [self._IN, self._OUT]

    @pytest.mark.asyncio
    async def test_an_agent_init_node_uploads_no_inline_media(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        fake = _patch_uipath(monkeypatch, reason="ok")
        uploads = patch_uploads(monkeypatch)
        _, node = create_agent_init_guardrail_node(
            guardrail=self._scoped_guardrail("Both"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        await node(
            AgentGuardrailsGraphState(
                messages=[HumanMessage(["Read it.", mcp_image()])]
            )
        )

        assert uploads.files == []
        assert fake.guardrails.last_attachments == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "factory,stage",
        [
            (create_agent_init_guardrail_node, ExecutionStage.PRE_EXECUTION),
            (create_agent_terminate_guardrail_node, ExecutionStage.POST_EXECUTION),
            (create_llm_guardrail_node, ExecutionStage.PRE_EXECUTION),
            (create_llm_guardrail_node, ExecutionStage.POST_EXECUTION),
            (
                partial(create_tool_guardrail_node, tool_name="my_tool"),
                ExecutionStage.PRE_EXECUTION,
            ),
            (
                partial(create_tool_guardrail_node, tool_name="my_tool"),
                ExecutionStage.POST_EXECUTION,
            ),
        ],
        ids=["agent-pre", "agent-post", "llm-pre", "llm-post", "tool-pre", "tool-post"],
    )
    async def test_text_scope_says_nothing_about_files(
        self, monkeypatch, factory, stage
    ):
        """Every source mentions the output file here, yet a text-only guardrail sends
        no ``attachments`` at all."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        reference = self._reference(self._OUT, "out.py")
        # Before the next model call, the LLM input check reads the tool's result.
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "my_tool", "args": {"f": reference}, "id": "c1"}
                    ],
                ),
                ToolMessage(content=json.dumps({"f": reference}), tool_call_id="c1"),
            ]
            if stage == ExecutionStage.POST_EXECUTION
            or factory is create_llm_guardrail_node
            # The agent input check reads the run's input text.
            else [HumanMessage("payload")]
            if factory is create_agent_init_guardrail_node
            else [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "my_tool", "args": {"f": reference}, "id": "c1"}
                    ],
                )
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._registry_with_input_and_output(),
                agent_result={"f": reference},
            ),
        )

        _, node = factory(
            guardrail=self._scoped_guardrail("Text"),
            execution_stage=stage,
            success_node="ok",
            failure_node="nope",
        )
        await node(state)

        assert fake.guardrails.call_count == 1
        assert fake.guardrails.last_attachments is None

    @pytest.mark.asyncio
    async def test_an_llm_check_with_files_but_no_text_sends_the_placeholder(
        self, monkeypatch
    ):
        fake = _patch_uipath(monkeypatch, reason="ok")
        state = AgentGuardrailsGraphState(
            # The first model call, on an input of files only.
            messages=[HumanMessage("")],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._registry_with_input_and_output()
            ),
        )
        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        await node(state)

        assert fake.guardrails.last_text == NO_TEXT_PLACEHOLDER
        assert fake.guardrails.last_attachments

    @pytest.mark.asyncio
    async def test_an_agent_init_check_with_files_but_no_text_sends_the_placeholder(
        self, monkeypatch
    ):
        fake = _patch_uipath(monkeypatch, reason="ok")
        state = AgentGuardrailsGraphState(
            # A run started with files and no text input.
            messages=[HumanMessage("")],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._registry_with_input_and_output()
            ),
        )
        _, node = create_agent_init_guardrail_node(
            guardrail=self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        await node(state)

        assert fake.guardrails.last_text == NO_TEXT_PLACEHOLDER
        assert fake.guardrails.last_attachments

    @pytest.mark.asyncio
    async def test_rejected_files_with_no_text_end_the_run(self, monkeypatch):
        """Without the files, a check of the no-text placeholder would read nothing."""
        import httpx
        from uipath.platform.errors import EnrichedException

        from uipath_langchain.agent.exceptions import (
            AgentRuntimeError,
            AgentRuntimeErrorCode,
        )

        calls: list[Any] = []
        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )

        class RejectingGuardrails:
            def evaluate_guardrail(self, text, guardrail, *, attachments=None, **_):
                calls.append(attachments)
                raise rejection

        class RejectingUiPath:
            guardrails = RejectingGuardrails()

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: RejectingUiPath(),
        )
        state = AgentGuardrailsGraphState(
            # The first model call, on an input of files only.
            messages=[HumanMessage("")],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments=self._registry_with_input_and_output()
            ),
        )
        _, node = create_llm_guardrail_node(
            guardrail=self._scoped_guardrail("Files"),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        with pytest.raises(AgentRuntimeError) as raised:
            await node(state)

        assert raised.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_a_400_on_an_empty_list_propagates(self, monkeypatch):
        """Only rejected references are retried without them; with none sent, the 400
        is about something else and must surface."""
        import httpx
        from uipath.platform.errors import EnrichedException

        calls: list[Any] = []
        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )

        class FailingGuardrails:
            def evaluate_guardrail(
                self,
                text,
                guardrail,
                *,
                attachments=None,
                termination_mode=None,
                scope=None,
                execution_stage=None,
                action_type=None,
            ):
                calls.append(attachments)
                raise rejection

        class FailingUiPath:
            guardrails = FailingGuardrails()

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FailingUiPath(),
        )

        node = self._terminate_node(self._scoped_guardrail("Files"))
        with pytest.raises(EnrichedException):
            await node(self._terminate_state({"summary": "no file"}))

        assert calls == [[]]

    @pytest.mark.asyncio
    async def test_attachment_rejection_falls_back_to_text_only(self, monkeypatch):
        """A 400 on a request that carried attachments must not kill the run: the backend
        rejected the file references, so evaluate the text payload alone."""
        import httpx
        from uipath.platform.errors import EnrichedException
        from uipath.platform.guardrails import GuardrailAttachment

        calls: list[list[GuardrailAttachment] | None] = []
        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad url"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )

        class FlakyGuardrails:
            def evaluate_guardrail(
                self,
                text,
                guardrail,
                *,
                attachments=None,
                termination_mode=None,
                scope=None,
                execution_stage=None,
                action_type=None,
            ):
                calls.append(attachments)
                if attachments:
                    raise rejection
                return GuardrailValidationResult(
                    result=GuardrailValidationResultType.PASSED, reason="ok"
                )

        class FlakyUiPath:
            guardrails = FlakyGuardrails()

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FlakyUiPath(),
        )
        attachment = GuardrailAttachment(
            id=self._UUID,
            file_name="a.csv",
            mime_type="text/csv",
        )
        self._patch_resolver(monkeypatch, [attachment])

        _, node = create_agent_init_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        cmd = await node(self._state_with_attachment())

        assert cmd.goto == "ok"
        assert calls == [[attachment], None]

    @pytest.mark.asyncio
    async def test_non_attachment_400_still_propagates(self, monkeypatch):
        """Only an attachment-caused 400 is absorbed; a 400 without attachments is real."""
        import httpx
        from uipath.platform.errors import EnrichedException

        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )

        class FailingGuardrails:
            def evaluate_guardrail(
                self,
                text,
                guardrail,
                *,
                attachments=None,
                termination_mode=None,
                scope=None,
                execution_stage=None,
                action_type=None,
            ):
                raise rejection

        class FailingUiPath:
            guardrails = FailingGuardrails()

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FailingUiPath(),
        )
        self._patch_resolver(monkeypatch, [])

        _, node = create_agent_init_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        with pytest.raises(EnrichedException):
            await node(AgentGuardrailsGraphState(messages=[HumanMessage("payload")]))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_attachment", [True, False])
    async def test_centralized_block_of_the_check_stops_the_run(
        self, monkeypatch, with_attachment
    ):
        """A check the AI Trust Layer policy blocked is not retried without the files
        and never reaches the guardrail's action: the run stops."""
        import httpx
        from uipath.platform.errors import EnrichedException
        from uipath.platform.guardrails import GuardrailAttachment

        from uipath_langchain.agent.exceptions import (
            AgentRuntimeError,
            AgentRuntimeErrorCode,
        )

        calls: list[list[GuardrailAttachment] | None] = []
        response = httpx.Response(
            400,
            request=httpx.Request(
                "POST",
                "https://cloud.uipath.com/org/tenant/agentsruntime_/api/execution/guardrails/validate",
            ),
            headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
            json={
                "statusCode": 400,
                "message": "Request rejected due to Centralized guardrails "
                "Harmful content: Violence found in jane.doe@example.com",
                "problem": {"errorCode": "Agent.CentralizedGuardrailBlocked"},
            },
        )
        status_error = httpx.HTTPStatusError(
            "400", request=response.request, response=response
        )
        blocked = EnrichedException(status_error)
        blocked.__cause__ = status_error  # as the SDK's `raise ... from e` does

        class BlockedGuardrails:
            def evaluate_guardrail(
                self,
                text,
                guardrail,
                *,
                attachments=None,
                termination_mode=None,
                scope=None,
                execution_stage=None,
                action_type=None,
            ):
                calls.append(attachments)
                raise blocked

        class BlockedUiPath:
            guardrails = BlockedGuardrails()

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: BlockedUiPath(),
        )
        attachment = GuardrailAttachment(
            id=self._UUID, file_name="cv.pdf", mime_type="application/pdf"
        )
        self._patch_resolver(monkeypatch, [attachment] if with_attachment else [])

        guardrail = self._judge_guardrail()
        _, node = create_agent_init_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        with pytest.raises(AgentRuntimeError) as raised:
            await node(self._state_with_attachment())

        error = raised.value.error_info
        assert error.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
        )
        assert "Centralized guardrails Harmful content" in error.detail
        assert "jane.doe@example.com" not in error.detail
        assert raised.value.__cause__ is blocked
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_payload_generator_runs_once_per_evaluation(self, monkeypatch):
        """Regression guard: the generator used to run twice — once for observability
        metadata and once inside the evaluator — which would double every resolution."""
        calls = []
        _patch_uipath(monkeypatch)
        self._patch_resolver(monkeypatch, [])

        def counting_get_message_content(msg):
            calls.append(1)
            return "payload"

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.get_message_content",
            counting_get_message_content,
        )

        _, node = create_agent_init_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        await node(AgentGuardrailsGraphState(messages=[HumanMessage("payload")]))

        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_node_still_passes_when_no_attachment_resolved(self, monkeypatch):
        """The low-code node is fail-closed, so resolution must absorb its own errors."""
        fake = _patch_uipath(monkeypatch, reason="ok")
        self._patch_resolver(monkeypatch, [])

        _, node = create_agent_init_guardrail_node(
            guardrail=self._judge_guardrail(),
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )

        cmd = await node(self._state_with_attachment())

        assert cmd.goto == "ok"
        assert fake.guardrails.last_attachments == []


class TestGuardrailFlaggedFileNames:
    """The evaluation node writes the names of the files the guardrail service flagged
    to ``inner_state.guardrail_flagged_file_names`` on every outcome."""

    _CSV = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"
    _PDF = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"

    @classmethod
    def _references(cls):
        from uipath.platform.guardrails import GuardrailAttachment

        return [
            GuardrailAttachment(id=cls._CSV, file_name="a.csv", mime_type="text/csv"),
            GuardrailAttachment(
                id=cls._PDF, file_name="b.pdf", mime_type="application/pdf"
            ),
        ]

    @staticmethod
    def _result(result, flagged_ids):
        validation = GuardrailValidationResult.model_validate(
            {"result": result, "reason": "r", "flaggedAttachmentIds": flagged_ids}
        )
        assert validation.flagged_attachment_ids == flagged_ids, (
            "uipath-core predates GuardrailValidationResult.flagged_attachment_ids"
        )
        return validation

    @classmethod
    def _patch(cls, monkeypatch, result, flagged_ids, references):
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FakeUiPath(cls._result(result, flagged_ids)),
        )
        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.resolve_guardrail_attachments",
            AsyncMock(return_value=references),
        )

    @staticmethod
    async def _run_node():
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _, node = create_agent_init_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        return await node(AgentGuardrailsGraphState(messages=[HumanMessage("payload")]))

    @pytest.mark.asyncio
    async def test_failure_writes_the_flagged_names_matching_ids_case_insensitively(
        self, monkeypatch
    ):
        self._patch(
            monkeypatch,
            GuardrailValidationResultType.VALIDATION_FAILED,
            [self._PDF.upper()],
            self._references(),
        )

        cmd = await self._run_node()

        assert cmd.goto == "nope"
        assert cmd.update["inner_state"]["guardrail_flagged_file_names"] == ["b.pdf"]

    @pytest.mark.asyncio
    async def test_names_keep_the_order_sent(self, monkeypatch):
        self._patch(
            monkeypatch,
            GuardrailValidationResultType.VALIDATION_FAILED,
            [self._PDF, self._CSV],
            self._references(),
        )

        cmd = await self._run_node()

        assert cmd.update["inner_state"]["guardrail_flagged_file_names"] == [
            "a.csv",
            "b.pdf",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result", "flagged_ids"),
        [
            (GuardrailValidationResultType.PASSED, None),
            (GuardrailValidationResultType.VALIDATION_FAILED, None),
            (GuardrailValidationResultType.VALIDATION_FAILED, []),
        ],
    )
    async def test_no_flagged_ids_writes_none(self, monkeypatch, result, flagged_ids):
        self._patch(monkeypatch, result, flagged_ids, self._references())

        cmd = await self._run_node()

        assert "guardrail_flagged_file_names" in cmd.update["inner_state"]
        assert cmd.update["inner_state"]["guardrail_flagged_file_names"] is None

    @pytest.mark.asyncio
    async def test_ids_that_match_no_sent_reference_are_dropped(self, monkeypatch):
        self._patch(
            monkeypatch,
            GuardrailValidationResultType.VALIDATION_FAILED,
            ["11111111-2222-3333-4444-555555555555", "not-a-uuid", "", self._CSV],
            self._references(),
        )

        cmd = await self._run_node()

        assert cmd.update["inner_state"]["guardrail_flagged_file_names"] == ["a.csv"]

    @pytest.mark.asyncio
    async def test_flagged_ids_without_sent_references_write_none(self, monkeypatch):
        self._patch(
            monkeypatch,
            GuardrailValidationResultType.VALIDATION_FAILED,
            [self._CSV],
            [],
        )

        cmd = await self._run_node()

        assert cmd.update["inner_state"]["guardrail_flagged_file_names"] is None

    @pytest.mark.asyncio
    async def test_deterministic_guardrail_writes_none(self, monkeypatch):
        from uipath.core.guardrails import DeterministicGuardrail

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes._evaluate_deterministic_guardrail",
            lambda *args, **kwargs: self._result(
                GuardrailValidationResultType.VALIDATION_FAILED, [self._CSV]
            ),
        )
        guardrail = MagicMock(spec=DeterministicGuardrail)
        guardrail.name = "Deterministic"
        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "my_tool", "args": {"x": 1}, "id": "c1"}],
                )
            ]
        )

        cmd = await node(state)

        assert cmd.goto == "nope"
        assert "guardrail_flagged_file_names" in cmd.update["inner_state"]
        assert cmd.update["inner_state"]["guardrail_flagged_file_names"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result", "flagged_ids", "expected"),
        [
            (GuardrailValidationResultType.PASSED, None, None),
            (GuardrailValidationResultType.VALIDATION_FAILED, [_PDF], ["b.pdf"]),
        ],
    )
    async def test_a_value_from_an_earlier_guardrail_never_survives_the_merge(
        self, monkeypatch, result, flagged_ids, expected
    ):
        from uipath_langchain.agent.react.reducers import merge_objects

        stale = InnerAgentGuardrailsGraphState(guardrail_flagged_file_names=["a.csv"])
        self._patch(monkeypatch, result, flagged_ids, self._references())

        cmd = await self._run_node()
        merged = merge_objects(stale, cmd.update["inner_state"])

        assert merged.guardrail_flagged_file_names == expected

    def test_state_without_the_key_loads(self):
        state = InnerAgentGuardrailsGraphState.model_validate(
            {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "r",
                "guardrail_span_id": "span-1",
            }
        )

        assert state.guardrail_flagged_file_names is None


class TestGuardrailAttachmentsState:
    """The evaluation node writes the files the guardrail was sent, as plain dicts, to
    ``inner_state.guardrail_attachments`` on every outcome."""

    _CSV = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"
    _PDF = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"

    @classmethod
    def _references(cls):
        from uipath.platform.guardrails import GuardrailAttachment

        return [
            GuardrailAttachment(id=cls._CSV, file_name="a.csv", mime_type="text/csv"),
            GuardrailAttachment(
                id=cls._PDF, file_name="b.pdf", mime_type="application/pdf"
            ),
        ]

    _SENT = [
        {"id": _CSV, "file_name": "a.csv", "mime_type": "text/csv"},
        {"id": _PDF, "file_name": "b.pdf", "mime_type": "application/pdf"},
    ]

    @classmethod
    def _patch(cls, monkeypatch, result, references):
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FakeUiPath(
                GuardrailValidationResult.model_validate(
                    {"result": result, "reason": "r"}
                )
            ),
        )
        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.resolve_guardrail_attachments",
            AsyncMock(return_value=references),
        )

    @staticmethod
    async def _run_node():
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _, node = create_agent_init_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
        )
        return await node(AgentGuardrailsGraphState(messages=[HumanMessage("payload")]))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result", "goto"),
        [
            (GuardrailValidationResultType.PASSED, "ok"),
            (GuardrailValidationResultType.VALIDATION_FAILED, "nope"),
        ],
    )
    async def test_writes_the_files_sent_as_plain_dicts_in_send_order(
        self, monkeypatch, result, goto
    ):
        self._patch(monkeypatch, result, self._references())

        cmd = await self._run_node()

        assert cmd.goto == goto
        written = cmd.update["inner_state"]["guardrail_attachments"]
        assert written == self._SENT
        assert all(type(entry) is dict for entry in written)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("references", [[], None])
    @pytest.mark.parametrize(
        "result",
        [
            GuardrailValidationResultType.PASSED,
            GuardrailValidationResultType.VALIDATION_FAILED,
        ],
    )
    async def test_nothing_sent_writes_none(self, monkeypatch, result, references):
        self._patch(monkeypatch, result, references)

        cmd = await self._run_node()

        assert "guardrail_attachments" in cmd.update["inner_state"]
        assert cmd.update["inner_state"]["guardrail_attachments"] is None

    @pytest.mark.asyncio
    async def test_text_only_retry_after_a_rejected_reference_writes_none(
        self, monkeypatch
    ):
        import httpx
        from uipath.platform.errors import EnrichedException

        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad url"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )

        class FlakyGuardrails:
            def evaluate_guardrail(self, text, guardrail, *, attachments=None, **_):
                if attachments:
                    raise rejection
                return GuardrailValidationResult.model_validate(
                    {
                        "result": GuardrailValidationResultType.VALIDATION_FAILED,
                        "reason": "r",
                    }
                )

        class FlakyUiPath:
            guardrails = FlakyGuardrails()

        self._patch(
            monkeypatch, GuardrailValidationResultType.PASSED, self._references()
        )
        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FlakyUiPath(),
        )

        cmd = await self._run_node()

        assert cmd.goto == "nope"
        assert cmd.update["inner_state"]["guardrail_attachments"] is None

    @pytest.mark.asyncio
    async def test_deterministic_guardrail_writes_none(self, monkeypatch):
        from uipath.core.guardrails import DeterministicGuardrail

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes._evaluate_deterministic_guardrail",
            lambda *args, **kwargs: GuardrailValidationResult.model_validate(
                {
                    "result": GuardrailValidationResultType.VALIDATION_FAILED,
                    "reason": "r",
                }
            ),
        )
        guardrail = MagicMock(spec=DeterministicGuardrail)
        guardrail.name = "Deterministic"
        _, node = create_tool_guardrail_node(
            guardrail=guardrail,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            success_node="ok",
            failure_node="nope",
            tool_name="my_tool",
        )
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "my_tool", "args": {"x": 1}, "id": "c1"}],
                )
            ]
        )

        cmd = await node(state)

        assert cmd.goto == "nope"
        assert "guardrail_attachments" in cmd.update["inner_state"]
        assert cmd.update["inner_state"]["guardrail_attachments"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result", "references", "expected"),
        [
            (GuardrailValidationResultType.PASSED, None, None),
            (GuardrailValidationResultType.VALIDATION_FAILED, None, None),
            (GuardrailValidationResultType.PASSED, "sent", _SENT),
        ],
    )
    async def test_a_value_from_an_earlier_guardrail_never_survives_the_merge(
        self, monkeypatch, result, references, expected
    ):
        from uipath_langchain.agent.react.reducers import merge_objects

        stale = InnerAgentGuardrailsGraphState(
            guardrail_attachments=[
                {"id": "old", "file_name": "old.pdf", "mime_type": "application/pdf"}
            ]
        )
        self._patch(
            monkeypatch,
            result,
            self._references() if references == "sent" else references,
        )

        cmd = await self._run_node()
        merged = merge_objects(stale, cmd.update["inner_state"])

        assert merged.guardrail_attachments == expected

    def test_state_without_the_key_loads(self):
        state = InnerAgentGuardrailsGraphState.model_validate(
            {
                "guardrail_validation_result": False,
                "guardrail_validation_details": "r",
                "guardrail_span_id": "span-1",
            }
        )

        assert state.guardrail_attachments is None

    def test_plain_dicts_round_trip_through_the_checkpoint_serializer(self, caplog):
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        state = InnerAgentGuardrailsGraphState(
            guardrail_attachments=list(self._SENT),
        )
        serde = JsonPlusSerializer()

        with caplog.at_level("WARNING"):
            restored = serde.loads_typed(serde.dumps_typed(state))

        assert restored == state
        assert restored.guardrail_attachments == self._SENT
        assert not [r for r in caplog.records if "GuardrailAttachment" in str(r.args)]


class TestGuardrailTerminationModeForwarding:
    """Each action's termination mode reaches the validate call, so the service stops
    scanning at the first violation for Block and Log and scans everything otherwise."""

    def test_actions_declare_their_termination_mode(self):
        from uipath.platform.guardrails import GuardrailTerminationMode

        from uipath_langchain.agent.guardrails.actions.block_action import BlockAction
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
            EscalateAction,
        )
        from uipath_langchain.agent.guardrails.actions.filter_action import (
            FilterAction,
        )
        from uipath_langchain.agent.guardrails.actions.log_action import LogAction

        assert BlockAction("r").termination_mode == GuardrailTerminationMode.FAIL_FAST
        assert LogAction(None).termination_mode == GuardrailTerminationMode.FAIL_FAST
        assert FilterAction().termination_mode == GuardrailTerminationMode.EVALUATE_ALL
        assert (
            EscalateAction("app", None, 1, MagicMock()).termination_mode
            == GuardrailTerminationMode.EVALUATE_ALL
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["FailFast", "EvaluateAll", None])
    async def test_node_sends_the_termination_mode(self, monkeypatch, mode):
        from uipath.platform.guardrails import GuardrailTerminationMode

        termination_mode = GuardrailTerminationMode(mode) if mode else None
        fake = _patch_uipath(monkeypatch)
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"
        _, node = create_agent_init_guardrail_node(
            guardrail,
            ExecutionStage.PRE_EXECUTION,
            "ok",
            "nope",
            termination_mode=termination_mode,
        )

        await node(AgentGuardrailsGraphState(messages=[HumanMessage("payload")]))

        assert fake.guardrails.last_termination_mode == termination_mode

    @pytest.mark.asyncio
    async def test_text_only_retry_keeps_the_termination_mode(self, monkeypatch):
        import httpx
        from uipath.platform.errors import EnrichedException
        from uipath.platform.guardrails import (
            GuardrailAttachment,
            GuardrailTerminationMode,
        )

        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            _evaluate_builtin_guardrail,
        )

        response = httpx.Response(
            400, request=httpx.Request("POST", "https://x/validate"), text="bad url"
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=response.request, response=response)
        )
        calls: list[tuple[Any, Any]] = []

        class FlakyGuardrails:
            def evaluate_guardrail(
                self,
                text,
                guardrail,
                *,
                attachments=None,
                termination_mode=None,
                scope=None,
                execution_stage=None,
                action_type=None,
            ):
                calls.append((attachments, termination_mode))
                if attachments:
                    raise rejection
                return GuardrailValidationResult(
                    result=GuardrailValidationResultType.PASSED, reason="ok"
                )

        class FlakyUiPath:
            guardrails = FlakyGuardrails()

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: FlakyUiPath(),
        )
        attachment = GuardrailAttachment(
            id="7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10",
            file_name="a.csv",
            mime_type="text/csv",
        )
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "Example"

        await _evaluate_builtin_guardrail(
            guardrail, "payload", [attachment], GuardrailTerminationMode.FAIL_FAST
        )

        assert calls == [
            ([attachment], GuardrailTerminationMode.FAIL_FAST),
            (None, GuardrailTerminationMode.FAIL_FAST),
        ]

    def test_subgraph_passes_each_actions_termination_mode_to_its_node(self):
        from uipath.platform.guardrails import GuardrailScope, GuardrailTerminationMode

        from tests.agent.guardrails.test_guardrail_utils import FakeStateGraph
        from uipath_langchain.agent.guardrails.actions.block_action import BlockAction
        from uipath_langchain.agent.guardrails.actions.filter_action import (
            FilterAction,
        )
        from uipath_langchain.agent.guardrails.actions.log_action import LogAction
        from uipath_langchain.agent.react.guardrails import guardrails_subgraph

        seen: list[tuple[str, Any]] = []

        def factory(
            guardrail,
            execution_stage,
            success_node,
            failure_node,
            *,
            termination_mode=None,
            enforcement_context=None,
        ):
            seen.append((guardrail.name, termination_mode))
            return f"eval_{guardrail.name}", (lambda s: s)

        guardrails = []
        for name, action in (
            ("blocking", BlockAction("r")),
            ("logging", LogAction(None)),
            ("filtering", FilterAction()),
        ):
            guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
            guardrail.name = name
            guardrails.append((guardrail, action))

        guardrails_subgraph._build_guardrail_node_chain(
            FakeStateGraph(None),  # type: ignore[arg-type]
            guardrails,
            GuardrailScope.LLM,
            ExecutionStage.PRE_EXECUTION,
            factory,
            "next",
            "inner",
        )

        assert sorted(seen) == [
            ("blocking", GuardrailTerminationMode.FAIL_FAST),
            ("filtering", GuardrailTerminationMode.EVALUATE_ALL),
            ("logging", GuardrailTerminationMode.FAIL_FAST),
        ]
