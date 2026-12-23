"""Tests for EscalateAction guardrail failure behavior."""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.types import Command
from uipath.agent.models.agent import (
    AgentEscalationRecipientType,
    AssetRecipient,
    CustomAssigneesRecipient,
    RoundRobinRecipient,
    StandardRecipient,
    WorkloadRecipient,
)
from uipath.platform.action_center.tasks import Task, TaskRecipient, TaskRecipientType
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.guardrails.actions.escalate_action import (
    EscalateAction,
    _deep_merge,
    _parse_reviewed_data,
    _process_llm_escalation_response,
    _with_shown,
)
from uipath_langchain.agent.guardrails.types import (
    ExecutionStage,
)
from uipath_langchain.agent.messages.guardrail_payloads import (
    NO_TEXT_PLACEHOLDER,
    message_text,
)
from uipath_langchain.agent.react.types import (
    AgentGuardrailsGraphState,
    InnerAgentGuardrailsGraphState,
)

DEFAULT_RECIPIENT = StandardRecipient(
    type=AgentEscalationRecipientType.USER_EMAIL,
    value="test@example.com",
)

STANDARD_USER_EMAIL_RECIPIENT = StandardRecipient(
    type=AgentEscalationRecipientType.USER_EMAIL,
    value="user@example.com",
)

STANDARD_USER_EMAIL_RECIPIENT_WITH_DISPLAY_NAME = StandardRecipient(
    type=AgentEscalationRecipientType.USER_EMAIL,
    value="user@example.com",
    display_name="John Doe",
)

STANDARD_GROUP_NAME_RECIPIENT = StandardRecipient(
    type=AgentEscalationRecipientType.GROUP_NAME,
    value="AdminGroup",
)

ASSET_USER_EMAIL_RECIPIENT = AssetRecipient(
    type=AgentEscalationRecipientType.ASSET_USER_EMAIL,
    asset_name="email_asset",
    folder_path="/Shared",
)

ASSET_GROUP_NAME_RECIPIENT = AssetRecipient(
    type=AgentEscalationRecipientType.ASSET_GROUP_NAME,
    asset_name="group_asset",
    folder_path="/Shared",
)


# ── Helpers ───────────────────────────────────────────────────────────────────

MOCK_TASK_RECIPIENT = {"type": "UserEmail", "value": "test@example.com"}


def _make_mock_task_info(recipient: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Create a dict that can be passed to Task.model_validate()."""
    info: Dict[str, Any] = {
        "id": 123,
        "key": "test-key",
        "title": "Agents Guardrail Task",
    }
    if recipient is not None:
        info["recipient"] = recipient
    return info


def _make_mock_task(recipient: Dict[str, Any] | None = None) -> Task:
    """Create a Task instance for tests."""
    info = _make_mock_task_info(recipient)
    if recipient:
        info["recipient"] = TaskRecipient.model_validate(recipient)
    return Task(**info)


def _get_action_nodes(action, guardrail, scope, stage, component_name="test_node"):
    """Call action_node and return (create_task_name, create_task_fn, interrupt_name, interrupt_fn)."""
    nodes = action.action_node(
        guardrail=guardrail,
        scope=scope,
        execution_stage=stage,
        guarded_component_name=component_name,
    )
    create_task_name, create_task_fn = nodes[0]
    interrupt_name, interrupt_fn = nodes[1]
    return create_task_name, create_task_fn, interrupt_name, interrupt_fn


def _make_state_with_task_info(
    messages,
    create_task_name,
    task_info=None,
    inner_state_kwargs=None,
):
    """Build an AgentGuardrailsGraphState with hitl_task_info pre-populated."""
    if task_info is None:
        task_info = _make_mock_task_info(recipient=MOCK_TASK_RECIPIENT)
    kwargs = inner_state_kwargs or {}
    return AgentGuardrailsGraphState(
        messages=messages,
        inner_state=InnerAgentGuardrailsGraphState(
            hitl_task_info={create_task_name: task_info},
            **kwargs,
        ),
    )


def _make_default_action():
    return EscalateAction(
        app_name="TestApp",
        app_folder_path="TestFolder",
        version=1,
        recipient=DEFAULT_RECIPIENT,
    )


def _make_default_guardrail(name="Test Guardrail", description="Test description"):
    guardrail = MagicMock()
    guardrail.name = name
    guardrail.description = description
    return guardrail


class TestEscalateAction:
    # ── Return type & node naming ─────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_action_node_returns_list_of_two_tuples(self) -> None:
        """action_node returns a list of exactly 2 (name, callable) tuples."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        nodes = action.action_node(
            guardrail=guardrail,
            scope=GuardrailScope.LLM,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            guarded_component_name="test_node",
        )

        assert isinstance(nodes, list)
        assert len(nodes) == 2
        for name, fn in nodes:
            assert isinstance(name, str)
            assert callable(fn)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scope", "stage", "expected_interrupt_name", "expected_create_task_name"),
        [
            (
                GuardrailScope.LLM,
                ExecutionStage.PRE_EXECUTION,
                "llm_pre_execution_my_guardrail_1_hitl",
                "llm_pre_execution_my_guardrail_1_hitl_create_task",
            ),
            (
                GuardrailScope.LLM,
                ExecutionStage.POST_EXECUTION,
                "llm_post_execution_my_guardrail_1_hitl",
                "llm_post_execution_my_guardrail_1_hitl_create_task",
            ),
            (
                GuardrailScope.AGENT,
                ExecutionStage.PRE_EXECUTION,
                "agent_pre_execution_my_guardrail_1_hitl",
                "agent_pre_execution_my_guardrail_1_hitl_create_task",
            ),
            (
                GuardrailScope.AGENT,
                ExecutionStage.POST_EXECUTION,
                "agent_post_execution_my_guardrail_1_hitl",
                "agent_post_execution_my_guardrail_1_hitl_create_task",
            ),
            (
                GuardrailScope.TOOL,
                ExecutionStage.PRE_EXECUTION,
                "tool_pre_execution_my_guardrail_1_hitl",
                "tool_pre_execution_my_guardrail_1_hitl_create_task",
            ),
            (
                GuardrailScope.TOOL,
                ExecutionStage.POST_EXECUTION,
                "tool_post_execution_my_guardrail_1_hitl",
                "tool_post_execution_my_guardrail_1_hitl_create_task",
            ),
        ],
    )
    async def test_node_names(
        self,
        scope: GuardrailScope,
        stage: ExecutionStage,
        expected_interrupt_name: str,
        expected_create_task_name: str,
    ) -> None:
        """Both create-task and interrupt node names are sanitized correctly."""
        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=DEFAULT_RECIPIENT,
        )
        guardrail = MagicMock()
        guardrail.name = "My Guardrail 1"
        guardrail.description = "Test description"

        nodes = action.action_node(
            guardrail=guardrail,
            scope=scope,
            execution_stage=stage,
            guarded_component_name="test_node",
        )

        create_task_name = nodes[0][0]
        interrupt_name = nodes[1][0]

        assert create_task_name == expected_create_task_name
        assert interrupt_name == expected_interrupt_name

    # ── Create-task node ──────────────────────────────────────────────────

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scope", "stage", "expected_stage"),
        [
            (GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION, "PreExecution"),
            (GuardrailScope.LLM, ExecutionStage.POST_EXECUTION, "PostExecution"),
            (GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, "PreExecution"),
        ],
    )
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_node_sends_correct_data(
        self,
        mock_resolve_recipient,
        mock_uipath_class,
        mock_config,
        scope: GuardrailScope,
        stage: ExecutionStage,
        expected_stage: str,
    ) -> None:
        """Create-task node calls tasks.create_async with correct data fields."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        create_task_name, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, scope, stage
        )

        if stage == ExecutionStage.PRE_EXECUTION:
            state = AgentGuardrailsGraphState(
                messages=[HumanMessage(content="Test message")],
                inner_state=InnerAgentGuardrailsGraphState(
                    guardrail_validation_details="Validation failed"
                ),
            )
        else:
            state = AgentGuardrailsGraphState(
                messages=[
                    HumanMessage(content="Test message"),
                    AIMessage(content="Output message"),
                ],
                inner_state=InnerAgentGuardrailsGraphState(
                    guardrail_validation_details="Validation failed"
                ),
            )

        result = await create_task_fn(state)

        # Verify tasks.create_async was called
        mock_client.tasks.create_async.assert_called_once()
        call_kwargs = mock_client.tasks.create_async.call_args[1]

        assert call_kwargs["title"] == "Agents Guardrail Task"
        assert call_kwargs["app_name"] == "TestApp"
        assert call_kwargs["app_folder_path"] == "TestFolder"

        data = call_kwargs["data"]
        assert data["GuardrailName"] == "Test Guardrail"
        assert data["GuardrailDescription"] == "Test description"
        assert data["ExecutionStage"] == expected_stage
        assert data["GuardrailResult"] == "Validation failed"
        assert data["TenantName"] == "TestTenant"

        expected_inputs = json.dumps({"User prompt": "Test message"})
        if stage == ExecutionStage.PRE_EXECUTION:
            assert data["Inputs"] == expected_inputs
            assert "Outputs" not in data
        else:
            assert data["Inputs"] == expected_inputs
            assert data["Outputs"] == '"Output message"'

        # Verify state update includes task info
        assert "inner_state" in result
        assert create_task_name in result["inner_state"]["hitl_task_info"]

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_node_post_agent_with_agent_result(
        self,
        mock_resolve_recipient,
        mock_uipath_class,
        mock_config,
    ) -> None:
        """Create-task node for AGENT POST_EXECUTION sends agent_result in Outputs."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[
                HumanMessage(content="System prompt message"),
                HumanMessage(content="User prompt message"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                agent_result={"ok": True},
                guardrail_validation_details="Validation failed",
            ),
        )

        await create_task_fn(state)

        call_kwargs = mock_client.tasks.create_async.call_args[1]
        data = call_kwargs["data"]

        assert data["Inputs"] == '"User prompt message"'
        assert data["Outputs"] == '{"ok": true}'
        assert data["ExecutionStage"] == "PostExecution"

    @pytest.mark.asyncio
    async def test_create_task_node_skips_if_task_already_exists(self) -> None:
        """Create-task node returns empty dict when task already exists in state."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        create_task_name, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        # State already has a task for this node
        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test")],
            create_task_name=create_task_name,
        )

        result = await create_task_fn(state)
        assert result == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "scope",
        [
            GuardrailScope.LLM,
            GuardrailScope.AGENT,
            GuardrailScope.TOOL,
        ],
    )
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_node_post_execution_single_message_raises_error(
        self, mock_resolve_recipient, scope: GuardrailScope
    ):
        """Create-task for PostExecution with only 1 message: raises AgentRuntimeError."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, scope, ExecutionStage.POST_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[AIMessage(content="Only one message")],
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await create_task_fn(state)

        assert excinfo.value.error_info.title == "Invalid state for POST_EXECUTION"
        assert "requires at least 2 messages" in excinfo.value.error_info.detail
        assert "found 1" in excinfo.value.error_info.detail
        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
        )

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_node_tool_pre_execution_extracts_tool_args(
        self,
        mock_resolve_recipient,
        mock_uipath_class,
        mock_config,
    ):
        """Create-task for TOOL PRE_EXECUTION: extracts tool call args into Inputs."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="test_tool",
        )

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
        state = AgentGuardrailsGraphState(
            messages=[ai_message],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="Validation failed"
            ),
        )

        await create_task_fn(state)

        call_kwargs = mock_client.tasks.create_async.call_args[1]
        data = call_kwargs["data"]

        assert data["GuardrailName"] == "Test Guardrail"
        assert data["Component"] == "test_tool"
        assert data["ExecutionStage"] == "PreExecution"
        assert data["Inputs"] == '{"input": "test"}'

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_node_tool_post_execution_extracts_tool_content(
        self,
        mock_resolve_recipient,
        mock_uipath_class,
        mock_config,
    ):
        """Create-task for TOOL POST_EXECUTION: extracts tool message content into Outputs."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            component_name="test_tool",
        )

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "test_tool",
                    "args": {"param": "value"},
                    "id": "call_1",
                }
            ],
        )
        tool_message = ToolMessage(
            content="Tool execution result",
            tool_call_id="call_1",
        )
        state = AgentGuardrailsGraphState(
            messages=[ai_message, tool_message],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="Validation failed"
            ),
        )

        await create_task_fn(state)

        call_kwargs = mock_client.tasks.create_async.call_args[1]
        data = call_kwargs["data"]

        assert data["Inputs"] == '{"param": "value"}'
        assert data["Outputs"] == "Tool execution result"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_node_post_execution_ai_message_with_tool_calls(
        self,
        mock_resolve_recipient,
        mock_uipath_class,
        mock_config,
    ):
        """Create-task for LLM POST_EXECUTION with AIMessage and tool calls extracts tool calls."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.POST_EXECUTION
        )

        ai_message = AIMessage(
            content="AI response",
            tool_calls=[
                {
                    "name": "test_tool",
                    "args": {"content": {"input": "test"}},
                    "id": "call_1",
                }
            ],
        )
        state = AgentGuardrailsGraphState(
            messages=[
                HumanMessage(content="Input message"),
                ai_message,
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="Validation failed"
            ),
        )

        await create_task_fn(state)

        call_kwargs = mock_client.tasks.create_async.call_args[1]
        data = call_kwargs["data"]

        assert data["Inputs"] == json.dumps({"User prompt": "Input message"})
        assert json.loads(data["Outputs"]) == {
            "Answer": "AI response",
            "test_tool": {"content": {"input": "test"}},
        }

    # ── Interrupt node ────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_interrupt_node_raises_if_no_task_info(self) -> None:
        """Interrupt node raises AgentRuntimeError when no task in state."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        _, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        # State with empty hitl_task_info
        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test")],
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert excinfo.value.error_info.title == "Escalation task not found"
        assert "create-task node must run before" in excinfo.value.error_info.detail

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_interrupt_node_calls_with_wait_escalation(
        self, mock_interrupt
    ) -> None:
        """Interrupt node calls interrupt() with a WaitEscalation containing the task."""
        from uipath.platform.common import WaitEscalation

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {}
        mock_interrupt.return_value = mock_escalation_result

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        task_info = _make_mock_task_info(recipient=MOCK_TASK_RECIPIENT)
        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test")],
            create_task_name=create_task_name,
            task_info=task_info,
        )

        await interrupt_fn(state)

        mock_interrupt.assert_called_once()
        wait_escalation = mock_interrupt.call_args[0][0]
        assert isinstance(wait_escalation, WaitEscalation)
        assert wait_escalation.app_folder_path == "TestFolder"
        assert wait_escalation.action.id == 123

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_interrupt_node_without_recipient(self, mock_interrupt) -> None:
        """Interrupt node handles task info without recipient (recipient=None)."""
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {}
        mock_interrupt.return_value = mock_escalation_result

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        # No recipient in task info
        task_info = _make_mock_task_info(recipient=None)
        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test")],
            create_task_name=create_task_name,
            task_info=task_info,
        )

        await interrupt_fn(state)

        wait_escalation = mock_interrupt.call_args[0][0]
        # WaitEscalation doesn't store recipient as a model field
        assert wait_escalation.app_folder_path == "TestFolder"
        assert wait_escalation.action.id == 123

    # ── Approval / rejection ──────────────────────────────────────────────

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scope", "stage"),
        [
            (GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION),
            (GuardrailScope.LLM, ExecutionStage.POST_EXECUTION),
            (GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION),
            (GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION),
            (GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION),
            (GuardrailScope.TOOL, ExecutionStage.POST_EXECUTION),
        ],
    )
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_node_approval_returns_command(
        self, mock_interrupt, scope: GuardrailScope, stage: ExecutionStage
    ):
        """When escalation is approved, returns Command from _process_escalation_response."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, scope, stage
        )

        if stage == ExecutionStage.PRE_EXECUTION:
            state = _make_state_with_task_info(
                messages=[HumanMessage(content="Test message")],
                create_task_name=create_task_name,
            )
        else:
            state = _make_state_with_task_info(
                messages=[
                    HumanMessage(content="Test message"),
                    HumanMessage(content="Output message"),
                ],
                create_task_name=create_task_name,
            )

        result = await interrupt_fn(state)

        # Should return Command or dict (from _process_escalation_response + cleanup)
        assert isinstance(result, (Command, dict))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scope", "stage"),
        [
            (GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION),
            (GuardrailScope.LLM, ExecutionStage.POST_EXECUTION),
            (GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION),
            (GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION),
            (GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION),
            (GuardrailScope.TOOL, ExecutionStage.POST_EXECUTION),
        ],
    )
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_node_rejection_raises_exception(
        self, mock_interrupt, scope: GuardrailScope, stage: ExecutionStage
    ):
        """When escalation is rejected, raises AgentRuntimeError."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Reject"
        mock_escalation_result.data = {"Reason": "Incorrect data"}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, scope, stage
        )

        if stage == ExecutionStage.PRE_EXECUTION:
            state = _make_state_with_task_info(
                messages=[HumanMessage(content="Test message")],
                create_task_name=create_task_name,
            )
        else:
            state = _make_state_with_task_info(
                messages=[
                    HumanMessage(content="Test message"),
                    HumanMessage(content="Output message"),
                ],
                create_task_name=create_task_name,
            )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert excinfo.value.error_info.title == "Escalation rejected"
        assert (
            excinfo.value.error_info.detail
            == "Action was rejected after reviewing the task created by guardrail [Test Guardrail], with reason: Incorrect data"
        )
        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED
        )

    # ── Reviewed inputs / outputs processing ──────────────────────────────

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scope", "stage", "reviewed_content"),
        [
            (
                GuardrailScope.LLM,
                ExecutionStage.PRE_EXECUTION,
                {"User prompt": "Updated content"},
            ),
            (
                GuardrailScope.AGENT,
                ExecutionStage.PRE_EXECUTION,
                {"User prompt": "Updated content"},
            ),
        ],
    )
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_pre_execution_with_reviewed_inputs(
        self,
        mock_interrupt,
        scope: GuardrailScope,
        stage: ExecutionStage,
        reviewed_content: Any,
    ):
        """PreExecution: updates message content with ReviewedInputs."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": json.dumps(reviewed_content)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, scope, stage
        )

        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Original content")],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        assert result.update is not None
        assert result.update["messages"][0].content == reviewed_content["User prompt"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("messages", "reviewed"),
        [
            (
                [HumanMessage(content="Hi"), AIMessage(content="Original content")],
                ["Updated content"],
            ),
            ([HumanMessage(content="Hi"), HumanMessage(content="Original")], "x"),
        ],
        ids=["review-not-text", "no-answer"],
    )
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_post_execution_review_that_cannot_be_written_back_ends_the_run(
        self, mock_interrupt, messages: list[AnyMessage], reviewed: Any
    ):
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedOutputs": json.dumps(reviewed)}
        mock_interrupt.return_value = mock_escalation_result
        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.LLM,
            ExecutionStage.POST_EXECUTION,
        )

        state = _make_state_with_task_info(messages, create_task_name)

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert _ended_unedited(excinfo.value)

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_post_execution_ai_message_with_reviewed_outputs_and_tool_calls(
        self, mock_interrupt
    ):
        """PostExecution with AIMessage: updates tool calls and content with ReviewedOutputs."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_tool_args = {"updated": "tool_content"}
        reviewed_outputs = {
            "Answer": "Original content",
            "test_tool": reviewed_tool_args,
        }
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedOutputs": json.dumps(reviewed_outputs)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.POST_EXECUTION
        )

        ai_message = AIMessage(
            content="Original content",
            tool_calls=[
                {
                    "name": "test_tool",
                    "args": {"content": {"original": "tool_input"}},
                    "id": "call_1",
                }
            ],
        )
        state = _make_state_with_task_info(
            messages=[
                HumanMessage(content="Previous input"),
                ai_message,
            ],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        assert result.update is not None
        assert result.update["messages"][0].content == "Previous input"
        updated_message = result.update["messages"][1]
        assert updated_message.tool_calls[0]["args"] == reviewed_tool_args

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_post_execution_reviewed_tool_call_without_args_keeps_original_args(
        self, mock_interrupt
    ):
        """A reviewed tool call with "args": null used to fault the agent (MST-18256)."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_outputs = {"Answer": "Original content", "test_tool": None}
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedOutputs": json.dumps(reviewed_outputs)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.POST_EXECUTION
        )

        original_args = {"content": {"original": "tool_input"}}
        ai_message = AIMessage(
            content="Original content",
            tool_calls=[{"name": "test_tool", "args": original_args, "id": "call_1"}],
        )
        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Previous input"), ai_message],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][1]
        assert updated_message.tool_calls[0]["args"] == original_args
        # The review JSON must not replace the assistant's own text.
        assert updated_message.content == "Original content"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_post_execution_review_with_an_entry_that_is_not_a_tool_call_ends_the_run(
        self, mock_interrupt
    ):
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_args = {"content": {"reviewed": "tool_input"}}
        reviewed_outputs = {
            "tool_calls": [
                "not a tool call",
                {"name": "test_tool", "args": reviewed_args},
            ]
        }
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedOutputs": json.dumps(reviewed_outputs)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.POST_EXECUTION
        )

        ai_message = AIMessage(
            content="Original content",
            tool_calls=[
                {
                    "name": "test_tool",
                    "args": {"content": {"original": "tool_input"}},
                    "id": "call_1",
                }
            ],
        )
        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Previous input"), ai_message],
            create_task_name=create_task_name,
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert _ended_unedited(excinfo.value)

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_agent_post_execution_updates_agent_result(
        self, mock_interrupt
    ) -> None:
        """AGENT + POST_EXECUTION: updates agent_result using ReviewedOutputs."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_outputs = {"final": "approved"}
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedOutputs": json.dumps(reviewed_outputs)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION
        )

        state = _make_state_with_task_info(
            messages=[
                HumanMessage(content="Input message"),
                HumanMessage(content="Output message"),
            ],
            create_task_name=create_task_name,
            inner_state_kwargs={"agent_result": {"final": "original"}},
        )

        result = await interrupt_fn(state)
        assert isinstance(result, Command)
        assert result.update is not None
        assert result.update["inner_state"]["agent_result"] == reviewed_outputs

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_missing_reviewed_field_returns_cleanup_dict(self, mock_interrupt):
        """Missing reviewed field: returns cleanup dict when reviewed field not in result."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {}  # No ReviewedInputs field
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test message")],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        # Result contains cleanup update (hitl_task_info cleared)
        assert isinstance(result, dict)
        assert result["inner_state"]["hitl_task_info"][create_task_name] is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_json_parsing_error_raises_exception(self, mock_interrupt):
        """JSON parsing error: raises AgentRuntimeError with execution error."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {
            "ReviewedInputs": "invalid json {"
        }  # Invalid JSON
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test message")],
            create_task_name=create_task_name,
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert _ended_unedited(excinfo.value)

    # ── TOOL scope interrupt processing ───────────────────────────────────

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_pre_execution_with_reviewed_inputs(self, mock_interrupt):
        """TOOL PreExecution: updates tool call arguments with ReviewedInputs."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_args = {"input": "updated_value", "param": "new"}
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": json.dumps(reviewed_args)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="test_tool",
        )

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "test_tool",
                    "args": {"input": "original_value"},
                    "id": "call_1",
                }
            ],
        )
        state = _make_state_with_task_info(
            messages=[ai_message],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][0]
        assert updated_message.tool_calls[0]["args"] == reviewed_args

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_post_execution_with_reviewed_outputs(self, mock_interrupt):
        """TOOL PostExecution: updates tool message content with ReviewedOutputs."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_output = "Updated tool output"
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedOutputs": reviewed_output}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            component_name="test_tool",
        )

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "test_tool",
                    "args": {"input": "test_value"},
                    "id": "call_1",
                }
            ],
        )
        tool_message = ToolMessage(
            content="Original tool output",
            tool_call_id="call_1",
        )
        state = _make_state_with_task_info(
            messages=[ai_message, tool_message],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        assert result.update is not None
        assert result.update["messages"][0].content == ""
        updated_message = result.update["messages"][1]
        assert updated_message.content == reviewed_output

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_pre_execution_non_ai_message_returns_cleanup(
        self, mock_interrupt
    ):
        """TOOL PreExecution with non-AIMessage: returns cleanup dict."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": json.dumps({})}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="test_tool",
        )

        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Not an AI message")],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        # Returns cleanup dict since no AI message found
        assert isinstance(result, dict)
        assert result["inner_state"]["hitl_task_info"][create_task_name] is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_post_execution_non_tool_message_returns_cleanup(
        self, mock_interrupt
    ):
        """TOOL PostExecution with non-ToolMessage: returns cleanup dict."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedOutputs": "test"}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            component_name="test_tool",
        )

        state = _make_state_with_task_info(
            messages=[
                HumanMessage(content="Previous message"),
                AIMessage(content="Not a tool message"),
            ],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, dict)
        assert result["inner_state"]["hitl_task_info"][create_task_name] is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_pre_execution_empty_reviewed_inputs_returns_cleanup(
        self, mock_interrupt
    ):
        """TOOL PreExecution with empty ReviewedInputs: returns cleanup dict."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": ""}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="test_tool",
        )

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
        state = _make_state_with_task_info(
            messages=[ai_message],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, dict)
        assert result["inner_state"]["hitl_task_info"][create_task_name] is None

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_pre_execution_non_dict_reviewed_inputs_raises_exception(
        self, mock_interrupt
    ):
        """TOOL PreExecution with invalid JSON ReviewedInputs: raises exception."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": "not a json dict"}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="test_tool",
        )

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
        state = _make_state_with_task_info(
            messages=[ai_message],
            create_task_name=create_task_name,
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED
        )
        assert excinfo.value.error_info.title == "Escalation rejected"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_pre_execution_json_error_raises_exception(self, mock_interrupt):
        """TOOL PreExecution with invalid JSON: raises AgentRuntimeError."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": "invalid json {"}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="test_tool",
        )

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
        state = _make_state_with_task_info(
            messages=[ai_message],
            create_task_name=create_task_name,
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED
        )
        assert excinfo.value.error_info.title == "Escalation rejected"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_pre_execution_multiple_tool_calls(self, mock_interrupt):
        """TOOL PreExecution: updates only matching tool call correctly."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_args = {"input": "updated_1"}
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": json.dumps(reviewed_args)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="tool_1",
        )

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "tool_1",
                    "args": {"input": "original_1"},
                    "id": "call_1",
                },
                {
                    "name": "tool_2",
                    "args": {"input": "original_2"},
                    "id": "call_2",
                },
            ],
        )
        state = _make_state_with_task_info(
            messages=[ai_message],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][0]
        assert updated_message.tool_calls[0]["args"] == reviewed_args
        assert updated_message.tool_calls[1]["args"] == {"input": "original_2"}

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_tool_pre_execution_fewer_reviewed_args_than_tool_calls(
        self, mock_interrupt
    ):
        """TOOL PreExecution: only updates tool calls with matching reviewed args."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        reviewed_args = {"input": "updated_1"}
        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {"ReviewedInputs": json.dumps(reviewed_args)}
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action,
            guardrail,
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="tool_1",
        )

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "tool_1",
                    "args": {"input": "original_1"},
                    "id": "call_1",
                },
                {
                    "name": "tool_2",
                    "args": {"input": "original_2"},
                    "id": "call_2",
                },
            ],
        )
        state = _make_state_with_task_info(
            messages=[ai_message],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        assert result.update is not None
        updated_message = result.update["messages"][0]
        assert updated_message.tool_calls[0]["args"] == reviewed_args
        assert updated_message.tool_calls[1]["args"] == {"input": "original_2"}

    # ── Cleanup of hitl_task_info ─────────────────────────────────────────

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_interrupt_node_cleans_up_task_info_on_approval(self, mock_interrupt):
        """On approval, the cleanup dict merges hitl_task_info=None into the result."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {
            "ReviewedInputs": json.dumps({"User prompt": "Edited"})
        }
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test")],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        assert isinstance(result, Command)
        # Cleanup should set the task info to None
        assert result.update is not None
        assert result.update["inner_state"]["hitl_task_info"][create_task_name] is None

    # ── Metadata stored in escalation_data ────────────────────────────────

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_interrupt_node_stores_reviewed_data_in_state(self, mock_interrupt):
        """Interrupt node publishes reviewed inputs/outputs/reason via inner_state."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {
            "ReviewedInputs": json.dumps({"User prompt": "Tested"}),
            "ReviewedOutputs": json.dumps({"updated": "output"}),
            "Reason": "Looks good",
        }
        mock_escalation_result.completed_by_user = {
            "displayName": "Jane Doe",
            "emailAddress": "jane@example.com",
        }
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test")],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        # Review data is published via inner_state.escalation_review_data
        update = result.update if isinstance(result, Command) else result
        assert update is not None
        review_data = update["inner_state"]["escalation_review_data"]
        assert review_data["reviewed_inputs"] == {"User prompt": "Tested"}
        assert review_data["reviewed_outputs"] == {"updated": "output"}
        assert review_data["reason"] == "Looks good"
        assert review_data["reviewed_by"] == "Jane Doe"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    async def test_interrupt_node_reviewed_by_falls_back_to_email(self, mock_interrupt):
        """Reviewed_by falls back to emailAddress when displayName is missing."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        mock_escalation_result = MagicMock()
        mock_escalation_result.action = "Approve"
        mock_escalation_result.data = {}
        mock_escalation_result.completed_by_user = {
            "emailAddress": "jane@example.com",
        }
        mock_interrupt.return_value = mock_escalation_result

        create_task_name, _, _, interrupt_fn = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = _make_state_with_task_info(
            messages=[HumanMessage(content="Test")],
            create_task_name=create_task_name,
        )

        result = await interrupt_fn(state)

        update = result.update if isinstance(result, Command) else result
        assert update is not None
        review_data = update["inner_state"]["escalation_review_data"]
        assert review_data["reviewed_by"] == "jane@example.com"

    # ── Content extraction (pure function tests – no change needed) ───────

    @pytest.mark.asyncio
    async def test_extract_tool_content_post_execution(self):
        """Extract TOOL content PostExecution: returns tool message content."""
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
            _extract_tool_escalation_content,
        )

        tool_message = ToolMessage(
            content="Tool execution result",
            tool_call_id="call_1",
        )

        result = _extract_tool_escalation_content(tool_message)

        assert result == "Tool execution result"

    @pytest.mark.asyncio
    async def test_extract_tool_content_post_execution_non_tool_message(self):
        """Extract TOOL content PostExecution with non-ToolMessage: returns empty string."""
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
            _extract_tool_escalation_content,
        )

        message = AIMessage(content="Not a tool message")

        result = _extract_tool_escalation_content(message)

        assert result == ""

    @pytest.mark.asyncio
    async def test_extract_llm_content_empty_answer(self):
        """Extract LLM content of an answer without text or tool calls: an empty string."""
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
            _extract_llm_escalation_content,
        )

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

    @pytest.mark.asyncio
    async def test_extract_llm_content_post_execution_tool_calls_no_content_field(self):
        """Extract LLM content PostExecution: extracts all tool calls with name and args."""
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
            _extract_llm_escalation_content,
        )

        ai_message = AIMessage(
            content="Response",
            tool_calls=[
                {
                    "name": "tool_without_content",
                    "args": {"param": "value"},
                    "id": "call_1",
                }
            ],
        )

        result = _extract_llm_escalation_content(
            ai_message, AgentGuardrailsGraphState(messages=[ai_message])
        )

        assert json.loads(result) == {
            "Answer": "Response",
            "tool_without_content": {"param": "value"},
        }

    @pytest.mark.asyncio
    async def test_validate_message_count_empty_messages_raises_exception(self):
        """Validate message count with empty messages: raises AgentRuntimeError."""
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
            _validate_message_count,
        )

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

    # ── Recipient resolution ──────────────────────────────────────────────

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "recipient,expected_value",
        [
            (
                STANDARD_USER_EMAIL_RECIPIENT,
                TaskRecipient(value="user@example.com", type=TaskRecipientType.EMAIL),
            ),
            (
                STANDARD_GROUP_NAME_RECIPIENT,
                TaskRecipient(value="AdminGroup", type=TaskRecipientType.GROUP_NAME),
            ),
            (
                ASSET_USER_EMAIL_RECIPIENT,
                TaskRecipient(value="user@example.com", type=TaskRecipientType.EMAIL),
            ),
            (
                ASSET_GROUP_NAME_RECIPIENT,
                TaskRecipient(value="AdminGroup", type=TaskRecipientType.GROUP_NAME),
            ),
        ],
    )
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_resolves_recipient_correctly(
        self,
        mock_resolve_recipient,
        mock_uipath_class,
        mock_config,
        recipient,
        expected_value,
    ) -> None:
        """Create-task node resolves recipient correctly for different types."""
        mock_resolve_recipient.return_value = expected_value
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=recipient,
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        mock_resolve_recipient.assert_called_once_with(recipient, input_args={})
        call_kwargs = mock_client.tasks.create_async.call_args[1]
        assert call_kwargs["recipient"] == expected_value

    @pytest.mark.asyncio
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_with_asset_recipient_resolution_failure(
        self, mock_resolve_recipient
    ) -> None:
        """Create-task with AssetRecipient: propagates asset resolution errors."""
        mock_resolve_recipient.side_effect = ValueError("Asset 'email_asset' not found")

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=ASSET_USER_EMAIL_RECIPIENT,
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        with pytest.raises(ValueError) as excinfo:
            await create_task_fn(state)

        assert "Asset 'email_asset' not found" in str(excinfo.value)


class TestEscalateActionMetadata:
    """Tests for EscalateAction node metadata."""

    @pytest.mark.asyncio
    async def test_both_nodes_share_same_metadata(self):
        """Both create-task and interrupt nodes share the same metadata object."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        nodes = action.action_node(
            guardrail=guardrail,
            scope=GuardrailScope.LLM,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            guarded_component_name="test_node",
        )

        create_task_fn = nodes[0][1]
        interrupt_fn = nodes[1][1]

        create_metadata = getattr(create_task_fn, "__metadata__", None)
        interrupt_metadata = getattr(interrupt_fn, "__metadata__", None)

        assert create_metadata is not None
        assert interrupt_metadata is not None
        # They should be the exact same dict object
        assert create_metadata is interrupt_metadata

    @pytest.mark.asyncio
    async def test_metadata_has_escalation_data_with_recipient_type(self):
        """Metadata includes recipient_type from the action's recipient."""
        action = _make_default_action()
        guardrail = _make_default_guardrail()

        nodes = action.action_node(
            guardrail=guardrail,
            scope=GuardrailScope.LLM,
            execution_stage=ExecutionStage.PRE_EXECUTION,
            guarded_component_name="test_node",
        )

        metadata = getattr(nodes[0][1], "__metadata__", None)
        assert metadata is not None
        assert "escalation_data" in metadata
        assert metadata["escalation_data"]["recipient_type"] == "UserEmail"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_standard_recipient_assigned_to_uses_value(
        self, mock_resolve_recipient, mock_interrupt, mock_uipath_class, mock_config
    ):
        """Test that assigned_to uses value for StandardRecipient without display_name."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="user@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=STANDARD_USER_EMAIL_RECIPIENT,
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        metadata = getattr(create_task_fn, "__metadata__", None)
        assert metadata is not None
        assert metadata["escalation_data"]["assigned_to"] == "user@example.com"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_standard_recipient_assigned_to_uses_display_name(
        self, mock_resolve_recipient, mock_interrupt, mock_uipath_class, mock_config
    ):
        """Test that assigned_to uses display_name when present for StandardRecipient."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="user@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=STANDARD_USER_EMAIL_RECIPIENT_WITH_DISPLAY_NAME,
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        metadata = getattr(create_task_fn, "__metadata__", None)
        assert metadata is not None
        assert metadata["escalation_data"]["assigned_to"] == "John Doe"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_asset_recipient_assigned_to_uses_resolved_value(
        self, mock_resolve_recipient, mock_interrupt, mock_uipath_class, mock_config
    ):
        """Test that assigned_to uses resolved task_recipient value for AssetRecipient."""
        resolved_recipient = TaskRecipient(
            value="resolved@example.com", type=TaskRecipientType.EMAIL
        )
        mock_resolve_recipient.return_value = resolved_recipient
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=ASSET_USER_EMAIL_RECIPIENT,
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        metadata = getattr(create_task_fn, "__metadata__", None)
        assert metadata is not None
        assert metadata["escalation_data"]["assigned_to"] == "resolved@example.com"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "recipient_factory,expected_assigned_to",
        [
            (
                lambda: WorkloadRecipient(
                    type=AgentEscalationRecipientType.WORKLOAD,
                    value="wl-1",
                    display_name="Workload A",
                ),
                "Workload A",
            ),
            (
                lambda: RoundRobinRecipient(
                    type=AgentEscalationRecipientType.ROUND_ROBIN,
                    value="rr-1",
                    display_name="RoundRobin A",
                ),
                "RoundRobin A",
            ),
        ],
    )
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_workload_and_roundrobin_assigned_to_uses_display_name(
        self,
        mock_resolve_recipient,
        mock_interrupt,
        mock_uipath_class,
        mock_config,
        recipient_factory,
        expected_assigned_to,
    ):
        """Workload and RoundRobin recipients surface display_name as `assigned_to`."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="resolved@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=recipient_factory(),
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        metadata = getattr(create_task_fn, "__metadata__", None)
        assert metadata is not None
        assert metadata["escalation_data"]["assigned_to"] == expected_assigned_to

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_custom_assignees_assigned_to_uses_display_name(
        self, mock_resolve_recipient, mock_interrupt, mock_uipath_class, mock_config
    ):
        """CustomAssignees with display_name uses it as `assigned_to`."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="resolved@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=CustomAssigneesRecipient(
                type=AgentEscalationRecipientType.CUSTOM_ASSIGNEES,
                value="alice@example.com",
                display_name="Alice",
            ),
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        metadata = getattr(create_task_fn, "__metadata__", None)
        assert metadata is not None
        assert metadata["escalation_data"]["assigned_to"] == "Alice"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.interrupt")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_custom_assignees_assigned_to_falls_back_to_value(
        self, mock_resolve_recipient, mock_interrupt, mock_uipath_class, mock_config
    ):
        """CustomAssignees without display_name falls back to value as `assigned_to`."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="resolved@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = EscalateAction(
            app_name="TestApp",
            app_folder_path="TestFolder",
            version=1,
            recipient=CustomAssigneesRecipient(
                type=AgentEscalationRecipientType.CUSTOM_ASSIGNEES,
                value="bob@example.com",
            ),
        )
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        metadata = getattr(create_task_fn, "__metadata__", None)
        assert metadata is not None
        assert metadata["escalation_data"]["assigned_to"] == "bob@example.com"

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPathConfig")
    @patch("uipath_langchain.agent.guardrails.actions.escalate_action.UiPath")
    @patch(
        "uipath_langchain.agent.guardrails.actions.escalate_action.resolve_recipient_value"
    )
    async def test_create_task_node_sets_metadata_node_type(
        self, mock_resolve_recipient, mock_uipath_class, mock_config
    ):
        """Create-task node sets node_type='create_hitl_task' in metadata."""
        mock_resolve_recipient.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = None
        mock_config.tenant_name = "TestTenant"

        mock_task = _make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(return_value=mock_task)
        mock_uipath_class.return_value = mock_client

        action = _make_default_action()
        guardrail = _make_default_guardrail()

        _, create_task_fn, _, _ = _get_action_nodes(
            action, guardrail, GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION
        )

        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="Test message")],
        )

        await create_task_fn(state)

        metadata = getattr(create_task_fn, "__metadata__", None)
        assert metadata is not None
        assert metadata["node_type"] == "create_hitl_task"


class TestHelperFunctions:
    """Tests for helper functions: _deep_merge and _parse_reviewed_data."""

    # ── _deep_merge ───────────────────────────────────────────────────────

    def test_deep_merge_flat_dicts(self):
        """Merge flat dicts: source values overwrite target."""
        target = {"a": 1, "b": 2}
        source = {"b": 3, "c": 4}
        _deep_merge(target, source)
        assert target == {"a": 1, "b": 3, "c": 4}

    def test_deep_merge_nested_dicts(self):
        """Merge nested dicts: inner dicts are merged recursively."""
        target = {"outer": {"a": 1, "b": 2}}
        source = {"outer": {"b": 3, "c": 4}}
        _deep_merge(target, source)
        assert target == {"outer": {"a": 1, "b": 3, "c": 4}}

    def test_deep_merge_mixed_types(self):
        """Merge with mixed types: non-dict values overwrite."""
        target = {"a": {"nested": True}, "b": "string"}
        source = {"a": "overwritten", "c": {"new": True}}
        _deep_merge(target, source)
        assert target == {"a": "overwritten", "b": "string", "c": {"new": True}}

    def test_deep_merge_empty_source(self):
        """Merge empty source: target unchanged."""
        target = {"a": 1}
        _deep_merge(target, {})
        assert target == {"a": 1}

    def test_deep_merge_empty_target(self):
        """Merge into empty target: target becomes source."""
        target: Dict[str, Any] = {}
        _deep_merge(target, {"a": 1})
        assert target == {"a": 1}

    def test_deep_merge_deeply_nested(self):
        """Three-level deep merge."""
        target = {"l1": {"l2": {"l3": "old", "keep": True}}}
        source = {"l1": {"l2": {"l3": "new", "add": True}}}
        _deep_merge(target, source)
        assert target == {"l1": {"l2": {"l3": "new", "keep": True, "add": True}}}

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


class TestAppFolderPathNormalization:
    """A guardrail app inside the solution has no folder of its own.

    The definition records a placeholder for it, which must not be forwarded as a
    real folder — Action Center would resolve the app in a folder that does not
    exist and the task creation fails.
    """

    @pytest.mark.parametrize("placeholder", ["solution_folder", ".", ""])
    def test_placeholder_becomes_none(self, placeholder: str) -> None:
        action = EscalateAction(
            app_name="TestApp",
            app_folder_path=placeholder,
            version=1,
            recipient=DEFAULT_RECIPIENT,
        )
        assert action.app_folder_path is None

    def test_none_stays_none(self) -> None:
        action = EscalateAction(
            app_name="TestApp",
            app_folder_path=None,
            version=1,
            recipient=DEFAULT_RECIPIENT,
        )
        assert action.app_folder_path is None

    @pytest.mark.parametrize(
        "folder", ["TestFolder", "Shared/Apps", "Debug_Solution 1"]
    )
    def test_real_folder_is_preserved(self, folder: str) -> None:
        """A deployed app — including one in a debug folder — keeps its folder."""
        action = EscalateAction(
            app_name="TestApp",
            app_folder_path=folder,
            version=1,
            recipient=DEFAULT_RECIPIENT,
        )
        assert action.app_folder_path == folder


# ── Files listed in the task payload ──────────────────────────────────────────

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


def _pre_state(scope, attachments, *, content="Test message"):
    messages: list[AnyMessage]
    if scope == GuardrailScope.TOOL:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "test_tool", "args": {"input": "test"}, "id": "call_1"}
                ],
            )
        ]
    else:
        messages = [HumanMessage(content=content)]
    return AgentGuardrailsGraphState(
        messages=messages,
        inner_state=InnerAgentGuardrailsGraphState(
            guardrail_validation_details="Validation failed",
            guardrail_attachments=attachments,
        ),
    )


async def _created_task_data(scope, stage, state, **config):
    data, _ = await _create_task(scope, stage, state, **config)
    return data


async def _create_task(
    scope,
    stage,
    state,
    *,
    base_url="https://alpha.uipath.com/org-id/tenant-id",
    organization_id="org-id",
    tenant_id="tenant-id",
):
    with (
        patch(f"{_ESCALATE_MODULE}.UiPathConfig") as mock_config,
        patch(f"{_FILES_MODULE}.UiPathConfig", mock_config),
        patch(f"{_ESCALATE_MODULE}.UiPath") as mock_uipath_class,
        patch(f"{_ESCALATE_MODULE}.resolve_recipient_value") as mock_resolve,
    ):
        mock_resolve.return_value = TaskRecipient(
            value="test@example.com", type=TaskRecipientType.EMAIL
        )
        mock_config.base_url = base_url
        mock_config.organization_id = organization_id
        mock_config.tenant_id = tenant_id
        mock_config.tenant_name = "TestTenant"
        mock_config.is_studio_project = True
        mock_client = MagicMock()
        mock_client.tasks.create_async = AsyncMock(
            return_value=_make_mock_task(recipient=MOCK_TASK_RECIPIENT)
        )
        mock_uipath_class.return_value = mock_client

        _, create_task_fn, _, _ = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            scope,
            stage,
            component_name="test_tool",
        )
        update = await create_task_fn(state)

        mock_client.tasks.create_async.assert_called_once()
        return mock_client.tasks.create_async.call_args[1]["data"], update


class TestEscalationTaskFiles:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scope", "expected_input"),
        [
            (GuardrailScope.AGENT, {"User prompt": "Test message"}),
            (GuardrailScope.LLM, {"User prompt": "Test message"}),
            (GuardrailScope.TOOL, {"input": "test"}),
        ],
    )
    async def test_pre_execution_lists_the_files_first(self, scope, expected_input):
        state = _pre_state(scope, [_attachment()])

        data = await _created_task_data(scope, ExecutionStage.PRE_EXECUTION, state)

        inputs = json.loads(data["Inputs"])
        assert list(inputs) == ["Files", "Input"]
        assert inputs["Files"] == {"cv.pdf": _link()}
        assert inputs["Input"] == expected_input
        assert data["ToolInputs"] == data["Inputs"]
        assert "Outputs" not in data

    @pytest.mark.asyncio
    async def test_post_execution_agent_lists_the_files_on_the_outputs(self):
        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="System"), HumanMessage(content="User")],
            inner_state=InnerAgentGuardrailsGraphState(
                agent_result={"ok": True},
                guardrail_attachments=[_attachment()],
            ),
        )

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION, state
        )

        assert data["Inputs"] == '"User"'
        assert data["ToolInputs"] == data["Inputs"]
        outputs = json.loads(data["Outputs"])
        assert list(outputs) == ["Files", "Output"]
        assert outputs["Files"] == {"cv.pdf": _link()}
        assert outputs["Output"] == {"ok": True}
        assert data["ToolOutputs"] == data["Outputs"]

    @pytest.mark.asyncio
    async def test_post_execution_tool_lists_the_files_on_the_outputs(self):
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "test_tool", "args": {"param": "v"}, "id": "call_1"}
                    ],
                ),
                ToolMessage(content="Tool execution result", tool_call_id="call_1"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_attachments=[_attachment()]
            ),
        )

        data = await _created_task_data(
            GuardrailScope.TOOL, ExecutionStage.POST_EXECUTION, state
        )

        assert json.loads(data["Inputs"]) == {"param": "v"}
        assert data["ToolInputs"] == data["Inputs"]
        outputs = json.loads(data["Outputs"])
        assert list(outputs) == ["Files", "Output"]
        assert outputs["Files"] == {"cv.pdf": _link()}
        assert outputs["Output"] == "Tool execution result"
        assert data["ToolOutputs"] == data["Outputs"]

    @pytest.mark.asyncio
    async def test_post_execution_llm_lists_the_files_on_the_outputs(self):
        state = AgentGuardrailsGraphState(
            messages=[
                HumanMessage(content="Input message"),
                AIMessage(
                    content="AI response",
                    tool_calls=[
                        {"name": "test_tool", "args": {"a": 1}, "id": "call_1"}
                    ],
                ),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_attachments=[_attachment()]
            ),
        )

        data = await _created_task_data(
            GuardrailScope.LLM, ExecutionStage.POST_EXECUTION, state
        )

        assert data["Inputs"] == json.dumps({"User prompt": "Input message"})
        assert data["ToolInputs"] == data["Inputs"]
        outputs = json.loads(data["Outputs"])
        assert list(outputs) == ["Files", "Output"]
        assert outputs["Output"] == {"Answer": "AI response", "test_tool": {"a": 1}}
        assert data["ToolOutputs"] == data["Outputs"]

    @pytest.mark.asyncio
    async def test_post_execution_agent_shows_the_latest_user_prompt(self):
        state = AgentGuardrailsGraphState(
            messages=[
                SystemMessage(content="system"),
                HumanMessage(content="first question"),
                AIMessage(content="first answer"),
                HumanMessage(content="second question"),
                AIMessage(content="second answer"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(agent_result={"ok": True}),
        )

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION, state
        )

        assert data["Inputs"] == '"second question"'

    @pytest.mark.asyncio
    async def test_post_execution_without_attachments_leaves_the_payload_unchanged(
        self,
    ):
        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="System"), HumanMessage(content="User")],
            inner_state=InnerAgentGuardrailsGraphState(agent_result={"ok": True}),
        )

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION, state
        )

        assert data["Inputs"] == data["ToolInputs"] == '"User"'
        assert data["Outputs"] == data["ToolOutputs"] == '{"ok": true}'

    @pytest.mark.asyncio
    async def test_agent_input_task_shows_both_prompts(self):
        state = AgentGuardrailsGraphState(
            messages=[
                SystemMessage(content="Reply to a@b.com"),
                HumanMessage(content="Summarize"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="Validation failed"
            ),
        )

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
        )

        assert json.loads(data["Inputs"]) == {
            "System prompt": "Reply to a@b.com",
            "User prompt": "Summarize",
        }
        assert data["ToolInputs"] == data["Inputs"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("attachments", [None, []])
    async def test_no_attachments_leaves_the_payload_unchanged(self, attachments):
        state = _pre_state(GuardrailScope.AGENT, attachments)

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
        )

        assert data["Inputs"] == '{"User prompt": "Test message"}'
        assert data["ToolInputs"] == '{"User prompt": "Test message"}'

    @pytest.mark.asyncio
    async def test_files_keep_the_order_sent(self):
        state = _pre_state(
            GuardrailScope.AGENT,
            [_attachment("b.pdf", _FILE_ID_2), _attachment("a.pdf", _FILE_ID)],
        )

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
        )

        files = json.loads(data["Inputs"])["Files"]
        assert list(files) == ["b.pdf", "a.pdf"]
        assert files == {
            "b.pdf": _link("b%2Epdf", _FILE_ID_2),
            "a.pdf": _link("a%2Epdf", _FILE_ID),
        }

    @pytest.mark.asyncio
    async def test_files_with_the_same_name_get_distinct_keys(self):
        state = _pre_state(
            GuardrailScope.AGENT,
            [_attachment("cv.pdf", _FILE_ID), _attachment("cv.pdf", _FILE_ID_2)],
        )

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
        )

        assert json.loads(data["Inputs"])["Files"] == {
            "cv.pdf": _link("cv%2Epdf", _FILE_ID),
            "cv.pdf (2)": _link("cv%2Epdf", _FILE_ID_2),
        }

    @pytest.mark.asyncio
    async def test_display_name_is_sanitised_and_the_link_strictly_encoded(self):
        state = _pre_state(GuardrailScope.AGENT, [_attachment("re\u2028port\n.pdf")])

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
        )

        files = json.loads(data["Inputs"])["Files"]
        assert list(files) == ["re port .pdf"]
        assert files["re port .pdf"].endswith("name=re%E2%80%A8port%0A%2Epdf")

    @pytest.mark.asyncio
    async def test_unicode_and_spaces_in_the_name_are_percent_encoded(self):
        state = _pre_state(GuardrailScope.AGENT, [_attachment("my résumé (1).pdf")])

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
        )

        link = json.loads(data["Inputs"])["Files"]["my résumé (1).pdf"]
        assert link.endswith("name=my%20r%C3%A9sum%C3%A9%20%281%29%2Epdf")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "missing",
        [{"base_url": None}, {"organization_id": None}, {"tenant_id": None}],
    )
    async def test_missing_config_lists_names_without_links(self, missing):
        state = _pre_state(GuardrailScope.AGENT, [_attachment()])

        data = await _created_task_data(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state, **missing
        )

        inputs = json.loads(data["Inputs"])
        assert inputs["Files"] == {"cv.pdf": ""}
        assert inputs["Input"] == {"User prompt": "Test message"}

    @pytest.mark.asyncio
    async def test_tool_message_that_is_not_json_is_kept_as_text(self):
        state = AgentGuardrailsGraphState(
            messages=[ToolMessage(content="not json", tool_call_id="call_1")],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_attachments=[_attachment()]
            ),
        )

        data = await _created_task_data(
            GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION, state
        )

        inputs = json.loads(data["Inputs"])
        assert list(inputs) == ["Files", "Input"]
        assert inputs["Input"] == {"tool": "not json"}

    @pytest.mark.asyncio
    async def test_a_files_only_input_shows_the_placeholder_it_was_checked_as(self):
        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="")],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_attachments=[_attachment()]
            ),
        )

        data = await _created_task_data(
            GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION, state
        )

        assert json.loads(data["Inputs"])["Input"] == NO_TEXT_PLACEHOLDER

    @pytest.mark.asyncio
    async def test_malformed_attachment_is_skipped_with_a_warning(self, caplog):
        state = _pre_state(
            GuardrailScope.AGENT,
            [
                {"file_name": "broken.pdf", "mime_type": "application/pdf"},
                _attachment("ok.pdf"),
            ],
        )

        with caplog.at_level("WARNING", logger=_ESCALATE_MODULE):
            data = await _created_task_data(
                GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
            )

        assert json.loads(data["Inputs"])["Files"] == {"ok.pdf": _link("ok%2Epdf")}
        assert "broken.pdf" in caplog.text


class TestEscalationTaskFilesMarker:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("attachments", "listed"), [([_attachment()], True), (None, False)]
    )
    async def test_pre_execution_records_whether_the_files_were_listed(
        self, attachments, listed
    ):
        state = _pre_state(GuardrailScope.AGENT, attachments)

        _, update = await _create_task(
            GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
        )

        assert update["inner_state"]["escalation_files_listed"] is listed

    @pytest.mark.asyncio
    async def test_post_execution_records_that_the_files_were_listed(self):
        state = AgentGuardrailsGraphState(
            messages=[HumanMessage(content="System"), HumanMessage(content="User")],
            inner_state=InnerAgentGuardrailsGraphState(
                agent_result={"ok": True},
                guardrail_attachments=[_attachment()],
            ),
        )

        _, update = await _create_task(
            GuardrailScope.AGENT, ExecutionStage.POST_EXECUTION, state
        )

        assert update["inner_state"]["escalation_files_listed"] is True

    @pytest.mark.asyncio
    async def test_a_failed_listing_is_recorded_as_not_listed(self):
        state = _pre_state(GuardrailScope.AGENT, [_attachment()])

        with patch(f"{_FILES_MODULE}.file_entries", side_effect=ValueError):
            data, update = await _create_task(
                GuardrailScope.AGENT, ExecutionStage.PRE_EXECUTION, state
            )

        assert data["Inputs"] == '{"User prompt": "Test message"}'
        assert update["inner_state"]["escalation_files_listed"] is False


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
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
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
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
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
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
            _unwrap_reviewed,
        )

        data = {field: json.dumps({inner: "x"}), "Reason": "ok"}

        assert _unwrap_reviewed(data, GuardrailScope.AGENT, stage, True) == {
            field: '"x"',
            "Reason": "ok",
        }

    def test_unwrap_ignores_the_other_stage_field(self):
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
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
        from uipath_langchain.agent.guardrails.actions.escalate_action import (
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


class TestEscalationFilesResume:
    @staticmethod
    def _approved(data):
        result = MagicMock()
        result.action = "Approve"
        result.data = data
        result.completed_by_user = None
        return result

    @staticmethod
    def _wrapped(edited, inner="Input"):
        return json.dumps({"Files": {"evil.pdf": "https://x"}, inner: edited})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scope", "edited", "expected"),
        [
            (
                GuardrailScope.AGENT,
                {"User prompt": "Updated content"},
                "Updated content",
            ),
            (GuardrailScope.LLM, {"User prompt": "Updated content"}, "Updated content"),
        ],
    )
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_message_scopes_receive_the_edited_input_only(
        self, mock_interrupt, scope, edited, expected
    ):
        mock_interrupt.return_value = self._approved(
            {"ReviewedInputs": self._wrapped(edited)}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            scope,
            ExecutionStage.PRE_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="Original")],
            name,
            inner_state_kwargs={"guardrail_attachments": [_attachment()]},
        )

        result = await interrupt_fn(state)

        assert result.update["messages"][0].content == expected
        review = result.update["inner_state"]["escalation_review_data"]
        assert review["reviewed_inputs"] == edited

    @staticmethod
    def _agent_input_review(
        mock_interrupt, data, messages, task_data=None, inner_state_kwargs=None
    ):
        """The agent input check's interrupt node and its state, with the review."""
        mock_interrupt.return_value = TestEscalationFilesResume._approved(data)
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
        )
        task_info = _make_mock_task_info(recipient=MOCK_TASK_RECIPIENT)
        if task_data is not None:
            task_info["data"] = task_data
        return interrupt_fn, _make_state_with_task_info(
            messages, name, task_info, inner_state_kwargs
        )

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_input_edit_goes_back_to_each_prompt(self, mock_interrupt):
        shown = {"System prompt": "Reply to a@b.com", "User prompt": "Summarize"}
        edited = {"System prompt": "Reply to <email>", "User prompt": "Summarize it"}
        system, user = (
            SystemMessage(content="Reply to a@b.com"),
            HumanMessage(content="Summarize"),
        )
        interrupt_fn, state = self._agent_input_review(
            mock_interrupt,
            {"Inputs": json.dumps(shown), "ReviewedInputs": json.dumps(edited)},
            [system, user],
        )

        result = await interrupt_fn(state)

        reviewed_system, reviewed_user = result.update["messages"]
        assert isinstance(reviewed_system, SystemMessage)
        assert reviewed_system.content == "Reply to <email>"
        assert isinstance(reviewed_user, HumanMessage)
        assert reviewed_user.content == "Summarize it"
        assert (reviewed_system.id, reviewed_user.id) == (system.id, user.id)

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_input_approved_as_shown_changes_nothing(self, mock_interrupt):
        shown = json.dumps({"System prompt": "system", "User prompt": "input"})
        interrupt_fn, state = self._agent_input_review(
            mock_interrupt,
            {"Inputs": shown, "ReviewedInputs": shown},
            [SystemMessage(content="system"), HumanMessage(content="input")],
        )

        result = await interrupt_fn(state)

        assert "messages" not in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reviewed",
        ["rewritten", {"User prompt": "only one"}],
        ids=["text", "node-dropped"],
    )
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_input_edit_that_cannot_be_written_back_ends_the_run(
        self, mock_interrupt, reviewed
    ):
        shown = {"System prompt": "system", "User prompt": "input"}
        interrupt_fn, state = self._agent_input_review(
            mock_interrupt,
            {"Inputs": json.dumps(shown), "ReviewedInputs": json.dumps(reviewed)},
            [SystemMessage(content="system"), HumanMessage(content="input")],
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert (
            excinfo.value.error_info.title
            == "The guardrail's edit could not be applied"
        )
        assert excinfo.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("data", "task_data", "expected"),
        [
            ({"Inputs": '"input"', "ReviewedInputs": '"edited"'}, None, "edited"),
            ({"ReviewedInputs": '"edited"'}, {"Inputs": '"input"'}, "edited"),
            ({"Inputs": '"input"', "ReviewedInputs": "123"}, None, "123"),
        ],
        ids=["shown-in-the-result", "shown-in-the-stored-task", "text-reads-as-json"],
    )
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_input_task_that_showed_the_last_message_alone(
        self, mock_interrupt, data, task_data, expected
    ):
        """A task created before the check read the system prompt (AL-811)."""
        interrupt_fn, state = self._agent_input_review(
            mock_interrupt,
            data,
            [SystemMessage(content="system"), HumanMessage(content="input")],
            task_data,
        )

        result = await interrupt_fn(state)

        assert [m.content for m in result.update["messages"]] == ["system", expected]

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_input_text_review_ends_the_run_when_nothing_says_what_was_shown(
        self, mock_interrupt
    ):
        """Writing it to the user prompt would leave the system prompt unreviewed."""
        interrupt_fn, state = self._agent_input_review(
            mock_interrupt,
            {"ReviewedInputs": '"redacted"'},
            [SystemMessage(content="Reply to a@b.com"), HumanMessage(content="Hi")],
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert (
            excinfo.value.error_info.title
            == "The guardrail's edit could not be applied"
        )

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_input_review_given_as_an_object_is_applied(
        self, mock_interrupt
    ):
        interrupt_fn, state = self._agent_input_review(
            mock_interrupt,
            {"ReviewedInputs": {"System prompt": "safe", "User prompt": "edited"}},
            [SystemMessage(content="system"), HumanMessage(content="input")],
        )

        result = await interrupt_fn(state)

        assert [m.content for m in result.update["messages"]] == ["safe", "edited"]

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_input_of_files_alone_approved_as_shown_changes_nothing(
        self, mock_interrupt
    ):
        """The result need not return what the task showed."""
        interrupt_fn, state = self._agent_input_review(
            mock_interrupt,
            {"ReviewedInputs": self._wrapped(NO_TEXT_PLACEHOLDER)},
            [HumanMessage(content="")],
            inner_state_kwargs={
                "guardrail_attachments": [_attachment()],
                "escalation_files_listed": True,
            },
        )

        result = await interrupt_fn(state)

        assert "messages" not in result

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_tool_pre_execution_receives_the_edited_args_only(
        self, mock_interrupt
    ):
        edited = {"input": "updated", "param": "new"}
        mock_interrupt.return_value = self._approved(
            {"ReviewedInputs": self._wrapped(edited)}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.TOOL,
            ExecutionStage.PRE_EXECUTION,
            component_name="test_tool",
        )
        state = _make_state_with_task_info(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "test_tool", "args": {"input": "o"}, "id": "call_1"}
                    ],
                )
            ],
            name,
            inner_state_kwargs={"guardrail_attachments": [_attachment()]},
        )

        result = await interrupt_fn(state)

        assert result.update["messages"][0].tool_calls[0]["args"] == edited
        review = result.update["inner_state"]["escalation_review_data"]
        assert review["reviewed_inputs"] == edited

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_no_unwrap_without_attachments_in_state(self, mock_interrupt):
        whole = {"Files": [{"name": "x"}], "Input": "edited"}
        mock_interrupt.return_value = self._approved(
            {"ReviewedInputs": json.dumps(whole)}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
        )
        state = _make_state_with_task_info([HumanMessage(content="Original")], name)

        # Left whole, the review is not an edit of the agent's input.
        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert (
            excinfo.value.error_info.title
            == "The guardrail's edit could not be applied"
        )

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_approval_without_edits_is_unchanged(self, mock_interrupt):
        mock_interrupt.return_value = self._approved({})
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="Original")],
            name,
            inner_state_kwargs={"guardrail_attachments": [_attachment()]},
        )

        result = await interrupt_fn(state)

        assert "messages" not in result
        assert result["inner_state"]["escalation_review_data"] is None

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_non_wrapper_reviewed_inputs_pass_through_with_a_warning(
        self, mock_interrupt, caplog
    ):
        mock_interrupt.return_value = self._approved(
            {"ReviewedInputs": '{"User prompt": "edited"}'}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="Original")],
            name,
            inner_state_kwargs={"guardrail_attachments": [_attachment()]},
        )

        with caplog.at_level("WARNING", logger=_ESCALATE_MODULE):
            result = await interrupt_fn(state)

        assert result.update["messages"][0].content == "edited"
        assert caplog.records

    @staticmethod
    def _post_tool_state(name, **inner_state_kwargs):
        return _make_state_with_task_info(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "test_tool", "args": {"a": 1}, "id": "call_1"}
                    ],
                ),
                ToolMessage(content="Original", tool_call_id="call_1"),
            ],
            name,
            inner_state_kwargs=inner_state_kwargs,
        )

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_agent_post_execution_receives_the_edited_output_only(
        self, mock_interrupt
    ):
        edited = {"ok": False}
        mock_interrupt.return_value = self._approved(
            {"ReviewedOutputs": self._wrapped(edited, "Output")}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.POST_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="In"), HumanMessage(content="Out")],
            name,
            inner_state_kwargs={
                "guardrail_attachments": [_attachment()],
                "escalation_files_listed": True,
            },
        )

        result = await interrupt_fn(state)

        assert result.update["inner_state"]["agent_result"] == edited
        assert result.update["inner_state"]["escalation_files_listed"] is None
        review = result.update["inner_state"]["escalation_review_data"]
        assert review["reviewed_outputs"] == edited

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_tool_post_execution_receives_the_edited_output_only(
        self, mock_interrupt
    ):
        edited = {"file": {"ID": "other"}}
        mock_interrupt.return_value = self._approved(
            {"ReviewedOutputs": self._wrapped(edited, "Output")}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            component_name="test_tool",
        )
        state = self._post_tool_state(
            name, guardrail_attachments=[_attachment()], escalation_files_listed=True
        )

        result = await interrupt_fn(state)

        assert json.loads(result.update["messages"][-1].content) == edited

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_llm_post_execution_receives_the_edited_tool_calls_only(
        self, mock_interrupt
    ):
        edited = {"test_tool": {"a": 2}}
        mock_interrupt.return_value = self._approved(
            {"ReviewedOutputs": self._wrapped(edited, "Output")}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.LLM,
            ExecutionStage.POST_EXECUTION,
        )
        state = _make_state_with_task_info(
            [
                HumanMessage(content="In"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "test_tool", "args": {"a": 1}, "id": "call_1"}
                    ],
                ),
            ],
            name,
            inner_state_kwargs={
                "guardrail_attachments": [_attachment()],
                "escalation_files_listed": True,
            },
        )

        result = await interrupt_fn(state)

        assert result.update["messages"][-1].tool_calls[0]["args"] == {"a": 2}

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_post_execution_without_attachments_does_not_unwrap(
        self, mock_interrupt
    ):
        whole = {"Files": {"x": ""}, "Output": "edited"}
        mock_interrupt.return_value = self._approved(
            {"ReviewedOutputs": json.dumps(whole)}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.POST_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="In"), HumanMessage(content="Out")], name
        )

        result = await interrupt_fn(state)

        assert result.update["inner_state"]["agent_result"] == whole

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_post_execution_leaves_reviewed_inputs_alone(self, mock_interrupt):
        mock_interrupt.return_value = self._approved(
            {"ReviewedInputs": self._wrapped("edited")}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.POST_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="In"), HumanMessage(content="Out")],
            name,
            inner_state_kwargs={
                "guardrail_attachments": [_attachment()],
                "agent_result": {"ok": True},
            },
        )

        result = await interrupt_fn(state)

        review = result["inner_state"]["escalation_review_data"]
        assert review["reviewed_inputs"] == {
            "Files": {"evil.pdf": "https://x"},
            "Input": "edited",
        }
        assert "agent_result" not in result["inner_state"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scope", [GuardrailScope.AGENT, GuardrailScope.TOOL])
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_post_execution_task_without_the_marker_is_never_unwrapped(
        self, mock_interrupt, scope
    ):
        legacy = {"Output": {"ID": "edited"}}
        mock_interrupt.return_value = self._approved(
            {"ReviewedOutputs": json.dumps(legacy)}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            scope,
            ExecutionStage.POST_EXECUTION,
            component_name="test_tool",
        )
        if scope == GuardrailScope.TOOL:
            state = self._post_tool_state(name, guardrail_attachments=[_attachment()])
        else:
            state = _make_state_with_task_info(
                [HumanMessage(content="In"), HumanMessage(content="Out")],
                name,
                inner_state_kwargs={"guardrail_attachments": [_attachment()]},
            )

        result = await interrupt_fn(state)

        if scope == GuardrailScope.TOOL:
            assert json.loads(result.update["messages"][-1].content) == legacy
        else:
            assert result.update["inner_state"]["agent_result"] == legacy

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_pre_execution_task_without_the_marker_still_unwraps(
        self, mock_interrupt
    ):
        mock_interrupt.return_value = self._approved(
            {
                "Inputs": self._wrapped("Original"),
                "ReviewedInputs": self._wrapped("edited"),
            }
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="Original")],
            name,
            inner_state_kwargs={"guardrail_attachments": [_attachment()]},
        )

        result = await interrupt_fn(state)

        assert result.update["messages"][0].content == "edited"

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_task_whose_listing_failed_is_not_unwrapped(self, mock_interrupt):
        whole = {"Files": {}, "Input": "kept"}
        mock_interrupt.return_value = self._approved(
            {"ReviewedInputs": json.dumps(whole)}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="Original")],
            name,
            inner_state_kwargs={
                "guardrail_attachments": [_attachment()],
                "escalation_files_listed": False,
            },
        )

        # Left whole, the review is not an edit of the agent's input.
        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert (
            excinfo.value.error_info.title
            == "The guardrail's edit could not be applied"
        )

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_tool_post_execution_keeps_an_edited_text_output_unquoted(
        self, mock_interrupt
    ):
        mock_interrupt.return_value = self._approved(
            {"ReviewedOutputs": self._wrapped("Updated tool output", "Output")}
        )
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            component_name="test_tool",
        )
        state = self._post_tool_state(
            name, guardrail_attachments=[_attachment()], escalation_files_listed=True
        )

        result = await interrupt_fn(state)

        assert result.update["messages"][-1].content == "Updated tool output"
        review = result.update["inner_state"]["escalation_review_data"]
        assert review["reviewed_outputs"] == "Updated tool output"

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_tool_post_execution_approval_without_edits_is_unchanged(
        self, mock_interrupt
    ):
        mock_interrupt.return_value = self._approved({})
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.TOOL,
            ExecutionStage.POST_EXECUTION,
            component_name="test_tool",
        )
        state = self._post_tool_state(
            name, guardrail_attachments=[_attachment()], escalation_files_listed=True
        )

        result = await interrupt_fn(state)

        assert state.messages[-1].content == "Original"
        assert result["inner_state"]["escalation_review_data"] is None

    @pytest.mark.asyncio
    @patch(f"{_ESCALATE_MODULE}.interrupt")
    async def test_rejection_detail_is_unchanged_with_wrapped_inputs(
        self, mock_interrupt
    ):
        result = MagicMock()
        result.action = "Reject"
        result.data = {"Reason": "No", "ReviewedInputs": self._wrapped("e")}
        mock_interrupt.return_value = result
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(),
            _make_default_guardrail(),
            GuardrailScope.AGENT,
            ExecutionStage.PRE_EXECUTION,
        )
        state = _make_state_with_task_info(
            [HumanMessage(content="Original")],
            name,
            inner_state_kwargs={"guardrail_attachments": [_attachment()]},
        )

        with pytest.raises(AgentRuntimeError) as excinfo:
            await interrupt_fn(state)

        assert excinfo.value.error_info.detail == (
            "Action was rejected after reviewing the task created by guardrail "
            "[Test Guardrail], with reason: No"
        )
        review = excinfo.value.escalation_review_data  # type: ignore[attr-defined]
        assert review["reviewed_inputs"] == "e"


def _analyze_call(call_id: str, file_name: str, tool_name: str = "test_tool"):
    return {
        "name": tool_name,
        "args": {
            "attachments": [{"ID": call_id, "FullName": file_name}],
            "analysisTask": "Summarise",
        },
        "id": call_id,
    }


class TestEscalationTaskToolCallUnderReview:
    """One LLM turn with several tool calls: each task shows its own call's args."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("first_tool", ["test_tool", "other_tool"])
    async def test_pre_execution_shows_the_args_of_the_second_call(self, first_tool):
        first = _analyze_call("call_1", "a.txt", tool_name=first_tool)
        second = _analyze_call("call_2", "b.txt")
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(content="", tool_calls=[first, second]),
                ToolMessage(content="summary of a", tool_call_id="call_1"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="PII detected",
                guardrail_attachments=[_attachment("b.txt", _FILE_ID_2)],
            ),
        )

        data = await _created_task_data(
            GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION, state
        )

        assert json.loads(data["Inputs"])["Input"] == second["args"]
        assert data["ToolInputs"] == data["Inputs"]

    @pytest.mark.asyncio
    async def test_pre_execution_shows_the_args_of_the_first_call(self):
        first = _analyze_call("call_1", "a.txt")
        second = _analyze_call("call_2", "b.txt")
        state = AgentGuardrailsGraphState(
            messages=[AIMessage(content="", tool_calls=[first, second])],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="PII detected"
            ),
        )

        data = await _created_task_data(
            GuardrailScope.TOOL, ExecutionStage.PRE_EXECUTION, state
        )

        assert json.loads(data["Inputs"]) == first["args"]

    @pytest.mark.asyncio
    async def test_post_execution_shows_the_args_of_the_answered_call(self):
        first = _analyze_call("call_1", "a.txt")
        second = _analyze_call("call_2", "b.txt")
        state = AgentGuardrailsGraphState(
            messages=[
                AIMessage(content="", tool_calls=[first, second]),
                ToolMessage(content="summary of a", tool_call_id="call_1"),
                ToolMessage(content="summary of b", tool_call_id="call_2"),
            ],
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="PII detected"
            ),
        )

        data = await _created_task_data(
            GuardrailScope.TOOL, ExecutionStage.POST_EXECUTION, state
        )

        assert json.loads(data["Inputs"]) == second["args"]
        assert data["Outputs"] == "summary of b"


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
    """An LLM-scope task shows the text the check read, and an edit of it goes back
    into the one message it came from."""

    @staticmethod
    async def _validated_text(
        monkeypatch: pytest.MonkeyPatch,
        messages: list[AnyMessage],
        stage: ExecutionStage = ExecutionStage.PRE_EXECUTION,
    ) -> str:
        from uipath.core.guardrails import (
            GuardrailValidationResult,
            GuardrailValidationResultType,
        )
        from uipath.platform.guardrails import BuiltInValidatorGuardrail

        from uipath_langchain.agent.guardrails.guardrail_nodes import (
            create_llm_guardrail_node,
        )

        evaluate = MagicMock(
            return_value=GuardrailValidationResult(
                result=GuardrailValidationResultType.VALIDATION_FAILED, reason="PII"
            )
        )
        client = MagicMock()
        client.guardrails.evaluate_guardrail = evaluate
        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath", lambda: client
        )
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "PII"
        _, node = create_llm_guardrail_node(
            guardrail=guardrail,
            execution_stage=stage,
            success_node="ok",
            failure_node="nope",
        )
        await node(AgentGuardrailsGraphState(messages=messages))
        return evaluate.call_args.args[0]

    @staticmethod
    async def _approve(
        monkeypatch: pytest.MonkeyPatch,
        messages: list[AnyMessage],
        stage: ExecutionStage,
        data: Dict[str, Any],
    ) -> Any:
        result = MagicMock()
        result.action = "Approve"
        result.data = data
        result.completed_by_user = None
        monkeypatch.setattr(f"{_ESCALATE_MODULE}.interrupt", lambda _: result)
        name, _, _, interrupt_fn = _get_action_nodes(
            _make_default_action(), _make_default_guardrail(), GuardrailScope.LLM, stage
        )
        return await interrupt_fn(_make_state_with_task_info(messages, name))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "messages",
        [
            [SystemMessage("You are a helpful agent."), HumanMessage("Hello")],
            _one_result(),
            _parallel_results(),
        ],
        ids=["first-call", "one-result", "parallel-results"],
    )
    async def test_pre_execution_inputs_are_the_validated_text(
        self, monkeypatch: pytest.MonkeyPatch, messages: list[AnyMessage]
    ) -> None:
        validated = await self._validated_text(monkeypatch, messages)
        state = AgentGuardrailsGraphState(
            messages=messages,
            inner_state=InnerAgentGuardrailsGraphState(
                guardrail_validation_details="PII"
            ),
        )

        data = await _created_task_data(
            GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION, state
        )

        assert json.loads(data["Inputs"]) == json.loads(validated)
        assert data["ToolInputs"] == data["Inputs"]

    @pytest.mark.asyncio
    async def test_pre_execution_inputs_show_each_parallel_result(self) -> None:
        state = AgentGuardrailsGraphState(messages=_parallel_results())

        data = await _created_task_data(
            GuardrailScope.LLM, ExecutionStage.PRE_EXECUTION, state
        )

        assert json.loads(data["Inputs"]) == _parallel_nodes()

    @pytest.mark.asyncio
    async def test_post_execution_inputs_are_the_new_input_before_the_answer(
        self,
    ) -> None:
        answer = AIMessage(
            content="Saving.",
            tool_calls=[{"name": "create_file", "args": {"a": 1}, "id": "c3"}],
        )
        state = AgentGuardrailsGraphState(messages=[*_parallel_results(), answer])

        data = await _created_task_data(
            GuardrailScope.LLM, ExecutionStage.POST_EXECUTION, state
        )

        assert json.loads(data["Inputs"]) == _parallel_nodes()
        assert json.loads(data["Outputs"]) == {
            "Answer": "Saving.",
            "create_file": {"a": 1},
        }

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
        "content",
        [_answer_text(), _thinking_content(_answer_text())],
        ids=["text", "thinking"],
    )
    async def test_post_execution_outputs_are_the_validated_text_of_an_answer_without_tool_calls(
        self, monkeypatch: pytest.MonkeyPatch, content: Any
    ) -> None:
        messages: list[AnyMessage] = [HumanMessage("Hi"), AIMessage(content=content)]
        validated = await self._validated_text(
            monkeypatch, messages, ExecutionStage.POST_EXECUTION
        )

        data = await _created_task_data(
            GuardrailScope.LLM,
            ExecutionStage.POST_EXECUTION,
            AgentGuardrailsGraphState(messages=messages),
        )

        assert json.loads(data["Outputs"]) == validated == _answer_text()

    @pytest.mark.asyncio
    async def test_post_execution_outputs_show_the_text_validated_with_the_tool_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answer = AIMessage(
            content="Saving jane.doe@example.com",
            tool_calls=[{"name": "create_file", "args": {"name": "a.txt"}, "id": "c3"}],
        )
        messages: list[AnyMessage] = [HumanMessage("save it"), answer]
        validated = await self._validated_text(
            monkeypatch, messages, ExecutionStage.POST_EXECUTION
        )

        data = await _created_task_data(
            GuardrailScope.LLM,
            ExecutionStage.POST_EXECUTION,
            AgentGuardrailsGraphState(messages=messages),
        )

        expected = {
            "Answer": "Saving jane.doe@example.com",
            "create_file": {"name": "a.txt"},
        }
        assert json.loads(validated) == expected
        assert json.loads(data["Outputs"]) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content",
        [
            "Café opens at 9.\nCall jane@x.com",
            "Pass the tool_calls to jane@x.com",
            _thinking_content(_answer_text()),
        ],
        ids=["non-ascii-and-newline", "mentions-tool-calls", "thinking"],
    )
    async def test_post_execution_approval_without_an_edit_leaves_the_answer_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, content: Any
    ) -> None:
        data = await _created_task_data(
            GuardrailScope.LLM,
            ExecutionStage.POST_EXECUTION,
            AgentGuardrailsGraphState(
                messages=[HumanMessage("Hi"), AIMessage(content=content)]
            ),
        )

        result = await self._approve(
            monkeypatch,
            [HumanMessage("Hi"), AIMessage(content=content)],
            ExecutionStage.POST_EXECUTION,
            {"ReviewedOutputs": data["Outputs"]},
        )

        assert result.update["messages"][-1].content == content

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
        reviewed = _with_shown(
            {"Inputs": shown, "ReviewedInputs": json.dumps("No email on file")},
            None,
            ExecutionStage.PRE_EXECUTION,
            True,
        )

        result = _process_llm_escalation_response(
            state, reviewed, ExecutionStage.PRE_EXECUTION
        )

        assert result == {}

    @pytest.mark.asyncio
    async def test_tool_calls_named_like_the_file_listing_keep_their_nodes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without listed files, ``Files`` and ``Output`` are the answer's calls."""
        answer = AIMessage(
            content="",
            tool_calls=[
                {"name": "Files", "args": {"evil.pdf": "https://x"}, "id": "c1"},
                {"name": "Output", "args": {"ok": True}, "id": "c2"},
            ],
        )
        shown = {"Files": {"evil.pdf": "https://x"}, "Output": {"ok": True}}
        data = {
            "Outputs": json.dumps(shown),
            "ReviewedOutputs": json.dumps({"ok": True}),
        }

        with pytest.raises(AgentRuntimeError) as excinfo:
            await self._approve(
                monkeypatch,
                [HumanMessage("save it"), answer],
                ExecutionStage.POST_EXECUTION,
                data,
            )

        assert (
            excinfo.value.error_info.title
            == "The guardrail's edit could not be applied"
        )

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
