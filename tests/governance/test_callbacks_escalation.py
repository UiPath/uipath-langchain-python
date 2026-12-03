"""Tests for governance ESCALATE handling in the LangChain callback handler."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_core.outputs import Generation, LLMResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command
from uipath.core.governance.exceptions import GovernanceBlockException
from uipath.core.governance.models import (
    Action,
    AuditRecord,
    LifecycleHook,
    RuleEvaluation,
)
from uipath.core.guardrails import GuardrailValidationResultType
from uipath.platform.common import CreateEscalation
from uipath.platform.guardrails.decorators import GuardrailBlockException

from uipath_langchain.governance import GovernanceCallbackHandler
from uipath_langchain.guardrails._action_context import current_action_context
from uipath_langchain.guardrails.enums import GuardrailExecutionStage, GuardrailScope
from uipath_langchain.guardrails.escalate_action import EscalateAction

LOGGER_PATH = "uipath_langchain.governance.callbacks.logger"


def _record(action: Action, hook: LifecycleHook) -> AuditRecord:
    return AuditRecord(
        timestamp=datetime.now(timezone.utc),
        agent_name="test-agent",
        runtime_id="test-session",
        hook=hook,
        evaluations=[
            RuleEvaluation(
                rule_id="iso-42001.r1",
                rule_name="Customer commitment",
                matched=True,
                detail="Model promised a refund",
                action=action,
            )
        ],
        final_action=action,
    )


@pytest.fixture
def evaluator() -> MagicMock:
    return MagicMock()


@pytest.fixture
def escalation() -> MagicMock:
    return MagicMock(spec=EscalateAction)


@pytest.fixture
def handler(evaluator: MagicMock, escalation: MagicMock) -> GovernanceCallbackHandler:
    return GovernanceCallbackHandler(
        evaluator=evaluator,
        agent_name="test-agent",
        session_id="test-session",
        escalation=escalation,
    )


class TestEscalateRouting:
    def test_before_model_escalate_calls_escalation_with_violation(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
        escalation: MagicMock,
    ) -> None:
        evaluator.evaluate_before_model.return_value = _record(
            Action.ESCALATE, LifecycleHook.BEFORE_MODEL
        )
        seen: dict[str, Any] = {}

        def _capture(result: Any, data: Any, name: str) -> None:
            seen["ctx"] = current_action_context()

        escalation.handle_validation_result.side_effect = _capture

        handler.on_llm_start({}, ["refund me"])

        result, data, name = escalation.handle_validation_result.call_args.args
        assert result.result == GuardrailValidationResultType.VALIDATION_FAILED
        assert result.reason == "Model promised a refund"
        assert data == "refund me"
        assert name == "Customer commitment"
        assert seen["ctx"].scope == GuardrailScope.LLM
        assert seen["ctx"].execution_stage == GuardrailExecutionStage.PRE
        # The context is reset once the escalation returns.
        assert current_action_context() is None

    def test_after_tool_escalate_uses_post_stage_and_tool_component(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
        escalation: MagicMock,
    ) -> None:
        evaluator.evaluate_after_tool.return_value = _record(
            Action.ESCALATE, LifecycleHook.AFTER_TOOL
        )
        seen: dict[str, Any] = {}
        escalation.handle_validation_result.side_effect = lambda *a: seen.setdefault(
            "ctx", current_action_context()
        )

        handler.on_tool_start({"name": "send_email"}, "x", run_id="r1")
        handler.on_tool_end("sent", run_id="r1")

        assert seen["ctx"].scope == GuardrailScope.TOOL
        assert seen["ctx"].execution_stage == GuardrailExecutionStage.POST
        assert seen["ctx"].component == "send_email"

    @pytest.mark.parametrize("action", [Action.ALLOW, Action.AUDIT])
    def test_non_escalate_actions_do_not_escalate(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
        escalation: MagicMock,
        action: Action,
    ) -> None:
        evaluator.evaluate_before_model.return_value = _record(
            action, LifecycleHook.BEFORE_MODEL
        )
        handler.on_llm_start({}, ["p"])
        escalation.handle_validation_result.assert_not_called()

    def test_escalate_without_config_logs_and_continues(
        self, evaluator: MagicMock
    ) -> None:
        handler = GovernanceCallbackHandler(
            evaluator=evaluator, agent_name="a", session_id="s"
        )
        evaluator.evaluate_before_model.return_value = _record(
            Action.ESCALATE, LifecycleHook.BEFORE_MODEL
        )
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_llm_start({}, ["p"])  # must not raise
        mock_logger.warning.assert_called_once()
        assert "no escalation" in mock_logger.warning.call_args.args[0]

    def test_reject_raises_governance_block(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
        escalation: MagicMock,
    ) -> None:
        evaluator.evaluate_after_model.return_value = _record(
            Action.ESCALATE, LifecycleHook.AFTER_MODEL
        )
        escalation.handle_validation_result.side_effect = GuardrailBlockException(
            title="rejected", detail="Not allowed to promise refunds"
        )
        with pytest.raises(GovernanceBlockException) as exc_info:
            handler.on_llm_end(LLMResult(generations=[[Generation(text="ok")]]))
        assert exc_info.value.rule_id == "iso-42001.r1"
        assert "Not allowed to promise refunds" in str(exc_info.value)


class TestGraphInterruptPropagates:
    """``interrupt()`` raises ``GraphInterrupt``; swallowing it would skip the pause."""

    @pytest.mark.parametrize(
        "evaluate_name, fire",
        [
            ("evaluate_before_model", lambda h: h.on_llm_start({}, ["p"])),
            (
                "evaluate_before_model",
                lambda h: h.on_chat_model_start({}, [[HumanMessage("p")]]),
            ),
            (
                "evaluate_after_model",
                lambda h: h.on_llm_end(LLMResult(generations=[[Generation(text="o")]])),
            ),
            ("evaluate_tool_call", lambda h: h.on_tool_start({"name": "t"}, "x")),
            ("evaluate_after_tool", lambda h: h.on_tool_end("o")),
        ],
    )
    def test_graph_interrupt_is_not_swallowed(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
        escalation: MagicMock,
        evaluate_name: str,
        fire: Any,
    ) -> None:
        getattr(evaluator, evaluate_name).return_value = _record(
            Action.ESCALATE, LifecycleHook.BEFORE_MODEL
        )
        escalation.handle_validation_result.side_effect = GraphInterrupt(())
        with pytest.raises(GraphInterrupt):
            fire(handler)


class _EscalatingEvaluator:
    """Escalates every BEFORE_MODEL evaluation; allows everything else."""

    def __init__(self) -> None:
        self.calls = 0

    def evaluate_before_model(self, **kwargs: Any) -> AuditRecord:
        self.calls += 1
        return _record(Action.ESCALATE, LifecycleHook.BEFORE_MODEL)

    def __getattr__(self, name: str) -> Any:
        return lambda **kwargs: _record(Action.ALLOW, LifecycleHook.AFTER_MODEL)


def _graph_with(handler: BaseCallbackHandler) -> Any:
    llm = FakeListChatModel(responses=["hi"])

    def model_node(state: MessagesState) -> dict[str, Any]:
        return {"messages": [llm.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", model_node)
    graph.add_edge(START, "model")
    return graph.compile(checkpointer=InMemorySaver())


class TestEndToEndInLangGraph:
    """A real graph: the violation suspends the run with a ``CreateEscalation``."""

    def test_violation_suspends_with_create_escalation_then_approve_continues(
        self,
    ) -> None:
        evaluator = _EscalatingEvaluator()
        handler = GovernanceCallbackHandler(
            evaluator=evaluator,  # type: ignore[arg-type]
            agent_name="a",
            session_id="s",
            escalation=EscalateAction(app_name="GovApp", app_folder_path="Shared"),
        )
        app = _graph_with(handler)
        config: dict[str, Any] = {
            "configurable": {"thread_id": "t"},
            "callbacks": [handler],
        }

        out = app.invoke({"messages": [HumanMessage("refund me")]}, config)

        (pending,) = out["__interrupt__"]
        assert isinstance(pending.value, CreateEscalation)
        assert pending.value.app_name == "GovApp"
        assert pending.value.data is not None
        assert pending.value.data["GuardrailName"] == "Customer commitment"
        assert pending.value.data["ExecutionStage"] == "PreExecution"
        assert "hi" not in [m.content for m in out["messages"]]

        out = app.invoke(Command(resume={"action": "Approve"}), config)

        assert "__interrupt__" not in out
        assert [m.content for m in out["messages"]] == ["refund me", "hi"]
        # The node re-runs on resume, so the evaluator runs again.
        assert evaluator.calls == 2

    def test_reject_ends_the_run_with_governance_block(self) -> None:
        handler = GovernanceCallbackHandler(
            evaluator=_EscalatingEvaluator(),  # type: ignore[arg-type]
            agent_name="a",
            session_id="s",
            escalation=EscalateAction(app_name="GovApp"),
        )
        app = _graph_with(handler)
        config: dict[str, Any] = {
            "configurable": {"thread_id": "t"},
            "callbacks": [handler],
        }
        app.invoke({"messages": [HumanMessage("refund me")]}, config)

        with pytest.raises(GovernanceBlockException, match="no refunds"):
            app.invoke(
                Command(resume={"action": "Reject", "data": {"Reason": "no refunds"}}),
                config,
            )
