"""Tests for LLM guardrails subgraph construction."""

import types
import uuid
from types import SimpleNamespace
from typing import Any, Sequence
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Command
from uipath.agent.models.agent import AgentEscalationRecipientType, StandardRecipient
from uipath.core.guardrails import (
    BaseGuardrail,
    GuardrailSelector,
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.action_center.tasks import Task
from uipath.platform.attachments import Attachment
from uipath.platform.guardrails import BuiltInValidatorGuardrail, GuardrailScope
from uipath.platform.guardrails.guardrails import EnumParameterValue

import uipath_langchain.agent.react.guardrails.guardrails_subgraph as mod
from tests.agent.guardrails.test_guardrail_utils import (
    FakeStateGraph,
    fake_action,
    fake_factory,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.guardrails.actions import (
    BlockAction,
    EscalateAction,
    GuardrailAction,
    LogAction,
)
from uipath_langchain.agent.react.types import AgentGraphState, InnerAgentGraphState


class TestLlmGuardrailsSubgraph:
    def test_no_applicable_guardrails_returns_original_node(self):
        """If no guardrails match the scope, the original node should be returned."""
        inner = ("inner", lambda s: s)
        guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] = []

        # Case with empty guardrails
        result = mod.create_llm_guardrails_subgraph(
            llm_node=inner, guardrails=guardrails
        )
        assert result == inner[1]

        # Case with None guardrails
        result_none = mod.create_llm_guardrails_subgraph(
            llm_node=inner, guardrails=None
        )
        assert result_none == inner[1]

        # Case with guardrails but none matching LLM scope
        non_matching_guardrail = MagicMock()
        non_matching_guardrail.selector = types.SimpleNamespace(
            scopes=[GuardrailScope.TOOL]
        )
        guardrails_non_match = [(non_matching_guardrail, MagicMock())]

        result_non_match = mod.create_llm_guardrails_subgraph(
            llm_node=inner, guardrails=guardrails_non_match
        )
        assert result_non_match == inner[1]

    def test_two_guardrails_build_chains_pre_and_post(self, monkeypatch):
        """Two guardrails should create reverse-ordered pre/post chains with failure edges."""
        monkeypatch.setattr(mod, "StateGraph", FakeStateGraph)
        monkeypatch.setattr(mod, "START", "START")
        monkeypatch.setattr(mod, "END", "END")
        # Use fake factory to control eval node names
        monkeypatch.setattr(mod, "create_llm_guardrail_node", fake_factory("eval"))

        # Guardrails g1 (first), g2 (second); builder processes last first
        guardrail1 = MagicMock()
        guardrail1.name = "guardrail1"
        guardrail1.selector = GuardrailSelector(scopes=[GuardrailScope.LLM])

        guardrail2 = MagicMock()
        guardrail2.name = "guardrail2"
        guardrail2.selector = GuardrailSelector(scopes=[GuardrailScope.LLM])

        a1 = fake_action("log")
        a2 = fake_action("block")
        guardrails = [(guardrail1, a1), (guardrail2, a2)]

        inner = ("inner", lambda s: s)
        compiled = mod.create_llm_guardrails_subgraph(
            llm_node=inner,
            guardrails=guardrails,
        )

        # Expected node names
        pre_g1 = "eval_pre_execution_guardrail1"
        log_pre_g1 = "log_pre_execution_guardrail1"
        pre_g2 = "eval_pre_execution_guardrail2"
        block_pre_g2 = "block_pre_execution_guardrail2"
        post_g1 = "eval_post_execution_guardrail1"
        log_post_g1 = "log_post_execution_guardrail1"
        post_g2 = "eval_post_execution_guardrail2"
        block_post_g2 = "block_post_execution_guardrail2"

        # Edges (order not guaranteed; compare as a set)
        expected_edges = {
            # Pre-execution chain
            ("START", pre_g1),
            (log_pre_g1, pre_g2),
            (block_pre_g2, "inner"),
            # Inner to post-execution chain
            ("inner", post_g1),
            # Post-execution failure routing to END
            (log_post_g1, post_g2),
            (block_post_g2, "END"),
        }
        assert expected_edges.issubset(set(compiled.edges))

        # Ensure expected nodes are present
        node_names = {name for name, _ in compiled.nodes}
        for name in [
            pre_g1,
            pre_g2,
            post_g1,
            post_g2,
            log_pre_g1,
            block_pre_g2,
            log_post_g1,
            block_post_g2,
            "inner",
        ]:
            assert name in node_names


_PROVIDER_ERROR = GuardrailValidationErrorType.PROVIDER_ERROR
_CV = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"
_NOT_READ = "Not evaluated: the supplied file could not be read (text/plain)."
_SKIPPED = "Skipped: this guardrail is disabled by AI Trust Layer policy: Strict."
_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason="flagged"
)
_ACTIONS = {
    "log": LogAction(message=None),
    "block": BlockAction(reason="flagged"),
    "escalate": EscalateAction(
        app_name="app",
        app_folder_path="Shared",
        version=1,
        recipient=StandardRecipient(
            type=AgentEscalationRecipientType.USER_EMAIL, value="a@b.com"
        ),
    ),
}


class TestLlmInputFilesAcrossModelCalls:
    """The files an LLM input check sent are kept in the agent's state once the
    service read them and the run went on with them."""

    @staticmethod
    def _graph(
        monkeypatch: pytest.MonkeyPatch,
        sent: list[list[str]],
        action: str,
        first: GuardrailValidationResult,
    ) -> Any:
        """An agent whose LLM input check answers ``first``, then passes."""

        class Guardrails:
            def evaluate_guardrail(self, text, guardrail, *, attachments=None, **_):
                sent.append([a.id for a in attachments or []])
                return first if len(sent) == 1 else _PASSED

        class Tasks:
            async def create_async(self, **_: Any) -> Task:
                return Task(id=1, key="k", title="t")

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: SimpleNamespace(guardrails=Guardrails()),
        )
        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.actions.escalate_action.UiPath",
            lambda: SimpleNamespace(tasks=Tasks()),
        )
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "attacks"
        guardrail.description = "attacks"
        guardrail.validator_type = "user_prompt_attacks"
        guardrail.selector = GuardrailSelector(scopes=[GuardrailScope.LLM])
        guardrail.validator_parameters = [
            EnumParameterValue.model_validate(
                {"$parameterType": "enum", "id": "detectionScope", "value": "Both"}
            )
        ]
        llm = ("llm", lambda state: {"messages": [AIMessage("ok")]})
        guarded = [(guardrail, _ACTIONS[action])]
        builder = StateGraph(AgentGraphState)
        builder.add_node("agent", mod.create_llm_guardrails_subgraph(llm, guarded))
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)
        return builder.compile(checkpointer=InMemorySaver())

    async def _two_runs(
        self, graph: Any, decision: str | None = None
    ) -> dict[str, list[str]]:
        """A run, its review if one pauses it, and a second run; the record after."""
        config: Any = {"configurable": {"thread_id": "t"}}
        cv = Attachment(
            id=uuid.UUID(_CV), full_name="cv.pdf", mime_type="application/pdf"
        )
        first = {
            "messages": [HumanMessage("Screen the CV.")],
            "inner_state": InnerAgentGraphState(job_attachments={_CV: cv}),
        }
        try:
            await graph.ainvoke(first, config)
            if decision is not None:
                await graph.ainvoke(
                    Command(resume=Task(action=decision, data={})), config
                )
        except AgentRuntimeError:
            pass
        await graph.ainvoke({"messages": [HumanMessage("And again.")]}, config)
        return graph.get_state(config).values["inner_state"].guardrail_files_sent

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("action", "first", "decision"),
        [
            ("log", _PASSED, None),
            ("log", _FAILED, None),
            ("escalate", _FAILED, "Approve"),
            (
                "log",
                _PASSED.model_copy(
                    update={
                        "reason": "No attack. Not inspected: 1 of the 2 supplied files.",
                        "inspected_attachment_ids": [_CV.upper()],
                    }
                ),
                None,
            ),
        ],
        ids=["passed", "failed-and-logged", "escalated-and-approved", "inspected"],
    )
    async def test_a_file_the_run_went_on_with_is_sent_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
        action: str,
        first: GuardrailValidationResult,
        decision: str | None,
    ) -> None:
        sent: list[list[str]] = []
        graph = self._graph(monkeypatch, sent, action, first)

        record = await self._two_runs(graph, decision)

        assert sent == [[_CV], []]
        assert list(record.values()) == [[_CV]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("action", "first", "decision"),
        [
            ("block", _FAILED, None),
            ("escalate", _FAILED, "Reject"),
            ("log", _FAILED.model_copy(update={"error_type": _PROVIDER_ERROR}), None),
            ("log", _PASSED.model_copy(update={"reason": _NOT_READ}), None),
            ("log", _PASSED.model_copy(update={"reason": _SKIPPED}), None),
            ("log", _FAILED.model_copy(update={"inspected_attachment_ids": []}), None),
            (
                "log",
                _PASSED.model_copy(
                    update={"not_evaluated_reason": "noReadableFileContent"}
                ),
                None,
            ),
        ],
        ids=[
            "blocked",
            "rejected",
            "not-checked",
            "file-not-read",
            "skipped",
            "failed-without-reading",
            "not-evaluated",
        ],
    )
    async def test_a_file_the_service_or_the_run_did_not_let_through_is_sent_again(
        self,
        monkeypatch: pytest.MonkeyPatch,
        action: str,
        first: GuardrailValidationResult,
        decision: str | None,
    ) -> None:
        sent: list[list[str]] = []
        graph = self._graph(monkeypatch, sent, action, first)

        record = await self._two_runs(graph, decision)

        assert sent == [[_CV], [_CV]]
        assert list(record.values()) == [[_CV]]
