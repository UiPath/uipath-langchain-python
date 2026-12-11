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
from langgraph.types import Command, interrupt
from uipath.core.guardrails import (
    BaseGuardrail,
    GuardrailSelector,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.attachments import Attachment
from uipath.platform.guardrails import BuiltInValidatorGuardrail, GuardrailScope
from uipath.platform.guardrails.guardrails import EnumParameterValue

import uipath_langchain.agent.react.guardrails.guardrails_subgraph as mod
from tests.agent.guardrails.test_guardrail_utils import (
    FakeStateGraph,
    fake_action,
    fake_factory,
)
from uipath_langchain.agent.guardrails.actions import GuardrailAction
from uipath_langchain.agent.guardrails.actions.base_action import GuardrailActionNode
from uipath_langchain.agent.guardrails.types import ExecutionStage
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


class _Review(GuardrailAction):
    """Pauses the run for a review, as an escalation does; a rejection ends it."""

    @property
    def action_type(self) -> str:
        return "Escalate"

    def action_node(
        self,
        *,
        guardrail: BaseGuardrail,
        scope: GuardrailScope,
        execution_stage: ExecutionStage,
        guarded_component_name: str,
    ) -> GuardrailActionNode:
        def review(state: Any) -> dict[str, Any]:
            if interrupt("review") == "rejected":
                raise RuntimeError("rejected")
            return {}

        return f"review_{execution_stage.name.lower()}", review


class TestLlmInputFilesAcrossModelCalls:
    """The files an LLM input check sent are kept in the agent's state."""

    _CV = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"
    _RECORD = {"llm_pre_execution_attacks": [_CV]}

    @staticmethod
    def _graph(monkeypatch: pytest.MonkeyPatch, sent: list[list[str]]) -> Any:
        """An agent whose LLM input check fails once, then passes."""

        class Guardrails:
            def evaluate_guardrail(self, text, guardrail, *, attachments=None, **_):
                sent.append([a.id for a in attachments or []])
                return GuardrailValidationResult(
                    result=GuardrailValidationResultType.VALIDATION_FAILED
                    if len(sent) == 1
                    else GuardrailValidationResultType.PASSED,
                    reason="",
                )

        monkeypatch.setattr(
            "uipath_langchain.agent.guardrails.guardrail_nodes.UiPath",
            lambda: SimpleNamespace(guardrails=Guardrails()),
        )
        guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
        guardrail.name = "attacks"
        guardrail.validator_type = "user_prompt_attacks"
        guardrail.selector = GuardrailSelector(scopes=[GuardrailScope.LLM])
        guardrail.validator_parameters = [
            EnumParameterValue.model_validate(
                {"$parameterType": "enum", "id": "detectionScope", "value": "Both"}
            )
        ]
        llm = ("llm", lambda state: {"messages": [AIMessage("ok")]})
        builder = StateGraph(AgentGraphState)
        builder.add_node(
            "agent", mod.create_llm_guardrails_subgraph(llm, [(guardrail, _Review())])
        )
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)
        return builder.compile(checkpointer=InMemorySaver())

    def _first_run(self) -> dict[str, Any]:
        cv = Attachment(
            id=uuid.UUID(self._CV), full_name="cv.pdf", mime_type="application/pdf"
        )
        return {
            "messages": [HumanMessage("Screen the CV.")],
            "inner_state": InnerAgentGraphState(job_attachments={self._CV: cv}),
        }

    @pytest.mark.asyncio
    async def test_a_held_file_is_sent_once_across_a_paused_review(self, monkeypatch):
        sent: list[list[str]] = []
        graph = self._graph(monkeypatch, sent)
        config: Any = {"configurable": {"thread_id": "t"}}

        await graph.ainvoke(self._first_run(), config)
        (task,) = graph.get_state(config, subgraphs=True).tasks
        paused = task.state.values["inner_state"].guardrail_files_sent
        await graph.ainvoke(Command(resume="approved"), config)
        await graph.ainvoke({"messages": [HumanMessage("And again.")]}, config)

        assert paused == self._RECORD
        assert sent == [[self._CV], []]
        state = graph.get_state(config).values
        assert state["inner_state"].guardrail_files_sent == self._RECORD

    @pytest.mark.asyncio
    async def test_a_file_a_reviewer_rejected_is_sent_again_on_the_next_run(
        self, monkeypatch
    ):
        sent: list[list[str]] = []
        graph = self._graph(monkeypatch, sent)
        config: Any = {"configurable": {"thread_id": "t"}}
        await graph.ainvoke(self._first_run(), config)
        with pytest.raises(RuntimeError):
            await graph.ainvoke(Command(resume="rejected"), config)

        await graph.ainvoke({"messages": [HumanMessage("Again.")]}, config)

        assert sent == [[self._CV], [self._CV]]
