"""Separate guardrail middlewares share one container span per stage."""

import asyncio
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from openinference.instrumentation.langchain import (
    LangChainInstrumentor,
    get_ancestor_spans,
    get_current_span,
)
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import (
    NonRecordingSpan,
    Span,
    SpanContext,
    SpanKind,
    StatusCode,
    TraceFlags,
)
from uipath.core.guardrails import (
    GuardrailScope,
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.action_center.tasks import Task
from uipath.platform.guardrails.decorators import BlockAction, LogAction

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.guardrails import EscalateAction, GuardrailExecutionStage
from uipath_langchain.guardrails import escalate_action as escalate_module
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import (
    UiPathDeterministicGuardrailMiddleware,
    UiPathPIIDetectionMiddleware,
    UiPathPromptInjectionMiddleware,
    _base,
    _grouping,
)
from uipath_langchain.guardrails.middlewares._grouping import (
    checked_container_context,
    checking_container,
    close_deferred_guardrail_containers,
    close_guardrail_container_under,
    enable_guardrail_grouping,
    guardrail_stage,
    in_checked_container,
    is_exported,
    raise_container_verbosity,
    register_guardrail_parent_resolver,
)
from uipath_langchain.guardrails.middlewares._review_spans import (
    REVIEW_TASK,
    review_task_spans,
)
from uipath_langchain.guardrails.middlewares._spans import current_span_context
from uipath_langchain.guardrails.models import PIIDetectionEntity
from uipath_langchain.guardrails.tracing import (
    GuardrailReview,
    GuardrailReviewOutcome,
    guardrail_container_under,
    hold_guardrail_container_under,
    last_guardrail_check_end_under,
)

from ._llm_hooks import model_hook, model_request
from ._reviews import tracking_reviews

_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason="found"
)
_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
_STATE = {"messages": [HumanMessage(content="mail me at a@b.com")]}
_OPENINFERENCE = "openinference.instrumentation.langchain"


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    monkeypatch.setattr(_grouping, "_state", _grouping._GroupingState())
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    exporter.provider = provider  # type: ignore[attr-defined]
    yield exporter
    UiPathSpanUtils.register_current_span_provider(None)
    UiPathSpanUtils.register_current_span_ancestors_provider(None)
    provider.shutdown()


class _Graph:
    """Plays LangGraph: a graph span and node spans started in order."""

    def __init__(self, exporter: InMemorySpanExporter) -> None:
        self.exporter = exporter
        self._tracer = exporter.provider.get_tracer(_OPENINFERENCE)  # type: ignore[attr-defined]
        self.current: Span | None = None
        self.span = self._tracer.start_span("LangGraph")

    @contextmanager
    def node(
        self,
        name: str,
        parent: Span | None = None,
        attributes: dict[str, Any] | None = None,
        start_time: int | None = None,
    ) -> Iterator[Span]:
        span = self._tracer.start_span(
            name,
            context=trace.set_span_in_context(parent or self.span),
            attributes=attributes,
            start_time=start_time,
        )
        previous, self.current = self.current, span
        try:
            yield span
        finally:
            self.current = previous
            span.end()

    def finish(self) -> list[ReadableSpan]:
        self.span.end()
        return list(self.exporter.get_finished_spans())


@pytest.fixture
def graph(exporter: InMemorySpanExporter) -> _Graph:
    fake = _Graph(exporter)
    enable_guardrail_grouping(exporter.provider, lambda: fake.current)  # type: ignore[attr-defined]
    return fake


def _hook(middleware: Any, name: str) -> Any:
    [hook] = [h for h in middleware if h.name.endswith(name)]
    return hook


def _named(spans: list[ReadableSpan], name: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name == name]


def _children(spans: list[ReadableSpan], parent: ReadableSpan) -> list[str]:
    return [
        s.name
        for s in spans
        if s.parent is not None and s.parent.span_id == parent.context.span_id
    ]


def _level(span: ReadableSpan) -> Any:
    return (span.attributes or {}).get("verbosityLevel")


def _pii(**kwargs: Any) -> UiPathPIIDetectionMiddleware:
    return UiPathPIIDetectionMiddleware(
        scopes=kwargs.pop("scopes", [GuardrailScope.LLM]),
        action=kwargs.pop("action", LogAction()),
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        **kwargs,
    )


def _rule(stage: GuardrailExecutionStage) -> UiPathDeterministicGuardrailMiddleware:
    return UiPathDeterministicGuardrailMiddleware(
        tools=["get_weather"],
        rules=[lambda *args: True],
        action=LogAction(),
        stage=stage,
        name="Rule",
    )


def _tool_request() -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"id": "tc1", "name": "get_weather", "args": {"city": "London"}},
        tool=MagicMock(),
        state={},
        runtime=MagicMock(),
    )


def _agent_pii(**kwargs: Any) -> UiPathPIIDetectionMiddleware:
    return _pii(scopes=[GuardrailScope.AGENT], **kwargs)


class TestStages:
    """Agent checks run in their own nodes: their container goes beside them."""

    async def test_guardrail_nodes_of_one_stage_share_a_container(
        self, graph: _Graph
    ) -> None:
        pii = _agent_pii()
        second = _agent_pii(name="Second PII")
        pii_hook = _hook(pii, "_before_agent")
        second_hook = _hook(second, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            patch.object(second, "_evaluate_guardrail", return_value=_FAILED),
        ):
            with graph.node(f"{pii_hook.name}.before_agent"):
                await pii_hook.abefore_agent(_STATE, MagicMock())
            with graph.node(f"{second_hook.name}.before_agent"):
                await second_hook.abefore_agent(_STATE, MagicMock())
        with graph.node("model") as model:
            model_start = model.start_time  # type: ignore[attr-defined]
        spans = graph.finish()

        [container] = _named(spans, "Agent input guardrail check")
        assert (container.attributes or {})["span_type"] == "agentPreGuardrails"
        assert container.parent is not None
        assert container.parent.span_id == graph.span.get_span_context().span_id
        assert _children(spans, container) == ["Log", "Log"]
        assert container.end_time == model_start
        assert container.status.status_code == StatusCode.OK

    async def test_an_outgoing_request_does_not_end_the_container(
        self, graph: _Graph
    ) -> None:
        pii = _agent_pii()
        second = _agent_pii(name="Second PII")
        pii_hook = _hook(pii, "_before_agent")
        second_hook = _hook(second, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            patch.object(second, "_evaluate_guardrail", return_value=_FAILED),
        ):
            with graph.node(f"{pii_hook.name}.before_agent"):
                await pii_hook.abefore_agent(_STATE, MagicMock())
            graph._tracer.start_span(
                "POST",
                context=trace.set_span_in_context(graph.span),
                kind=SpanKind.CLIENT,
            ).end()
            with graph.node(f"{second_hook.name}.before_agent"):
                await second_hook.abefore_agent(_STATE, MagicMock())
        spans = graph.finish()

        [container] = _named(spans, "Agent input guardrail check")
        assert _children(spans, container) == ["Log", "Log"]

    async def test_a_container_never_ends_before_its_last_check(
        self, graph: _Graph
    ) -> None:
        pii = _agent_pii()
        hook = _hook(pii, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            graph.node(f"{hook.name}.before_agent"),
        ):
            await hook.abefore_agent(_STATE, MagicMock())
        # A coarse clock stamps the next node's start before the check ended.
        with graph.node("model", start_time=time.time_ns() - 10_000_000):
            pass
        spans = graph.finish()

        [container] = _named(spans, "Agent input guardrail check")
        [log] = _named(spans, "Log")
        assert container.end_time is not None
        assert log.end_time is not None
        assert container.end_time >= log.end_time

    async def test_the_container_carries_the_execution_id(self, graph: _Graph) -> None:
        pii = _agent_pii()
        hook = _hook(pii, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            graph.node(
                f"{hook.name}.before_agent", attributes={"execution.id": "exec-1"}
            ),
        ):
            await hook.abefore_agent(_STATE, MagicMock())
        spans = graph.finish()

        [container] = _named(spans, "Agent input guardrail check")
        assert (container.attributes or {})["execution.id"] == "exec-1"

    async def test_another_node_between_guardrails_splits_the_stage(
        self, graph: _Graph
    ) -> None:
        pii = _agent_pii()
        second = _agent_pii(name="Second PII")
        pii_hook = _hook(pii, "_before_agent")
        second_hook = _hook(second, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            patch.object(second, "_evaluate_guardrail", return_value=_FAILED),
        ):
            with graph.node(f"{pii_hook.name}.before_agent"):
                await pii_hook.abefore_agent(_STATE, MagicMock())
            with graph.node("SummarizationMiddleware.before_agent"):
                pass
            with graph.node(f"{second_hook.name}.before_agent"):
                await second_hook.abefore_agent(_STATE, MagicMock())
        spans = graph.finish()

        assert len(_named(spans, "Agent input guardrail check")) == 2

    async def test_a_block_marks_the_container_as_failed(self, graph: _Graph) -> None:
        pii = _agent_pii(action=BlockAction())
        hook = _hook(pii, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            pytest.raises(AgentRuntimeError),
            graph.node(f"{hook.name}.before_agent"),
        ):
            await hook.abefore_agent(_STATE, MagicMock())
        spans = graph.finish()

        [container] = _named(spans, "Agent input guardrail check")
        assert container.status.status_code == StatusCode.ERROR

    async def test_a_grouping_failure_still_runs_the_check(self, graph: _Graph) -> None:
        pii = _agent_pii(action=BlockAction())
        hook = _hook(pii, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            patch.object(_grouping, "_shared_container", side_effect=RuntimeError),
            pytest.raises(AgentRuntimeError),
            graph.node(f"{hook.name}.before_agent"),
        ):
            await hook.abefore_agent(_STATE, MagicMock())
        spans = graph.finish()

        assert _named(spans, "Agent input guardrail check") == []
        assert len(_named(spans, "Block")) == 1

    async def test_a_stage_with_nothing_to_check_leaves_no_container(
        self, graph: _Graph
    ) -> None:
        pii = _agent_pii()
        hook = _hook(pii, "_before_agent")

        with (
            patch.object(pii, "_evaluate_guardrail") as evaluate,
            graph.node(f"{hook.name}.before_agent"),
        ):
            await hook.abefore_agent({"messages": []}, MagicMock())
        spans = graph.finish()

        evaluate.assert_not_called()
        assert not _named(spans, "Agent input guardrail check")


class TestModel:
    """LLM checks run around the model call: their containers go inside ``model``."""

    @staticmethod
    def _model_run(graph: _Graph, model: Span) -> Any:
        async def handler(request: Any) -> AIMessage:
            with graph.node("Model run", parent=model):
                return AIMessage("mail a@b.com")

        return handler

    async def test_input_checks_share_a_container_until_the_model_runs(
        self, graph: _Graph
    ) -> None:
        pii = _pii(stage=GuardrailExecutionStage.PRE)
        injection = UiPathPromptInjectionMiddleware(action=LogAction())
        outer, inner = model_hook(pii), model_hook(injection)

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            patch.object(injection, "_evaluate_guardrail", return_value=_FAILED),
            graph.node("model") as model,
        ):
            run = self._model_run(graph, model)

            async def through_inner(request: Any) -> Any:
                return await inner.awrap_model_call(request, run)

            await outer.awrap_model_call(model_request(), through_inner)
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        [model_run] = _named(spans, "Model run")
        assert (container.attributes or {})["span_type"] == "llmPreGuardrails"
        assert container.parent is not None
        assert container.parent.span_id == model.get_span_context().span_id
        assert _children(spans, container) == ["Log", "Log"]
        assert container.end_time == model_run.start_time
        assert container.status.status_code == StatusCode.OK

    async def test_output_checks_get_their_container_inside_the_model_span(
        self, graph: _Graph
    ) -> None:
        pii = _pii()

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            graph.node("model") as model,
        ):
            await model_hook(pii).awrap_model_call(
                model_request(), self._model_run(graph, model)
            )
        spans = graph.finish()

        [model_span] = _named(spans, "model")
        [model_run] = _named(spans, "Model run")
        [before] = _named(spans, "LLM input guardrail check")
        [after] = _named(spans, "LLM output guardrail check")
        assert sorted(_children(spans, model_span)) == [
            "LLM input guardrail check",
            "LLM output guardrail check",
            "Model run",
        ]
        assert (before.end_time or 0) <= (model_run.start_time or 0)
        assert (after.start_time or 0) >= (model_run.end_time or 0)
        assert after.end_time == model_span.end_time
        assert _children(spans, after) == ["Log"]

    async def test_a_new_stage_gets_its_own_container(self, graph: _Graph) -> None:
        pii = _pii(scopes=[GuardrailScope.AGENT, GuardrailScope.LLM])
        agent_hook = _hook(pii, "_before_agent")

        with patch.object(pii, "_evaluate_guardrail", return_value=_FAILED):
            with graph.node(f"{agent_hook.name}.before_agent"):
                await agent_hook.abefore_agent(_STATE, MagicMock())
            with graph.node("model") as model:
                await model_hook(pii).awrap_model_call(
                    model_request(), self._model_run(graph, model)
                )
        spans = graph.finish()

        assert len(_named(spans, "Agent input guardrail check")) == 1
        assert len(_named(spans, "LLM input guardrail check")) == 1

    async def test_a_check_that_stops_the_run_marks_the_container_as_failed(
        self, graph: _Graph
    ) -> None:
        # Only Log acts in the model node; a policy block can still stop it there.
        pii = _pii()
        hook = model_hook(pii)
        request = model_request()
        blocked = AgentRuntimeError(
            code=AgentRuntimeErrorCode.UNEXPECTED_ERROR,
            title="Blocked by policy",
            detail="blocked",
        )

        with (
            patch.object(pii, "_evaluate_guardrail", side_effect=blocked),
            graph.node("model") as model,
        ):
            run = self._model_run(graph, model)
            with pytest.raises(AgentRuntimeError):
                await hook.awrap_model_call(request, run)
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        assert container.status.status_code == StatusCode.ERROR
        assert _named(spans, "Model run") == []

    async def test_an_input_check_before_the_model_moves_inside_the_model_span(
        self, graph: _Graph
    ) -> None:
        # Any action but Log is checked in the hidden node before the model.
        pii = _pii(stage=GuardrailExecutionStage.PRE, action=BlockAction())
        hook = model_hook(pii)

        with patch.object(pii, "_evaluate_guardrail", return_value=_PASSED):
            with graph.node(f"{hook.name}.before_model"):
                await hook.abefore_model(_STATE, MagicMock())
            with graph.node("model") as model:
                await hook.awrap_model_call(
                    model_request(), self._model_run(graph, model)
                )
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        [model_run] = _named(spans, "Model run")
        assert container.parent is not None
        assert container.parent.span_id == model.get_span_context().span_id
        assert container.end_time == model_run.start_time
        assert container.status.status_code == StatusCode.OK
        assert _grouping._state.containers == {}

    async def test_an_input_container_before_the_model_uploads_only_when_it_ends(
        self, graph: _Graph
    ) -> None:
        # Its parent changes when the model starts: a live upload at its start
        # would show it beside the node.
        uploaded_at_start: list[str] = []

        class LiveUpload(SpanProcessor):
            def on_start(self, span: Any, parent_context: Any = None) -> None:
                if is_exported(span):
                    uploaded_at_start.append(span.name)

        graph.exporter.provider.add_span_processor(LiveUpload())  # type: ignore[attr-defined]
        pii = _pii(stage=GuardrailExecutionStage.PRE, action=BlockAction())
        hook = model_hook(pii)

        with patch.object(pii, "_evaluate_guardrail", return_value=_PASSED):
            with graph.node(f"{hook.name}.before_model"):
                await hook.abefore_model(_STATE, MagicMock())
            with graph.node("model") as model:
                await hook.awrap_model_call(
                    model_request(), self._model_run(graph, model)
                )
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        assert uploaded_at_start == ["model", "Model run"]
        assert is_exported(container)

    async def test_input_checks_before_and_inside_the_model_share_a_container(
        self, graph: _Graph
    ) -> None:
        blocking = _pii(
            name="Blocking PII",
            stage=GuardrailExecutionStage.PRE,
            action=BlockAction(),
        )
        logging_pii = _pii(stage=GuardrailExecutionStage.PRE)
        before, inside = model_hook(blocking), model_hook(logging_pii)

        with (
            patch.object(blocking, "_evaluate_guardrail", return_value=_PASSED),
            patch.object(logging_pii, "_evaluate_guardrail", return_value=_FAILED),
        ):
            with graph.node(f"{before.name}.before_model"):
                await before.abefore_model(_STATE, MagicMock())
            with graph.node("model") as model:
                await inside.awrap_model_call(
                    model_request(), self._model_run(graph, model)
                )
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        assert container.parent is not None
        assert container.parent.span_id == model.get_span_context().span_id
        assert _children(spans, container) == ["Log"]

    async def test_another_hook_before_the_model_keeps_the_input_container_open(
        self, graph: _Graph
    ) -> None:
        pii = _pii(stage=GuardrailExecutionStage.PRE, action=BlockAction())
        hook = model_hook(pii)

        with patch.object(pii, "_evaluate_guardrail", return_value=_PASSED):
            with graph.node(f"{hook.name}.before_model"):
                await hook.abefore_model(_STATE, MagicMock())
            with graph.node("SummarizationMiddleware.before_model"):
                pass
            with graph.node("model") as model:
                model_start = model.start_time  # type: ignore[attr-defined]
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        assert container.parent is not None
        assert container.parent.span_id == model.get_span_context().span_id
        assert (container.end_time or 0) >= model_start

    async def test_a_blocked_input_stays_beside_its_node(self, graph: _Graph) -> None:
        # The model never runs, so there is no model span to move into.
        pii = _pii(stage=GuardrailExecutionStage.PRE, action=BlockAction())
        hook = model_hook(pii)

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            pytest.raises(AgentRuntimeError),
            graph.node(f"{hook.name}.before_model"),
        ):
            await hook.abefore_model(_STATE, MagicMock())
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        assert container.parent is not None
        assert container.parent.span_id == graph.span.get_span_context().span_id
        assert container.status.status_code == StatusCode.ERROR
        assert _children(spans, container) == ["Block"]

    async def test_a_node_that_is_not_the_model_ends_the_input_container_beside_it(
        self, graph: _Graph
    ) -> None:
        pii = _pii(stage=GuardrailExecutionStage.PRE, action=BlockAction())
        hook = model_hook(pii)

        with patch.object(pii, "_evaluate_guardrail", return_value=_PASSED):
            with graph.node(f"{hook.name}.before_model"):
                await hook.abefore_model(_STATE, MagicMock())
            with graph.node("tools") as tools:
                tools_start = tools.start_time  # type: ignore[attr-defined]
        spans = graph.finish()

        [container] = _named(spans, "LLM input guardrail check")
        assert container.parent is not None
        assert container.parent.span_id == graph.span.get_span_context().span_id
        assert container.end_time == tools_start


class TestVerbosity:
    """A container is listed at the level of the worst check in it."""

    _UNEVALUATED = _FAILED.model_copy(
        update={"error_type": GuardrailValidationErrorType.PROVIDER_ERROR}
    )
    _NO_ENTITLEMENT = GuardrailValidationResult(
        result=GuardrailValidationResultType.ENTITLEMENTS_MISSING, reason="no"
    )

    @staticmethod
    async def _agent_checks(
        graph: _Graph, *results: Any, action: Any = None
    ) -> list[ReadableSpan]:
        for index, result in enumerate(results):
            pii = _agent_pii(name=f"PII {index}", action=action or LogAction())
            hook = _hook(pii, "_before_agent")
            outcome = (
                {"side_effect": result}
                if isinstance(result, BaseException)
                else {"return_value": result}
            )
            with (
                patch.object(pii, "_evaluate_guardrail", **outcome),
                graph.node(f"{hook.name}.before_agent"),
            ):
                await hook.abefore_agent(_STATE, MagicMock())
        return graph.finish()

    async def test_passed_checks_keep_the_container_at_trace(
        self, graph: _Graph
    ) -> None:
        spans = await self._agent_checks(graph, _PASSED, _PASSED)

        [container] = _named(spans, "Agent input guardrail check")
        assert _level(container) == "Trace"

    async def test_a_violation_lists_the_container_and_its_action_at_warning(
        self, graph: _Graph
    ) -> None:
        spans = await self._agent_checks(graph, _FAILED, _PASSED)

        [container] = _named(spans, "Agent input guardrail check")
        [log] = _named(spans, "Log")
        assert _level(container) == "Warning"
        assert _level(log) == "Warning"

    async def test_a_check_that_could_not_evaluate_lists_them_at_error(
        self, graph: _Graph
    ) -> None:
        spans = await self._agent_checks(graph, self._UNEVALUATED, _FAILED)

        [container] = _named(spans, "Agent input guardrail check")
        first, second = _named(spans, "Log")
        assert _level(container) == "Error"
        assert [_level(first), _level(second)] == ["Error", "Warning"]

    async def test_a_block_lists_the_container_at_warning(self, graph: _Graph) -> None:
        with pytest.raises(AgentRuntimeError):
            await self._agent_checks(graph, _FAILED, action=BlockAction())
        spans = graph.finish()

        [container] = _named(spans, "Agent input guardrail check")
        [block] = _named(spans, "Block")
        assert container.status.status_code == StatusCode.ERROR
        assert _level(container) == "Warning"
        assert _level(block) == "Warning"

    @pytest.mark.parametrize(
        "outcome",
        [RuntimeError("down"), _NO_ENTITLEMENT],
        ids=["raises", "no-verdict"],
    )
    async def test_a_check_that_stops_the_run_lists_the_container_at_error(
        self, graph: _Graph, outcome: Any
    ) -> None:
        with pytest.raises(Exception):  # noqa: B017
            await self._agent_checks(graph, outcome)
        spans = graph.finish()

        [container] = _named(spans, "Agent input guardrail check")
        assert _level(container) == "Error"

    @pytest.mark.parametrize(
        ("result", "level"),
        [(_FAILED, "Warning"), (_UNEVALUATED, "Error")],
        ids=["violation", "could-not-evaluate"],
    )
    def test_a_review_is_listed_at_the_level_of_its_check(
        self, graph: _Graph, result: GuardrailValidationResult, level: str
    ) -> None:
        pii = _agent_pii()
        scope, stage = GuardrailScope.AGENT, GuardrailExecutionStage.PRE

        with graph.node("pii_before_agent_action"):
            review = pii._review_of(result, scope, stage, current_span_context(), {})
            review_task_spans.decided(review, GuardrailReviewOutcome(approved=True))
        spans = graph.finish()

        [task] = _named(spans, REVIEW_TASK)
        assert _level(task) == level

    def test_an_output_check_without_a_verdict_fails_its_container(
        self, graph: _Graph
    ) -> None:
        pii = _pii()

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=self._NO_ENTITLEMENT),
            pytest.raises(AgentRuntimeError),
            graph.node("model"),
        ):
            pii._failed_output_check(AIMessage("mail a@b.com"), None)
        spans = graph.finish()

        [container] = _named(spans, "LLM output guardrail check")
        assert container.status.status_code == StatusCode.ERROR
        assert _level(container) == "Error"

    def test_a_container_that_ended_during_its_check_keeps_its_level(
        self, graph: _Graph, caplog: pytest.LogCaptureFixture
    ) -> None:
        _pii()
        with caplog.at_level("WARNING"), graph.node("tools") as tools:
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
                with graph.node("get_weather", parent=tools):
                    pass
                raise_container_verbosity(_FAILED)
        spans = graph.finish()

        [container] = _named(spans, "Tool input guardrail check")
        assert _level(container) == "Trace"
        assert not [r for r in caplog.records if "ended span" in r.getMessage()]

    async def test_llm_checks_list_their_containers_at_warning(
        self, graph: _Graph
    ) -> None:
        pii = _pii()

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            graph.node("model") as model,
        ):
            await model_hook(pii).awrap_model_call(
                model_request(), TestModel._model_run(graph, model)
            )
        spans = graph.finish()

        [before] = _named(spans, "LLM input guardrail check")
        [after] = _named(spans, "LLM output guardrail check")
        assert [_level(before), _level(after)] == ["Warning", "Warning"]

    async def test_a_rule_lists_its_evaluation_and_container_by_its_result(
        self, graph: _Graph
    ) -> None:
        rule = _rule(GuardrailExecutionStage.PRE)
        [wrapper] = list(rule)

        async def run(request: ToolCallRequest) -> ToolMessage:
            return ToolMessage(content="sunny", tool_call_id="tc1")

        with graph.node("tools"):
            await wrapper.awrap_tool_call(_tool_request(), run)
        spans = graph.finish()

        [container] = _named(spans, "Tool input guardrail check")
        [evaluation] = _named(spans, "Rule")
        assert [_level(container), _level(evaluation)] == ["Warning", "Warning"]


class TestTools:
    async def _call_tool(
        self, graph: _Graph, stage: GuardrailExecutionStage
    ) -> list[ReadableSpan]:
        [wrapper] = list(_rule(stage))
        with graph.node("tools") as tools:

            async def run_tool(request: ToolCallRequest) -> ToolMessage:
                with graph.node("get_weather", parent=tools):
                    return ToolMessage(content="sunny", tool_call_id="tc1")

            await wrapper.awrap_tool_call(_tool_request(), run_tool)
        return graph.finish()

    async def test_input_checks_close_when_the_tool_starts(self, graph: _Graph) -> None:
        spans = await self._call_tool(graph, GuardrailExecutionStage.PRE)

        [container] = _named(spans, "Tool input guardrail check")
        [tools] = _named(spans, "tools")
        [tool_span] = _named(spans, "get_weather")
        assert container.parent is not None
        assert container.parent.span_id == tools.context.span_id
        assert _children(spans, container) == ["Rule", "Log"]
        assert container.end_time == tool_span.start_time

    async def test_output_checks_close_when_the_tools_node_ends(
        self, graph: _Graph
    ) -> None:
        spans = await self._call_tool(graph, GuardrailExecutionStage.POST)

        [container] = _named(spans, "Tool output guardrail check")
        [tools] = _named(spans, "tools")
        [tool_span] = _named(spans, "get_weather")
        assert container.start_time is not None
        assert tool_span.end_time is not None
        assert container.start_time >= tool_span.end_time
        assert container.end_time == tools.end_time

    def test_a_container_closed_during_a_check_stays_closed(
        self, graph: _Graph
    ) -> None:
        _pii()
        with graph.node("tools") as tools:
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
                with graph.node("get_weather", parent=tools):  # closes it
                    pass
        spans = graph.finish()

        [container] = _named(spans, "Tool input guardrail check")
        [tool_span] = _named(spans, "get_weather")
        assert container.end_time == tool_span.start_time
        assert _grouping._state.containers == {}

    async def test_input_checks_close_when_the_output_stage_starts(
        self, graph: _Graph
    ) -> None:
        [pre] = list(_rule(GuardrailExecutionStage.PRE))
        [post] = list(_rule(GuardrailExecutionStage.POST))
        with graph.node("tools"):

            async def answer_without_the_tool(request: ToolCallRequest) -> ToolMessage:
                return ToolMessage(content="cached", tool_call_id="tc1")

            async def inner(request: ToolCallRequest) -> ToolMessage:
                return await post.awrap_tool_call(request, answer_without_the_tool)

            await pre.awrap_tool_call(_tool_request(), inner)
        spans = graph.finish()

        [pre_container] = _named(spans, "Tool input guardrail check")
        [post_container] = _named(spans, "Tool output guardrail check")
        assert pre_container.end_time is not None
        assert post_container.start_time is not None
        assert pre_container.end_time <= post_container.start_time

    async def test_a_failed_new_stage_keeps_the_previous_container_closable(
        self, graph: _Graph
    ) -> None:
        _pii()  # a guardrail in use turns grouping on
        with graph.node("tools") as tools:
            graph.current = tools
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
                pass
            with (
                patch.object(_grouping, "new_span", side_effect=RuntimeError),
                guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.POST),
            ):
                pass
        spans = graph.finish()

        [container] = _named(spans, "Tool input guardrail check")
        assert container.end_time == _named(spans, "tools")[0].end_time
        assert _grouping._state.containers == {}


class TestEnabling:
    async def test_nothing_is_grouped_without_a_closer(
        self, exporter: InMemorySpanExporter
    ) -> None:
        node = exporter.provider.get_tracer(_OPENINFERENCE).start_span("node")  # type: ignore[attr-defined]
        enable_guardrail_grouping(None, lambda: node)

        with guardrail_stage(GuardrailScope.LLM, GuardrailExecutionStage.PRE):
            pass
        node.end()

        assert _grouping._state.containers == {}
        assert not _grouping._state.enabled

    async def test_nothing_is_grouped_under_an_invalid_node_span(
        self, exporter: InMemorySpanExporter
    ) -> None:
        enable_guardrail_grouping(exporter.provider, lambda: trace.INVALID_SPAN)  # type: ignore[attr-defined]
        _pii()  # a guardrail in use turns grouping on

        with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
            pass

        assert _grouping._state.enabled
        assert _grouping._state.containers == {}

    def test_the_closer_is_added_once_per_trace_manager(
        self, exporter: InMemorySpanExporter
    ) -> None:
        manager = MagicMock()
        enable_guardrail_grouping(manager, lambda: None)
        _pii()
        enable_guardrail_grouping(manager, lambda: None)
        _pii()

        manager.add_span_processor.assert_called_once()

    def test_the_closer_comes_back_after_its_trace_manager_shuts_down(
        self, exporter: InMemorySpanExporter
    ) -> None:
        manager = MagicMock()
        enable_guardrail_grouping(manager, lambda: None)
        _pii()
        [closer] = [call.args[0] for call in manager.add_span_processor.call_args_list]

        closer.shutdown()  # what UiPathTraceManager.shutdown() does
        assert not _grouping._state.enabled
        enable_guardrail_grouping(manager, lambda: None)

        assert manager.add_span_processor.call_count == 2
        assert _grouping._state.enabled

    def test_a_shut_down_trace_manager_is_not_reused(
        self, exporter: InMemorySpanExporter
    ) -> None:
        manager = MagicMock()
        enable_guardrail_grouping(manager, lambda: None)
        _pii()
        [closer] = [call.args[0] for call in manager.add_span_processor.call_args_list]

        closer.shutdown()
        _pii()  # a middleware built before the next runtime factory

        manager.add_span_processor.assert_called_once()
        assert not _grouping._state.enabled

    async def test_nothing_is_grouped_under_a_sampled_out_node(
        self, exporter: InMemorySpanExporter
    ) -> None:
        node = NonRecordingSpan(
            SpanContext(
                trace_id=1, span_id=2, is_remote=False, trace_flags=TraceFlags(0)
            )
        )
        enable_guardrail_grouping(exporter.provider, lambda: node)  # type: ignore[attr-defined]
        _pii()

        with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
            pass

        assert _grouping._state.enabled
        assert _grouping._state.containers == {}

    def test_nothing_is_grouped_under_a_sampled_out_parent(
        self, exporter: InMemorySpanExporter
    ) -> None:
        # A sampler that keeps the node although its parent was dropped.
        provider = TracerProvider(sampler=ALWAYS_ON)
        parent = NonRecordingSpan(
            SpanContext(
                trace_id=1, span_id=2, is_remote=False, trace_flags=TraceFlags(0)
            )
        )
        node = provider.get_tracer(_OPENINFERENCE).start_span(
            "pii_detection_before_agent", context=trace.set_span_in_context(parent)
        )
        enable_guardrail_grouping(exporter.provider, lambda: node)  # type: ignore[attr-defined]
        _agent_pii()

        with guardrail_stage(GuardrailScope.AGENT, GuardrailExecutionStage.PRE):
            pass

        assert node.is_recording()
        assert _grouping._state.containers == {}
        node.end()
        provider.shutdown()

    def test_the_closer_skips_the_lock_with_nothing_open(
        self, graph: _Graph, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lock = MagicMock()
        monkeypatch.setattr(_grouping._state, "lock", lock)
        closer = _grouping.GuardrailStageCloser()

        with graph.node("model") as span:
            closer.on_start(span)  # type: ignore[arg-type]
        closer.on_end(span)  # type: ignore[arg-type]

        lock.__enter__.assert_not_called()

    def test_starting_a_container_does_not_deadlock(
        self, exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A container starts under the lock, and with another container open
        # the closer's on_start takes it again. Its own provider, so a deadlock
        # fails the test instead of hanging the fixture's shutdown.
        provider = TracerProvider()
        monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
        tracer = provider.get_tracer(_OPENINFERENCE)
        other_tools, tools = tracer.start_span("tools"), tracer.start_span("tools")
        current = [other_tools]
        enable_guardrail_grouping(provider, lambda: current[0])
        _pii()
        with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
            pass  # stays open under other_tools
        current[0] = tools

        def check() -> None:
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
                pass

        worker = threading.Thread(target=check, daemon=True)
        worker.start()
        worker.join(timeout=5)

        assert not worker.is_alive()
        assert len(_grouping._state.containers) == 2
        tools.end()
        other_tools.end()
        provider.shutdown()

    def test_a_new_stage_ends_the_previous_one_without_the_closer(
        self, graph: _Graph, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Containers from a provider the closer isn't attached to, so it never
        # sees their start (as when another manager's shutdown detached it).
        hidden = TracerProvider()
        finished = InMemorySpanExporter()
        hidden.add_span_processor(SimpleSpanProcessor(finished))
        monkeypatch.setattr(trace, "get_tracer", hidden.get_tracer)
        _pii()

        with graph.node("tools"):
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
                pass
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.POST):
                pass

            ended = [s.name for s in finished.get_finished_spans()]
            assert ended == ["Tool input guardrail check"]
        graph.finish()
        hidden.shutdown()

    def test_tool_only_guardrails_turn_grouping_on(
        self, exporter: InMemorySpanExporter
    ) -> None:
        manager = MagicMock()
        enable_guardrail_grouping(manager, lambda: None)
        _rule(GuardrailExecutionStage.PRE)

        manager.add_span_processor.assert_called_once()
        assert _grouping._state.enabled

    def test_grouping_stays_off_without_guardrail_middlewares(
        self, exporter: InMemorySpanExporter
    ) -> None:
        manager = MagicMock()
        enable_guardrail_grouping(manager, lambda: None)

        manager.add_span_processor.assert_not_called()
        assert not _grouping._state.enabled

    async def test_only_guardrail_node_spans_are_hidden(self, graph: _Graph) -> None:
        pii = _agent_pii()
        hook = _hook(pii, "_before_agent")
        node_name = f"{hook.name}.before_agent"
        user_span = trace.get_tracer("my_app").start_span(node_name)
        user_span.end()

        with (
            patch.object(pii, "_evaluate_guardrail", return_value=_FAILED),
            graph.node(node_name),
        ):
            await hook.abefore_agent(_STATE, MagicMock())
        spans = graph.finish()

        hidden = [s for s in spans if not is_exported(s)]
        assert [s.instrumentation_scope.name for s in hidden] == [_OPENINFERENCE]  # type: ignore[union-attr]
        assert is_exported(_named(spans, "Agent input guardrail check")[0])

    def test_a_node_that_cannot_be_grouped_stays_visible(self, graph: _Graph) -> None:
        hook = _hook(_agent_pii(), "_before_agent")
        node_name = f"{hook.name}.before_agent"
        # A sampler that keeps the nodes although one's parent was dropped.
        provider = TracerProvider(sampler=ALWAYS_ON)
        tracer = provider.get_tracer(_OPENINFERENCE)
        unsampled = NonRecordingSpan(
            SpanContext(
                trace_id=1, span_id=2, is_remote=False, trace_flags=TraceFlags(0)
            )
        )
        under_unsampled = tracer.start_span(
            node_name, context=trace.set_span_in_context(unsampled)
        )
        without_parent = tracer.start_span(node_name)

        assert is_exported(under_unsampled)  # type: ignore[arg-type]
        assert is_exported(without_parent)  # type: ignore[arg-type]
        under_unsampled.end()
        without_parent.end()
        provider.shutdown()


class _ToolCallingModel(GenericFakeChatModel):
    def bind_tools(self, *args: Any, **kwargs: Any) -> "_ToolCallingModel":
        return self


@tool
def get_weather(city: str) -> str:
    """Weather for a city."""
    return "sunny"


class TestRealAgent:
    """A real create_agent graph traced by OpenInference."""

    @pytest.fixture
    def instrumented(self, exporter: InMemorySpanExporter) -> Iterator[None]:
        provider = exporter.provider  # type: ignore[attr-defined]
        instrumentor = LangChainInstrumentor()
        # Instrumentation is global: re-instrument on this provider, then restore.
        was_instrumented = instrumentor.is_instrumented_by_opentelemetry
        if was_instrumented:
            instrumentor.uninstrument()
        instrumentor.instrument(tracer_provider=provider)
        enable_guardrail_grouping(provider, get_current_span)
        UiPathSpanUtils.register_current_span_ancestors_provider(get_ancestor_spans)
        yield
        instrumentor.uninstrument()
        if was_instrumented:
            instrumentor.instrument()

    def _agent(self, parallel_calls: int) -> Any:
        calls = [
            {"id": f"t{i}", "name": "get_weather", "args": {"city": "London"}}
            for i in range(parallel_calls)
        ]
        model = _ToolCallingModel(
            messages=iter([AIMessage(content="", tool_calls=calls), AIMessage("ok")])
        )
        guardrails = [
            *_pii(
                scopes=[GuardrailScope.LLM, GuardrailScope.TOOL], tools=[get_weather]
            ),
            *UiPathPromptInjectionMiddleware(action=LogAction()),
            *_rule(GuardrailExecutionStage.PRE_AND_POST),
        ]
        return create_agent(model, tools=[get_weather], middleware=guardrails)

    @staticmethod
    def _assert_well_formed(spans: list[ReadableSpan]) -> None:
        by_id = {s.context.span_id: s for s in spans}
        exported = [s for s in spans if is_exported(s)]
        orphans = [
            s.name
            for s in exported
            if s.parent
            and s.parent.span_id in by_id
            and not is_exported(by_id[s.parent.span_id])
        ]
        assert orphans == []
        assert _grouping._state.containers == {}

    async def test_parallel_tool_calls_group_per_tools_span(
        self, exporter: InMemorySpanExporter, instrumented: None
    ) -> None:
        with patch.object(
            _base.BuiltInGuardrailMiddlewareMixin,
            "_evaluate_guardrail",
            return_value=_FAILED,
        ):
            await self._agent(parallel_calls=2).ainvoke(
                {"messages": [HumanMessage("a@b.com weather")]}
            )
        spans = list(exporter.get_finished_spans())

        self._assert_well_formed(spans)
        assert len(_named(spans, "LLM input guardrail check")) == 2
        assert len(_named(spans, "LLM output guardrail check")) == 2
        assert len(_named(spans, "Tool input guardrail check")) == 2
        assert len(_named(spans, "Tool output guardrail check")) == 2
        for container in _named(spans, "LLM input guardrail check"):
            assert _children(spans, container) == ["Log", "Log"]

    async def test_overlapping_checks_on_parallel_tool_calls_stay_in_their_container(
        self, exporter: InMemorySpanExporter, instrumented: None
    ) -> None:
        def slow_check(*args: Any, **kwargs: Any) -> GuardrailValidationResult:
            time.sleep(0.05)  # long enough for the calls' checks to overlap
            return _FAILED

        with patch.object(
            _base.BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", slow_check
        ):
            await self._agent(parallel_calls=3).ainvoke(
                {"messages": [HumanMessage("a@b.com weather")]}
            )
        spans = list(exporter.get_finished_spans())

        # Each tool call runs in its own tools span, so each has its own container,
        # and every check ends inside it.
        containers = _named(spans, "Tool input guardrail check")
        assert len(containers) == 3
        assert len({c.parent.span_id for c in containers if c.parent}) == 3
        for container in containers:
            children = [
                s
                for s in spans
                if s.parent and s.parent.span_id == container.context.span_id
            ]
            assert children
            assert all(
                c.end_time is not None
                and container.end_time is not None
                and c.end_time <= container.end_time
                for c in children
            )

    async def test_llm_checks_group_inside_the_model_span(
        self, exporter: InMemorySpanExporter, instrumented: None
    ) -> None:
        with patch.object(
            _base.BuiltInGuardrailMiddlewareMixin,
            "_evaluate_guardrail",
            return_value=_FAILED,
        ):
            await self._agent(parallel_calls=1).ainvoke(
                {"messages": [HumanMessage("a@b.com weather")]}
            )
        spans = list(exporter.get_finished_spans())
        by_id = {s.context.span_id: s for s in spans}

        self._assert_well_formed(spans)
        containers = [
            *_named(spans, "LLM input guardrail check"),
            *_named(spans, "LLM output guardrail check"),
        ]
        assert len(containers) == 4
        for container in containers:
            assert container.parent is not None
            assert by_id[container.parent.span_id].name == "model"
        # Input checks end before the model runs, output checks start after it.
        # A container never ends before its last check, so on a coarse clock
        # (Windows) it can end a tick after the model run starts: allow 1 ms.
        tick = 1_000_000
        for model in _named(spans, "model"):
            children = [
                s
                for s in spans
                if s.parent and s.parent.span_id == model.context.span_id
            ]
            llm_run = next(s for s in children if s.name == "_ToolCallingModel")
            [before] = [s for s in children if s.name == "LLM input guardrail check"]
            assert (before.end_time or 0) <= (llm_run.start_time or 0) + tick
            for after in (
                s for s in children if s.name == "LLM output guardrail check"
            ):
                assert (after.start_time or 0) >= (llm_run.end_time or 0) - tick
                assert (before.end_time or 0) <= (after.start_time or 0)

    async def test_input_checks_that_can_block_group_inside_the_model_span(
        self, exporter: InMemorySpanExporter, instrumented: None
    ) -> None:
        model = _ToolCallingModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "t0",
                                "name": "get_weather",
                                "args": {"city": "Rome"},
                            }
                        ],
                    ),
                    AIMessage("ok"),
                ]
            )
        )
        agent = create_agent(
            model,
            tools=[get_weather],
            middleware=[*_pii(stage=GuardrailExecutionStage.PRE, action=BlockAction())],
        )
        with patch.object(
            _base.BuiltInGuardrailMiddlewareMixin,
            "_evaluate_guardrail",
            return_value=_PASSED,
        ):
            await agent.ainvoke({"messages": [HumanMessage("a@b.com weather")]})
        spans = list(exporter.get_finished_spans())
        by_id = {s.context.span_id: s for s in spans}

        self._assert_well_formed(spans)
        parents = [
            by_id[c.parent.span_id]
            for c in _named(spans, "LLM input guardrail check")
            if c.parent is not None
        ]
        # One container per model call, each inside that call's span.
        assert [p.name for p in parents] == ["model", "model"]
        assert len({p.context.span_id for p in parents}) == 2

    async def test_concurrent_runs_keep_their_own_containers(
        self, exporter: InMemorySpanExporter, instrumented: None
    ) -> None:
        with patch.object(
            _base.BuiltInGuardrailMiddlewareMixin,
            "_evaluate_guardrail",
            return_value=_FAILED,
        ):
            await asyncio.gather(
                self._agent(parallel_calls=1).ainvoke(
                    {"messages": [HumanMessage("a@b.com")]}
                ),
                self._agent(parallel_calls=1).ainvoke(
                    {"messages": [HumanMessage("a@b.com")]}
                ),
            )
        spans = list(exporter.get_finished_spans())

        self._assert_well_formed(spans)
        containers = _named(spans, "LLM input guardrail check")
        assert len(containers) == 4
        assert all(_children(spans, c) for c in containers)

    async def test_two_output_escalations_check_inside_the_model_span(
        self, exporter: InMemorySpanExporter, instrumented: None
    ) -> None:
        escalations = [
            hook
            for name in ("PII", "Second PII")
            for hook in _pii(
                name=name,
                stage=GuardrailExecutionStage.POST,
                action=EscalateAction(app_name="app", app_folder_path="folder"),
            )
        ]
        agent = create_agent(
            GenericFakeChatModel(messages=iter([AIMessage("a@b.com")])),
            middleware=escalations,
            checkpointer=InMemorySaver(),
        )
        no_platform = MagicMock(tenant_name=None, base_url=None)
        with (
            patch.object(escalate_module, "UiPathConfig", no_platform),
            patch.object(
                _base.BuiltInGuardrailMiddlewareMixin,
                "_evaluate_guardrail",
                return_value=_FAILED,
            ),
        ):
            first = await agent.ainvoke(
                {"messages": [HumanMessage("hi")]},
                {"configurable": {"thread_id": "trace"}},
            )
        assert first["__interrupt__"]
        spans = list(exporter.get_finished_spans())
        by_id = {s.context.span_id: s for s in spans}

        self._assert_well_formed(spans)
        parents = [
            by_id[c.parent.span_id].name
            for c in _named(spans, "LLM output guardrail check")
            if c.parent is not None
        ]
        # An action that pauses has its output checked in a hidden node of its
        # own after the model: both checks share one container beside it. The
        # review's span stays open while it waits.
        assert parents == ["LangGraph"]
        assert not _named(spans, "Escalate")
        assert not _named(spans, REVIEW_TASK)

    @staticmethod
    async def _escalate_then_approve(
        exporter: InMemorySpanExporter,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
    ) -> list[ReadableSpan]:
        guard = list(
            UiPathPIIDetectionMiddleware(
                name="pii",
                scopes=[scope],
                action=EscalateAction(app_name="app", app_folder_path="folder"),
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
                tools=[get_weather] if scope == GuardrailScope.TOOL else None,
                stage=stage,
            )
        )
        model = _ToolCallingModel(
            messages=iter(
                [
                    AIMessage(
                        "",
                        tool_calls=[
                            {
                                "id": "t1",
                                "name": "get_weather",
                                "args": {"city": "a@b.com"},
                            }
                        ],
                    ),
                    AIMessage("ok a@b.com"),
                ]
            )
        )
        agent = create_agent(
            model, tools=[get_weather], middleware=guard, checkpointer=InMemorySaver()
        )
        config: Any = {"configurable": {"thread_id": f"{scope.value}-{stage.value}"}}
        verdicts = iter([_FAILED])

        def first_fails(*args: Any, **kwargs: Any) -> GuardrailValidationResult:
            return next(verdicts, _PASSED)

        with (
            patch.object(
                escalate_module,
                "UiPathConfig",
                MagicMock(tenant_name=None, base_url=None),
            ),
            patch.object(
                _base.BuiltInGuardrailMiddlewareMixin,
                "_evaluate_guardrail",
                first_fails,
            ),
        ):
            first = await agent.ainvoke({"messages": [HumanMessage("a@b.com")]}, config)
            (pending,) = first["__interrupt__"]
            await agent.ainvoke(
                Command(resume={pending.id: Task(action="Approve", data={})}), config
            )

        return list(exporter.get_finished_spans())

    @pytest.mark.parametrize(
        ("scope", "stage", "container"),
        [
            (
                GuardrailScope.AGENT,
                GuardrailExecutionStage.PRE,
                "Agent input guardrail check",
            ),
            (
                GuardrailScope.LLM,
                GuardrailExecutionStage.PRE,
                "LLM input guardrail check",
            ),
            (
                GuardrailScope.LLM,
                GuardrailExecutionStage.POST,
                "LLM output guardrail check",
            ),
            (
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                "Tool input guardrail check",
            ),
            (
                GuardrailScope.TOOL,
                GuardrailExecutionStage.POST,
                "Tool output guardrail check",
            ),
            (
                GuardrailScope.AGENT,
                GuardrailExecutionStage.POST,
                "Agent output guardrail check",
            ),
        ],
        ids=lambda value: getattr(value, "value", None),
    )
    async def test_a_decided_escalation_sits_in_its_checks_container(
        self,
        exporter: InMemorySpanExporter,
        instrumented: None,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        container: str,
    ) -> None:
        # The span is completed once the reviewer decides, in the resumed run,
        # but in the container the check ran in before the pause.
        spans = await self._escalate_then_approve(exporter, scope, stage)

        assert _named(spans, "Escalate") == []
        (escalation,) = _named(spans, REVIEW_TASK)
        # A later model call checks its own input in a container of its own.
        checked_in = min(_named(spans, container), key=lambda s: s.start_time or 0)
        assert escalation.parent is not None
        assert escalation.parent.span_id == checked_in.context.span_id
        assert _level(escalation) == "Warning"
        assert _level(checked_in) == "Warning"
        assert not [s for s in spans if "checkpointed" in s.name]

    @pytest.mark.parametrize(
        ("scope", "stage", "container"),
        [
            (
                GuardrailScope.AGENT,
                GuardrailExecutionStage.PRE,
                "Agent input guardrail check",
            ),
            (
                GuardrailScope.LLM,
                GuardrailExecutionStage.PRE,
                "LLM input guardrail check",
            ),
            (
                GuardrailScope.LLM,
                GuardrailExecutionStage.POST,
                "LLM output guardrail check",
            ),
            (
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                "Tool input guardrail check",
            ),
            (
                GuardrailScope.TOOL,
                GuardrailExecutionStage.POST,
                "Tool output guardrail check",
            ),
            (
                GuardrailScope.AGENT,
                GuardrailExecutionStage.POST,
                "Agent output guardrail check",
            ),
        ],
        ids=lambda value: getattr(value, "value", None),
    )
    async def test_a_review_waits_in_its_checks_container(
        self,
        exporter: InMemorySpanExporter,
        instrumented: None,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        container: str,
    ) -> None:
        with tracking_reviews() as reviews:
            spans = await self._escalate_then_approve(exporter, scope, stage)

        checked_in = min(_named(spans, container), key=lambda s: s.start_time or 0)
        (review,) = reviews.pauses
        assert review.parent is not None
        assert review.parent.span_id == checked_in.context.span_id
        assert [outcome.approved for _, outcome in reviews.decisions] == [True]
        assert _named(spans, "Escalate") == []
        assert _named(spans, REVIEW_TASK) == []

    async def test_an_escalation_resumed_under_a_deeper_span_stays_in_its_container(
        self, exporter: InMemorySpanExporter, instrumented: None
    ) -> None:
        # A runtime can resume the graph under its own root, below a restored
        # span (the evaluation runtime does), so a deeper span is current.
        guard = list(
            UiPathPIIDetectionMiddleware(
                name="pii",
                scopes=[GuardrailScope.AGENT],
                action=EscalateAction(app_name="app", app_folder_path="folder"),
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            )
        )
        agent = create_agent(
            _ToolCallingModel(messages=iter([AIMessage("ok")])),
            middleware=guard,
            checkpointer=InMemorySaver(),
        )
        config: Any = {"configurable": {"thread_id": "deeper"}}
        tracer = exporter.provider.get_tracer("runtime")  # type: ignore[attr-defined]
        restored = NonRecordingSpan(
            SpanContext(
                trace_id=0x1,
                span_id=0x2,
                is_remote=True,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
        )
        verdicts = iter([_FAILED])

        async def run(payload: Any) -> Any:
            with (
                trace.use_span(restored, end_on_exit=False),
                tracer.start_as_current_span("root"),
            ):
                return await agent.ainvoke(payload, config)

        with (
            patch.object(
                escalate_module,
                "UiPathConfig",
                MagicMock(tenant_name=None, base_url=None),
            ),
            patch.object(
                _base.BuiltInGuardrailMiddlewareMixin,
                "_evaluate_guardrail",
                lambda *args, **kwargs: next(verdicts, _PASSED),
            ),
        ):
            first = await run({"messages": [HumanMessage("a@b.com")]})
            (pending,) = first["__interrupt__"]
            await run(Command(resume={pending.id: Task(action="Approve", data={})}))

        spans = list(exporter.get_finished_spans())
        (escalation,) = _named(spans, REVIEW_TASK)
        checked_in = min(
            _named(spans, "Agent input guardrail check"),
            key=lambda s: s.start_time or 0,
        )
        assert escalation.parent is not None
        assert escalation.parent.span_id == checked_in.context.span_id


class TestCheckedContainer:
    """An action that runs after a pause writes its review where its check ran."""

    _AGENT_PRE = (GuardrailScope.AGENT, GuardrailExecutionStage.PRE)

    @pytest.fixture(autouse=True)
    def _grouping_on(self, graph: _Graph) -> None:
        _grouping.guardrails_in_use()

    def _check(self, graph: _Graph) -> dict[str, str] | None:
        with graph.node("pii_before_agent"), guardrail_stage(*self._AGENT_PRE):
            return checking_container()

    def _act(self, graph: _Graph, saved: Any) -> None:
        with (
            graph.node("pii_before_agent_action"),
            in_checked_container(saved),
            guardrail_stage(*self._AGENT_PRE),
        ):
            context = checked_container_context() or current_span_context()
            parent = trace.get_current_span(context).get_span_context()
            review = GuardrailReview("pii", *self._AGENT_PRE, None, parent)
            review_task_spans.decided(review, GuardrailReviewOutcome(approved=True))

    def test_an_action_records_in_the_saved_container_and_opens_none(
        self, graph: _Graph
    ) -> None:
        saved = self._check(graph)
        self._act(graph, saved)
        spans = graph.finish()

        (container,) = _named(spans, "Agent input guardrail check")
        (escalation,) = _named(spans, REVIEW_TASK)
        assert saved == {
            "trace_id": format(container.context.trace_id, "032x"),
            "span_id": format(container.context.span_id, "016x"),
        }
        assert escalation.parent is not None
        assert escalation.parent.span_id == container.context.span_id

    @pytest.mark.parametrize(
        "saved",
        [None, {}, {"trace_id": "zz", "span_id": "01"}, {"trace_id": "0" * 32}],
        ids=["none", "empty", "not-hex", "no-span"],
    )
    def test_an_action_without_a_usable_saved_container_opens_its_own(
        self, graph: _Graph, saved: Any
    ) -> None:
        self._check(graph)
        self._act(graph, saved)
        spans = graph.finish()

        first, second = sorted(
            _named(spans, "Agent input guardrail check"),
            key=lambda s: s.start_time or 0,
        )
        (escalation,) = _named(spans, REVIEW_TASK)
        assert escalation.parent is not None
        assert escalation.parent.span_id == second.context.span_id

    def test_a_check_outside_a_container_saves_none(self, graph: _Graph) -> None:
        with graph.node("plain"):
            assert checking_container() is None


class TestParentResolver:
    @pytest.fixture(autouse=True)
    def _no_resolver(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_grouping, "_parent_resolver", None)

    async def test_the_container_goes_under_the_resolved_span(
        self, graph: _Graph
    ) -> None:
        _pii()
        call = graph._tracer.start_span(
            "Tool call", context=trace.set_span_in_context(graph.span)
        )
        seen: list[Any] = []

        def resolve(*args: Any) -> Span:
            seen.append(args)
            return call

        register_guardrail_parent_resolver(resolve)
        with graph.node("tools"):
            with guardrail_stage(
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                component="lookup",
                call_id="call-1",
            ):
                pass
            close_guardrail_container_under(call)
        call.end()
        spans = graph.finish()

        [container] = _named(spans, "Tool input guardrail check")
        assert container.parent is not None
        assert container.parent.span_id == call.get_span_context().span_id
        assert seen == [
            (GuardrailScope.TOOL, GuardrailExecutionStage.PRE, "lookup", "call-1")
        ]
        assert _grouping._state.containers == {}

    async def test_a_held_container_stays_open_until_its_runtime_ends_it(
        self, graph: _Graph
    ) -> None:
        _pii()
        call = graph._tracer.start_span(
            "Tool call", context=trace.set_span_in_context(graph.span)
        )
        register_guardrail_parent_resolver(lambda *_: call)
        with graph.node("tools"):
            with guardrail_stage(
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                component="lookup",
                call_id="call-1",
            ):
                pass
        open_container = guardrail_container_under(call)

        held = hold_guardrail_container_under(call)
        call.end()
        _grouping._state.closer.shutdown()  # type: ignore[union-attr]

        assert held is not None and held is open_container
        assert held.is_recording()
        assert guardrail_container_under(call) is None
        assert hold_guardrail_container_under(call) is None
        held.end()
        [container] = _named(graph.finish(), "Tool input guardrail check")
        assert container.end_time == held.end_time  # type: ignore[attr-defined]

    async def test_last_check_end_under_a_tool_call(self, graph: _Graph) -> None:
        _pii()
        call = graph._tracer.start_span(
            "Tool call", context=trace.set_span_in_context(graph.span)
        )
        register_guardrail_parent_resolver(lambda *_: call)

        def check() -> Any:
            return guardrail_stage(
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                component="lookup",
                call_id="call-1",
            )

        assert last_guardrail_check_end_under(call) is None
        with graph.node("tools"):
            with check():
                assert last_guardrail_check_end_under(call) is None
            first = last_guardrail_check_end_under(call)
            between = time.time_ns()
            with check():
                pass
            second = last_guardrail_check_end_under(call)
            close_guardrail_container_under(call)
        call.end()
        spans = graph.finish()

        assert len(_named(spans, "Tool input guardrail check")) == 1
        assert first is not None and second is not None
        assert first <= between <= second
        assert last_guardrail_check_end_under(call) is None

    async def test_no_resolved_span_keeps_the_default_place(
        self, graph: _Graph
    ) -> None:
        _pii()
        register_guardrail_parent_resolver(lambda *_: None)
        with graph.node("tools") as node:
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.PRE):
                pass
        spans = graph.finish()

        [container] = _named(spans, "Tool input guardrail check")
        assert container.parent is not None
        assert container.parent.span_id == node.get_span_context().span_id

    async def test_a_container_under_an_ended_call_waits_for_the_next_step(
        self, graph: _Graph
    ) -> None:
        _pii()
        call = graph._tracer.start_span(
            "Tool call", context=trace.set_span_in_context(graph.span)
        )
        call.end()
        register_guardrail_parent_resolver(lambda *_: call)
        with graph.node("tools"):
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.POST):
                pass

        assert _grouping._state.deferred
        close_deferred_guardrail_containers(graph.span)
        assert _grouping._state.deferred == {}
        spans = graph.finish()

        [container] = _named(spans, "Tool output guardrail check")
        assert container.parent is not None
        assert container.parent.span_id == call.get_span_context().span_id

    async def test_a_waiting_container_ends_with_its_parent(
        self, graph: _Graph
    ) -> None:
        _pii()
        call = graph._tracer.start_span(
            "Tool call", context=trace.set_span_in_context(graph.span)
        )
        call.end()
        register_guardrail_parent_resolver(lambda *_: call)
        with graph.node("tools"):
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.POST):
                pass
        spans = graph.finish()

        assert _named(spans, "Tool output guardrail check")
        assert _grouping._state.deferred == {}

    async def test_a_closed_waiting_container_is_not_ended_again(
        self, graph: _Graph, caplog: pytest.LogCaptureFixture
    ) -> None:
        _pii()
        call = graph._tracer.start_span(
            "Tool call", context=trace.set_span_in_context(graph.span)
        )
        call.end()
        register_guardrail_parent_resolver(lambda *_: call)
        with graph.node("tools"):
            with guardrail_stage(GuardrailScope.TOOL, GuardrailExecutionStage.POST):
                pass
        assert _grouping._state.deferred

        with caplog.at_level("WARNING"):
            close_guardrail_container_under(call)
            close_deferred_guardrail_containers(graph.span)
            spans = graph.finish()

        assert len(_named(spans, "Tool output guardrail check")) == 1
        assert not [r for r in caplog.records if "ended span" in r.getMessage()]
