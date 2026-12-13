"""One guardrail's check and action run from a host's own nodes (``GuardrailStages``).

The check evaluates and saves a failed verdict as plain data; the action, in a
later node, acts on that verdict through the shared dispatch and never
evaluates. Options set by the low-code host make the requests and errors those
of the old low-code guardrail nodes; their defaults change nothing.
"""

import asyncio
import json
import logging
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any, TypedDict, cast

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import Span
from pydantic import TypeAdapter
from uipath.agent.models.agent import AgentCustomGuardrail, AgentGuardrail
from uipath.core.guardrails import (
    DeterministicGuardrail,
    DeterministicGuardrailsService,
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    DetectionScope,
    GuardrailAttachment,
    GuardrailTerminationMode,
)
from uipath.platform.guardrails._guardrails_service import GuardrailsService
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    GuardrailExecutionStage,
    LogAction,
)
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.advanced.guardrails._filter import FilterAction
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.guardrails import guardrail_nodes
from uipath_langchain.agent.guardrails.guardrails_factory import (
    _convert_agent_custom_guardrail_to_deterministic,
)
from uipath_langchain.agent.guardrails.types import (
    ExecutionStage,
    GuardrailEnforcementContext,
)
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState
from uipath_langchain.guardrails import EscalateAction
from uipath_langchain.guardrails._reviews import (
    GuardrailReviewOutcome,
    note_review_outcome,
)
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import (
    UiPathPIIDetectionMiddleware,
    _grouping,
)
from uipath_langchain.guardrails.middlewares._attachments import NO_TEXT_PLACEHOLDER
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.middlewares._grouping import (
    enable_guardrail_grouping,
)
from uipath_langchain.guardrails.middlewares._span_name import SpanType
from uipath_langchain.guardrails.middlewares._stages import (
    Check,
    GuardrailOptions,
    GuardrailStages,
    HostedGuardrail,
)
from uipath_langchain.guardrails.middlewares._verdicts import acting_verdict
from uipath_langchain.guardrails.models import PIIDetectionEntity

from ._reviews import tracking_reviews

_LLM, _TOOL, _AGENT = GuardrailScope.LLM, GuardrailScope.TOOL, GuardrailScope.AGENT
_PRE, _POST = GuardrailExecutionStage.PRE, GuardrailExecutionStage.POST
_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED,
    reason="PII found",
    span_id="00000000-0000-0000-1234-567890abcdef",
)
_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason="clean"
)
_FILE = GuardrailAttachment(
    id="A1B2C3D4-0000-0000-0000-000000000001",
    file_name="cv.pdf",
    mime_type="application/pdf",
)
_LOW_CODE = GuardrailOptions(
    termination_mode=True,
    raw_evaluation_errors=True,
    files_rejection_is_user_error=True,
)
_REQUEST = httpx.Request("POST", "https://cloud.example/guardrails/validate")


def _http_error(status: int) -> EnrichedException:
    response = httpx.Response(status, request=_REQUEST, text="server error")
    return EnrichedException(
        httpx.HTTPStatusError(f"HTTP {status}", request=_REQUEST, response=response)
    )


class _Service:
    """The guardrail service, faked where the SDK's ``evaluate_guardrail`` is called.

    Records each call and the request body the SDK would send for it.
    """

    def __init__(self) -> None:
        self.outcome: Callable[[dict[str, Any]], Any] = lambda options: _PASSED
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.bodies: list[dict[str, Any]] = []

    def evaluate_guardrail(
        self,
        input_data: Any,
        guardrail: BuiltInValidatorGuardrail,
        **options: Any,
    ) -> GuardrailValidationResult:
        self.calls.append((input_data, options))
        self.bodies.append(
            GuardrailsService._build_validate_payload(
                input_data,
                guardrail,
                options.get("attachments"),
                options.get("termination_mode"),
                scope=options.get("scope"),
                execution_stage=options.get("execution_stage"),
                action_type=options.get("action_type"),
            )
        )
        outcome = self.outcome(options)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def returns(self, outcome: Any) -> None:
        self.outcome = lambda options: outcome


@pytest.fixture(autouse=True)
def grouping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_grouping, "_state", _grouping._GroupingState())


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> _Service:
    fake = _Service()
    client = SimpleNamespace(guardrails=fake)
    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_get_uipath", lambda _: client
    )
    monkeypatch.setattr(guardrail_nodes, "UiPath", lambda: client)
    return fake


def _pii(
    action: GuardrailAction,
    scopes: list[GuardrailScope] | None = None,
    detection_scope: DetectionScope | None = None,
) -> UiPathPIIDetectionMiddleware:
    return UiPathPIIDetectionMiddleware(
        scopes=scopes or [_LLM],
        action=action,
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        tools=["lookup"] if scopes and _TOOL in scopes else None,
        name="pii",
        detection_scope=detection_scope,
    )


def _stages(
    action: GuardrailAction,
    options: GuardrailOptions | None = None,
    detection_scope: DetectionScope | None = None,
    scopes: list[GuardrailScope] | None = None,
) -> GuardrailStages:
    guardrail = _pii(action, scopes, detection_scope)._guardrail
    return GuardrailStages(
        HostedGuardrail(
            guardrail,
            action,
            scopes=scopes or [_LLM],
            tool_names=["lookup"],
            detection_scope=detection_scope,
            options=options,
        )
    )


def _lookup_tool() -> StructuredTool:
    def lookup(query: str) -> str:
        return query

    return StructuredTool.from_function(
        func=lookup, name="lookup", description="Look something up."
    )


def _word_rule(source: str, path: str, value: str) -> dict[str, Any]:
    return {
        "$ruleType": "word",
        "fieldSelector": {
            "$selectorType": "specific",
            "fields": [{"path": path, "source": source}],
        },
        "operator": "contains",
        "value": value,
    }


def _rules(*rules: dict[str, Any]) -> DeterministicGuardrail:
    adapter: TypeAdapter[Any] = TypeAdapter(cast(Any, AgentGuardrail))
    guardrail = adapter.validate_python(
        {
            "$guardrailType": "custom",
            "id": "id-rule",
            "name": "rule",
            "description": "rule",
            "enabledForEvals": True,
            "selector": {"scopes": ["Tool"], "matchNames": ["lookup"]},
            "action": {"$actionType": "block", "reason": "matched"},
            "rules": list(rules),
        }
    )
    assert isinstance(guardrail, AgentCustomGuardrail)
    return _convert_agent_custom_guardrail_to_deterministic(guardrail, [_lookup_tool()])


def _rule_stages(
    guardrail: DeterministicGuardrail, options: GuardrailOptions | None = None
) -> GuardrailStages:
    return GuardrailStages(
        HostedGuardrail(
            guardrail,
            BlockAction(),
            scopes=[_TOOL],
            tool_names=["lookup"],
            options=options,
        )
    )


def _check(stages: GuardrailStages, payload: Any = "mail a@b.com", **kw: Any) -> Check:
    kw.setdefault("scope", _LLM)
    kw.setdefault("stage", _PRE)
    return asyncio.run(stages.check(payload, **kw))


class TestCheck:
    def test_a_pass_has_no_verdict(self, service: _Service) -> None:
        check = _check(_stages(BlockAction()))

        assert check.passed
        assert check.verdict is None
        assert check.result.result == GuardrailValidationResultType.PASSED
        assert [data for data, _ in service.calls] == ["mail a@b.com"]

    def test_a_failure_saves_the_verdict_the_mixin_saves(
        self, service: _Service
    ) -> None:
        service.returns(_FAILED)

        check = _check(_stages(BlockAction()))

        assert not check.passed
        assert check.verdict is not None
        assert check.verdict["result"] == _FAILED.model_dump(mode="json")
        assert check.verdict["payload"] == "mail a@b.com"
        assert isinstance(check.verdict["checked_at"], int)
        assert "attachments" not in check.verdict

    def test_the_verdict_is_plain_json(self, service: _Service) -> None:
        service.returns(_FAILED)

        check = _check(
            _stages(BlockAction(), detection_scope=DetectionScope.BOTH),
            attachments=[_FILE],
        )

        assert check.verdict is not None
        assert json.loads(json.dumps(check.verdict)) == check.verdict
        assert check.verdict["attachments"] == [_FILE.model_dump(mode="json")]

    def test_files_read_are_the_files_the_service_read(self, service: _Service) -> None:
        service.returns(_PASSED)

        check = _check(
            _stages(BlockAction(), detection_scope=DetectionScope.FILES),
            attachments=[_FILE],
        )

        assert check.files_read == [_FILE]
        assert service.calls[0][1]["attachments"] == [_FILE]

    def test_a_text_check_reads_no_files(self, service: _Service) -> None:
        assert _check(_stages(BlockAction())).files_read is None

    def test_a_result_without_a_verdict_ends_the_run(self, service: _Service) -> None:
        service.returns(
            GuardrailValidationResult(
                result=GuardrailValidationResultType.ENTITLEMENTS_MISSING,
                reason="no entitlement",
            )
        )

        with pytest.raises(AgentRuntimeError) as error:
            _check(_stages(BlockAction()))

        assert error.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
        )

    def test_the_check_runs_off_the_event_loop(self, service: _Service) -> None:
        loop_threads: list[bool] = []

        async def run() -> None:
            loop = asyncio.get_running_loop()

            def evaluated(options: dict[str, Any]) -> Any:
                try:
                    asyncio.get_running_loop()
                    loop_threads.append(True)
                except RuntimeError:
                    loop_threads.append(False)
                return _PASSED

            service.outcome = evaluated
            await _stages(BlockAction()).check("text", scope=_LLM, stage=_PRE)
            assert loop.is_running()

        asyncio.run(run())

        assert loop_threads == [False]


class TestCustomRules:
    def test_an_input_rule_reads_the_call_arguments(self, service: _Service) -> None:
        stages = _rule_stages(_rules(_word_rule("input", "query", "FLAG")))

        flagged = _check(stages, {"query": "FLAG"}, scope=_TOOL, component="lookup")
        clean = _check(stages, {"query": "ok"}, scope=_TOOL, component="lookup")

        assert flagged.verdict is not None
        assert flagged.verdict["payload"] == {"query": "FLAG"}
        assert clean.passed
        assert service.calls == []

    @pytest.mark.parametrize(
        ("query", "fails"), [("FLAG", True), ("ok", False)], ids=["flag", "ok"]
    )
    def test_an_output_rule_reads_the_tool_args(
        self, service: _Service, query: str, fails: bool
    ) -> None:
        stages = _rule_stages(
            _rules(
                _word_rule("input", "query", "FLAG"),
                _word_rule("output", "output", "secret"),
            )
        )

        check = _check(
            stages,
            {"output": "secret"},
            scope=_TOOL,
            stage=_POST,
            tool_args={"query": query},
            component="lookup",
        )

        assert (check.verdict is not None) is fails
        assert service.calls == []


class TestAct:
    def test_block_raises_the_mixins_error(self, service: _Service) -> None:
        service.returns(_FAILED)
        stages = _stages(BlockAction())
        verdict = _check(stages).verdict
        assert verdict is not None
        middleware = _pii(BlockAction())

        with pytest.raises(AgentRuntimeError) as hosted:
            stages.act(verdict, "mail a@b.com", scope=_LLM, stage=_PRE)
        with pytest.raises(AgentRuntimeError) as mixin:
            middleware._check_messages(
                [HumanMessage(content="mail a@b.com")], scope=_AGENT, stage=_PRE
            )

        assert hosted.value.error_info == mixin.value.error_info
        assert isinstance(hosted.value.__cause__, GuardrailBlockException)

    def test_log_continues(
        self, service: _Service, caplog: pytest.LogCaptureFixture
    ) -> None:
        service.returns(_FAILED)
        stages = _stages(LogAction())
        verdict = _check(stages).verdict
        assert verdict is not None

        with caplog.at_level(logging.WARNING):
            edited = stages.act(verdict, "mail a@b.com", scope=_LLM, stage=_PRE)

        assert edited is None
        assert "[GUARDRAIL] [pii] Failed: PII found" in caplog.text

    def test_act_never_evaluates(self, service: _Service) -> None:
        service.returns(_FAILED)
        stages = _stages(LogAction())
        verdict = _check(stages).verdict
        assert verdict is not None

        stages.act(json.loads(json.dumps(verdict)), "x", scope=_LLM, stage=_PRE)

        assert len(service.calls) == 1

    def test_an_action_edit_is_returned(self, service: _Service) -> None:
        service.returns(_FAILED)
        stages = _stages(_Redact())
        verdict = _check(stages).verdict
        assert verdict is not None

        edited = stages.act(verdict, "mail a@b.com", scope=_LLM, stage=_PRE)

        assert edited == "mail [redacted]"


class _Redact(GuardrailAction):
    def handle_validation_result(
        self, result: GuardrailValidationResult, data: Any, guardrail_name: str
    ) -> Any:
        return data.replace("a@b.com", "[redacted]")


class _ReviewAction(GuardrailAction):
    """Pauses for a task an earlier node created and saved in the verdict."""

    pauses_run = True

    def __init__(self) -> None:
        self.seen_verdicts: list[dict[str, Any] | None] = []

    def handle_validation_result(
        self, result: GuardrailValidationResult, data: Any, guardrail_name: str
    ) -> Any:
        verdict = acting_verdict()
        self.seen_verdicts.append(verdict)
        assert verdict is not None
        answer = interrupt({"task": verdict["task"]})
        note_review_outcome(
            GuardrailReviewOutcome(
                approved=answer["approved"], task_id=verdict["task"]["id"]
            )
        )
        if not answer["approved"]:
            raise GuardrailBlockException(title="Rejected", detail="rejected")
        return answer.get("edit")

    def review_details(self, verdict: dict[str, Any]) -> dict[str, Any]:
        task = verdict["task"]
        return {
            "task_id": task["id"],
            "task_url": task["url"],
            "assigned_to": task["assignee"],
        }


class _State(TypedDict, total=False):
    text: str
    verdict: dict[str, Any] | None
    answered: list[str]


class _Graph:
    """check -> create task -> act -> model, with the verdict in the state."""

    def __init__(self, stages: GuardrailStages) -> None:
        self.model_calls: list[str] = []
        self.task_creations = 0

        async def check(state: _State) -> dict[str, Any]:
            result = await stages.check(state["text"], scope=_LLM, stage=_PRE)
            return {"verdict": result.verdict}

        def create(state: _State) -> dict[str, Any]:
            self.task_creations += 1
            task = {"id": 7, "url": "https://cloud/tasks/7", "assignee": "ana@x.com"}
            return {"verdict": {**cast(dict[str, Any], state["verdict"]), "task": task}}

        def act(state: _State) -> dict[str, Any]:
            verdict = state["verdict"]
            assert verdict is not None
            edited = stages.act(verdict, state["text"], scope=_LLM, stage=_PRE)
            return {"text": edited or state["text"], "verdict": None}

        def model(state: _State) -> dict[str, Any]:
            self.model_calls.append(state["text"])
            return {}

        builder = StateGraph(_State)
        builder.add_node("check", check)
        builder.add_node("create", create)
        builder.add_node("act", act)
        builder.add_node("model", model)
        builder.add_edge(START, "check")
        builder.add_conditional_edges(
            "check", lambda s: "create" if s.get("verdict") else "model"
        )
        builder.add_edge("create", "act")
        builder.add_edge("act", "model")
        builder.add_edge("model", END)
        self.graph = builder.compile(checkpointer=InMemorySaver())
        self.config: Any = {"configurable": {"thread_id": "t1"}}

    def run(self, value: Any) -> dict[str, Any]:
        return asyncio.run(self.graph.ainvoke(value, self.config))


class TestReview:
    def test_a_pause_survives_a_checkpoint(self, service: _Service) -> None:
        service.returns(_FAILED)
        action = _ReviewAction()
        graph = _Graph(_stages(action))

        with tracking_reviews() as tracker:
            paused = graph.run({"text": "mail a@b.com"})
            [pending] = paused["__interrupt__"]
            assert pending.value == {
                "task": {
                    "id": 7,
                    "url": "https://cloud/tasks/7",
                    "assignee": "ana@x.com",
                }
            }
            assert graph.model_calls == []

            graph.run(Command(resume={"approved": True, "edit": "mail [redacted]"}))

        assert len(service.calls) == 1
        assert graph.task_creations == 1
        assert graph.model_calls == ["mail [redacted]"]
        [review] = tracker.pauses
        assert (review.task_id, review.task_url, review.assigned_to) == (
            7,
            "https://cloud/tasks/7",
            "ana@x.com",
        )
        assert review.checked_at is not None
        [(decided, outcome)] = tracker.decisions
        assert decided == review
        assert outcome.approved and outcome.task_id == 7
        assert all(v is not None and v["task"]["id"] == 7 for v in action.seen_verdicts)

    def test_a_rejection_blocks_without_the_model(self, service: _Service) -> None:
        service.returns(_FAILED)
        graph = _Graph(_stages(_ReviewAction()))

        with tracking_reviews() as tracker:
            graph.run({"text": "mail a@b.com"})
            with pytest.raises(AgentRuntimeError) as error:
                graph.run(Command(resume={"approved": False}))

        assert error.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
        )
        assert graph.model_calls == []
        assert len(service.calls) == 1
        [(_, outcome)] = tracker.decisions
        assert not outcome.approved

    def test_a_review_without_details_keeps_todays_fields(
        self, service: _Service
    ) -> None:
        service.returns(_FAILED)

        class _Plain(_ReviewAction):
            review_details = None  # type: ignore[assignment]

        graph = _Graph(_stages(_Plain()))

        with tracking_reviews() as tracker:
            graph.run({"text": "mail a@b.com"})

        [review] = tracker.pauses
        assert (review.task_id, review.task_url, review.assigned_to) == (
            None,
            None,
            None,
        )

    def test_a_passing_check_goes_straight_to_the_model(
        self, service: _Service
    ) -> None:
        graph = _Graph(_stages(_ReviewAction()))

        with tracking_reviews() as tracker:
            graph.run({"text": "hello"})

        assert graph.model_calls == ["hello"]
        assert graph.task_creations == 0
        assert tracker.pauses == []


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    exporter.provider = provider  # type: ignore[attr-defined]
    yield exporter
    UiPathSpanUtils.register_current_span_provider(None)
    provider.shutdown()


class TestSpans:
    def test_the_action_span_goes_in_the_check_container(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_FAILED)
        tracer = exporter.provider.get_tracer("openinference.instrumentation.langchain")  # type: ignore[attr-defined]
        current: list[Span | None] = [None]
        enable_guardrail_grouping(exporter.provider, lambda: current[0])  # type: ignore[attr-defined]
        stages = _stages(LogAction())
        root = tracer.start_span("LangGraph")

        current[0] = tracer.start_span("check", context=trace.set_span_in_context(root))
        verdict = _check(stages).verdict
        current[0].end()  # type: ignore[union-attr]
        current[0] = tracer.start_span("act", context=trace.set_span_in_context(root))
        assert verdict is not None
        stages.act(verdict, "mail a@b.com", scope=_LLM, stage=_PRE)
        current[0].end()  # type: ignore[union-attr]
        root.end()

        spans = list(exporter.get_finished_spans())
        [container] = _typed(spans, SpanType.LLM_PRE_GUARDRAILS)
        [action] = _typed(spans, SpanType.GUARDRAIL_ACTION)
        assert container.parent is not None
        assert container.parent.span_id == root.get_span_context().span_id
        assert action.parent is not None
        assert action.parent.span_id == container.context.span_id
        assert action.name == "Log"
        assert verdict["container"] == {
            "trace_id": format(container.context.trace_id, "032x"),
            "span_id": format(container.context.span_id, "016x"),
        }


def _typed(spans: list[ReadableSpan], span_type: str) -> list[ReadableSpan]:
    return [s for s in spans if (s.attributes or {}).get("span_type") == span_type]


def _old_request(
    service: _Service,
    action_type: str,
    termination_mode: GuardrailTerminationMode,
    guardrail: BuiltInValidatorGuardrail,
) -> dict[str, Any]:
    """The request body the old low-code node sends for an LLM input check."""
    asyncio.run(
        guardrail_nodes._evaluate_builtin_guardrail(
            guardrail,
            "mail a@b.com",
            None,
            termination_mode,
            GuardrailEnforcementContext(
                scope=_LLM,
                execution_stage=ExecutionStage.PRE_EXECUTION,
                action_type=action_type,
            ),
        )
    )
    return service.bodies.pop()


_ACTIONS: dict[str, tuple[Callable[[], GuardrailAction], GuardrailTerminationMode]] = {
    "Block": (BlockAction, GuardrailTerminationMode.FAIL_FAST),
    "Log": (LogAction, GuardrailTerminationMode.FAIL_FAST),
    "Filter": (FilterAction, GuardrailTerminationMode.EVALUATE_ALL),
    "Escalate": (
        lambda: EscalateAction(app_name="Review"),
        GuardrailTerminationMode.EVALUATE_ALL,
    ),
}


class TestTerminationMode:
    @pytest.mark.parametrize("action_type", list(_ACTIONS))
    def test_on_the_request_is_the_old_nodes(
        self, service: _Service, action_type: str
    ) -> None:
        make, mode = _ACTIONS[action_type]
        stages = _stages(make(), _LOW_CODE)

        _check(stages)

        assert service.calls[0][1]["termination_mode"] is mode
        body = service.bodies.pop()
        guardrail = cast(BuiltInValidatorGuardrail, stages.guardrail._guardrail)
        old = _old_request(service, action_type, mode, guardrail)
        assert body == old

    @pytest.mark.parametrize("action_type", list(_ACTIONS))
    def test_off_no_termination_mode_is_sent(
        self, service: _Service, action_type: str
    ) -> None:
        _check(_stages(_ACTIONS[action_type][0]()))

        assert "termination_mode" not in service.calls[0][1]
        assert "terminationMode" not in service.bodies[0]

    @pytest.mark.parametrize(
        ("scope", "stage", "payload"),
        [
            (_AGENT, _PRE, "mail a@b.com"),
            (_LLM, _PRE, "mail a@b.com"),
            (_LLM, _POST, "mail a@b.com"),
            (_TOOL, _PRE, {"query": "a@b.com"}),
            (_TOOL, _POST, {"output": "a@b.com"}),
        ],
        ids=["agent-pre", "llm-pre", "llm-post", "tool-pre", "tool-post"],
    )
    def test_by_default_the_call_is_the_middlewares(
        self,
        service: _Service,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        payload: Any,
    ) -> None:
        middleware = _pii(BlockAction(), [_AGENT, _LLM, _TOOL])
        stages = GuardrailStages(
            HostedGuardrail(
                middleware._guardrail,
                BlockAction(),
                scopes=[_AGENT, _LLM, _TOOL],
                tool_names=["lookup"],
            )
        )

        middleware._evaluated_with_files(payload, None, scope, stage)
        _check(stages, payload, scope=scope, stage=stage, component="lookup")

        today, hosted = service.calls
        assert hosted == today
        assert service.bodies[0] == service.bodies[1]


class TestRawEvaluationErrors:
    @pytest.mark.parametrize(
        "error",
        [
            lambda: _http_error(503),
            lambda: _http_error(400),
            lambda: httpx.ReadTimeout("read timeout", request=_REQUEST),
            lambda: httpx.ConnectError("refused", request=_REQUEST),
        ],
        ids=["http-503", "http-400", "timeout", "connection"],
    )
    def test_on_the_service_error_is_raised_as_the_old_node_and_left_to_the_host_to_log(
        self,
        service: _Service,
        caplog: pytest.LogCaptureFixture,
        error: Callable[[], Exception],
    ) -> None:
        raised = error()
        service.returns(raised)
        stages = _stages(BlockAction(), _LOW_CODE)

        with caplog.at_level(logging.ERROR), pytest.raises(type(raised)) as hosted:
            _check(stages)
        new_lines = _errors(caplog)
        caplog.clear()
        with caplog.at_level(logging.ERROR), pytest.raises(type(raised)) as old:
            _run_old_node(stages.guardrail._guardrail)

        assert hosted.value is raised
        assert old.value is raised
        assert new_lines == []
        assert _errors(caplog) == [f"Failed to evaluate guardrail 'pii': {raised}"]

    def test_off_the_service_error_is_wrapped(
        self, service: _Service, caplog: pytest.LogCaptureFixture
    ) -> None:
        service.returns(_http_error(503))

        with caplog.at_level(logging.ERROR), pytest.raises(AgentRuntimeError) as error:
            _check(_stages(BlockAction()))

        assert error.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        assert error.value.error_info.status == 503
        assert _errors(caplog) == []

    def test_on_the_centralized_block_still_ends_the_run(
        self, service: _Service, caplog: pytest.LogCaptureFixture
    ) -> None:
        blocked = _centralized_block()
        service.returns(blocked)

        with caplog.at_level(logging.ERROR), pytest.raises(AgentRuntimeError) as hosted:
            _check(_stages(BlockAction(), _LOW_CODE))
        with pytest.raises(AgentRuntimeError) as today:
            _check(_stages(BlockAction()))

        assert hosted.value.error_info == today.value.error_info
        assert hosted.value.error_info.code != AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )

    def test_on_a_rule_engine_error_is_raised_and_left_to_the_host_to_log(
        self,
        service: _Service,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        engine_error = ValueError("bad rule on 'secret'")

        def broken(self: Any, **kwargs: Any) -> Any:
            raise engine_error

        monkeypatch.setattr(
            DeterministicGuardrailsService,
            "evaluate_pre_deterministic_guardrail",
            broken,
        )
        guardrail = _rules(_word_rule("input", "query", "FLAG"))

        with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as hosted:
            _check(
                _rule_stages(guardrail, _LOW_CODE),
                {"query": "x"},
                scope=_TOOL,
                component="lookup",
            )
        new_lines = _errors(caplog)
        caplog.clear()
        with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as old:
            _run_old_rule_node(guardrail)

        assert hosted.value is engine_error
        assert old.value is engine_error
        assert new_lines == []
        assert _errors(caplog) == [
            f"Failed to evaluate guardrail '{guardrail.name}': {engine_error}"
        ]

    def test_off_a_rule_engine_error_is_wrapped(
        self, service: _Service, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(self: Any, **kwargs: Any) -> Any:
            raise ValueError("bad rule")

        monkeypatch.setattr(
            DeterministicGuardrailsService,
            "evaluate_pre_deterministic_guardrail",
            broken,
        )

        with pytest.raises(AgentRuntimeError) as error:
            _check(
                _rule_stages(_rules(_word_rule("input", "query", "FLAG"))),
                {"query": "x"},
                scope=_TOOL,
                component="lookup",
            )

        assert error.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ]


def _centralized_block() -> EnrichedException:
    response = httpx.Response(
        400,
        request=_REQUEST,
        headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
        json={
            "statusCode": 400,
            "message": "Request rejected due to Centralized guardrails",
        },
    )
    status_error = httpx.HTTPStatusError("400", request=_REQUEST, response=response)
    blocked = EnrichedException(status_error)
    blocked.__cause__ = status_error
    return blocked


def _run_old_node(guardrail: Any) -> None:
    _, node = guardrail_nodes._create_guardrail_node(
        guardrail,
        _LLM,
        ExecutionStage.PRE_EXECUTION,
        lambda state: "mail a@b.com",
        "ok",
        "failed",
    )
    asyncio.run(node(AgentGuardrailsGraphState(messages=[])))


def _run_old_rule_node(guardrail: DeterministicGuardrail) -> None:
    _, node = guardrail_nodes._create_guardrail_node(
        guardrail,
        _TOOL,
        ExecutionStage.PRE_EXECUTION,
        lambda state: "",
        "ok",
        "failed",
        input_data_extractor=lambda state: {"query": "x"},
    )
    asyncio.run(node(AgentGuardrailsGraphState(messages=[])))


class TestFilesRejection:
    def _rejecting(self, service: _Service) -> None:
        service.outcome = lambda options: (
            _http_error(400) if options.get("attachments") else _PASSED
        )

    def test_on_a_files_only_check_ends_as_the_old_user_error(
        self, service: _Service
    ) -> None:
        self._rejecting(service)
        stages = _stages(BlockAction(), _LOW_CODE, DetectionScope.FILES)

        with pytest.raises(AgentRuntimeError) as hosted:
            _check(stages, NO_TEXT_PLACEHOLDER, attachments=[_FILE])
        assert len(service.calls) == 1
        with pytest.raises(AgentRuntimeError) as old:
            asyncio.run(
                guardrail_nodes._evaluate_builtin_guardrail(
                    cast(BuiltInValidatorGuardrail, stages.guardrail._guardrail),
                    NO_TEXT_PLACEHOLDER,
                    [_FILE],
                )
            )

        assert hosted.value.error_info == old.value.error_info
        assert hosted.value.error_info.category == UiPathErrorCategory.USER
        assert hosted.value.error_info.title == (
            "The guardrail could not check the files"
        )
        assert isinstance(hosted.value.__cause__, EnrichedException)

    def test_off_a_files_only_check_ends_as_today(self, service: _Service) -> None:
        self._rejecting(service)

        with pytest.raises(AgentRuntimeError) as error:
            _check(
                _stages(BlockAction(), detection_scope=DetectionScope.FILES),
                NO_TEXT_PLACEHOLDER,
                attachments=[_FILE],
            )

        assert error.value.error_info.title == "Guardrail could not be evaluated"
        assert error.value.error_info.category == UiPathErrorCategory.SYSTEM

    @pytest.mark.parametrize("options", [None, _LOW_CODE], ids=["off", "on"])
    def test_a_check_with_text_is_retried_without_the_files(
        self, service: _Service, options: GuardrailOptions | None
    ) -> None:
        self._rejecting(service)

        check = _check(
            _stages(BlockAction(), options, DetectionScope.BOTH),
            attachments=[_FILE],
        )

        assert check.passed
        assert check.files_read is None
        assert [call[1].get("attachments") for call in service.calls] == [
            [_FILE],
            None,
        ]

    @pytest.mark.parametrize(
        ("options", "logger_name"),
        [
            (None, "uipath_langchain.guardrails.middlewares._base"),
            (GuardrailOptions(evaluation_logger="a.host.logger"), "a.host.logger"),
        ],
        ids=["default", "named"],
    )
    def test_the_retry_is_logged_under_the_evaluation_logger(
        self,
        service: _Service,
        caplog: pytest.LogCaptureFixture,
        options: GuardrailOptions | None,
        logger_name: str,
    ) -> None:
        self._rejecting(service)

        with caplog.at_level(logging.WARNING):
            _check(
                _stages(BlockAction(), options, DetectionScope.BOTH),
                attachments=[_FILE],
            )

        retries = [
            record.name
            for record in caplog.records
            if "re-evaluating without attachments" in record.getMessage()
        ]
        assert retries == [logger_name]
