"""A runtime's observer is told about every guardrail check and action.

The low-code host runs the check in one node and the action in the next; a
review pauses the run between them. Without an observer nothing is built.
"""

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import Span
from uipath.core.guardrails import (
    DeterministicGuardrailsService,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.core.guardrails.guardrails import GuardrailValidationErrorType
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.guardrails import DetectionScope
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    GuardrailExecutionStage,
    LogAction,
    LoggingSeverityLevel,
)

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import (
    UiPathPIIDetectionMiddleware,
    _base,
    _grouping,
)
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.middlewares._options import GuardrailOptions
from uipath_langchain.guardrails.middlewares._span_name import SpanType
from uipath_langchain.guardrails.middlewares._stages import Check, GuardrailStages
from uipath_langchain.guardrails.models import PIIDetectionEntity
from uipath_langchain.guardrails.tracing import (
    GuardrailActionEvent,
    GuardrailCheckEvent,
    enable_guardrail_grouping,
    fail_running_guardrail_container,
    register_guardrail_observer,
)

from .test_stages import (
    _FAILED,
    _FILE,
    _LLM,
    _PASSED,
    _PRE,
    _TOOL,
    _Graph,
    _http_error,
    _ReviewAction,
    _rule_stages,
    _rules,
    _Service,
    _stages,
    _typed,
    _word_rule,
)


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
    return fake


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


@dataclass
class _Observer:
    checks: list[GuardrailCheckEvent] = field(default_factory=list)
    actions: list[GuardrailActionEvent] = field(default_factory=list)

    def checked(self, event: GuardrailCheckEvent) -> None:
        self.checks.append(event)

    def acted(self, event: GuardrailActionEvent) -> None:
        self.actions.append(event)


@contextmanager
def _observing(observer: Any = None) -> Iterator[_Observer]:
    watching = observer or _Observer()
    register_guardrail_observer(watching)
    try:
        yield watching
    finally:
        register_guardrail_observer(None)


def _observed(action: GuardrailAction, **kw: Any) -> GuardrailStages:
    """A hosted guardrail whose harness asked for its checks to be observed."""
    return _stages(action, GuardrailOptions(observed=True), **kw)


def _check_and_act(
    stages: GuardrailStages, payload: Any = "mail a@b.com", **kw: Any
) -> tuple[Check, Any]:
    kw.setdefault("scope", _LLM)
    kw.setdefault("stage", _PRE)
    check = asyncio.run(stages.check(payload, **kw))
    if check.verdict is None:
        return check, None
    kw.pop("attachments", None)
    return check, stages.act(check.verdict, payload, **kw)


class TestChecks:
    def test_a_pass_tells_the_check_and_no_action(self, service: _Service) -> None:
        service.returns(_PASSED)

        with _observing() as observer:
            _check_and_act(_observed(LogAction()))

        [event] = observer.checks
        assert event.outcome == "passed"
        assert event.reason == "clean"
        assert event.error_type is None
        info = event.info
        assert info.guardrail_name == "pii"
        assert info.guardrail_type == "builtInValidator"
        assert info.validator_type == "pii_detection"
        assert info.detection_scope == "Text"
        assert info.enabled_for_evals is True
        assert info.guardrail_scopes == (_LLM,)
        assert (info.scope, info.stage, info.tool_name) == (_LLM, _PRE, None)
        assert info.action_type == "Log"
        assert info.severity_level == "Warning"
        assert info.recipient_type is None
        assert (info.files_sent, info.files_flagged) == (0, 0)
        assert observer.actions == []

    def test_a_violation_tells_the_check_then_the_log(self, service: _Service) -> None:
        service.returns(_FAILED)
        action = LogAction(severity_level=LoggingSeverityLevel.ERROR)

        with _observing() as observer:
            _check_and_act(_observed(action))

        [check] = observer.checks
        assert check.outcome == "failed"
        assert check.reason == "PII found"
        assert check.evaluation_span_id == _FAILED.span_id
        [acted] = observer.actions
        assert acted.outcome == "completed"
        assert acted.error is None
        assert acted.info.action is action
        assert acted.info.severity_level == "Error"
        assert acted.data_modified_by_reviewer is None

    def test_a_check_that_could_not_run_is_told_as_not_evaluated(
        self, service: _Service
    ) -> None:
        service.returns(
            GuardrailValidationResult(
                result=GuardrailValidationResultType.VALIDATION_FAILED,
                reason="provider down",
                error_type=GuardrailValidationErrorType.PROVIDER_ERROR,
            )
        )

        with _observing() as observer:
            _check_and_act(_observed(LogAction()))

        [check] = observer.checks
        assert check.outcome == "not_evaluated"
        assert check.error_type == "provider_error"
        assert [a.outcome for a in observer.actions] == ["completed"]

    def test_a_block_is_told_with_its_error(self, service: _Service) -> None:
        service.returns(_FAILED)

        with _observing() as observer, pytest.raises(AgentRuntimeError):
            _check_and_act(
                _observed(BlockAction(), scopes=[_TOOL]),
                {"q": "a@b.com"},
                scope=_TOOL,
                component="lookup",
            )

        [check] = observer.checks
        assert check.info.tool_name == "lookup"
        assert check.info.action_type == "Block"
        [acted] = observer.actions
        assert acted.outcome == "raised"
        assert acted.error is not None
        assert acted.info.tool_name == "lookup"

    def test_the_files_sent_and_flagged_are_counted(self, service: _Service) -> None:
        service.returns(
            _FAILED.model_copy(update={"flagged_attachment_ids": [_FILE.id.lower()]})
        )

        with _observing() as observer:
            _check_and_act(
                _observed(LogAction(), detection_scope=DetectionScope.BOTH),
                attachments=[_FILE],
            )

        [check] = observer.checks
        assert check.info.detection_scope == "Both"
        assert (check.info.files_sent, check.info.files_flagged) == (1, 1)
        [acted] = observer.actions
        assert (acted.info.files_sent, acted.info.files_flagged) == (1, 1)


_POST = GuardrailExecutionStage.POST


class TestErroredChecks:
    """A check whose evaluation raises is told once as ``errored``, then raised."""

    def test_the_check_is_told_once_and_its_error_raised_unchanged(
        self, service: _Service
    ) -> None:
        service.returns(_http_error(503))

        with _observing() as observer, pytest.raises(AgentRuntimeError) as raised:
            _check_and_act(
                _observed(BlockAction(), scopes=[_TOOL]),
                scope=_TOOL,
                component="lookup",
            )

        [check] = observer.checks
        assert check.outcome == "errored"
        assert check.error is raised.value
        assert (check.reason, check.error_type, check.evaluation_span_id) == (
            None,
            None,
            None,
        )
        assert (check.info.scope, check.info.stage, check.info.tool_name) == (
            _TOOL,
            _PRE,
            "lookup",
        )
        assert check.info.action_type == "Block"
        assert observer.actions == []

    def test_the_service_error_itself_is_told_and_raised(
        self, service: _Service
    ) -> None:
        error = _http_error(503)
        service.returns(error)
        options = GuardrailOptions(observed=True, raw_evaluation_errors=True)

        with _observing() as observer, pytest.raises(type(error)) as raised:
            _check_and_act(_stages(LogAction(), options))

        assert raised.value is error
        [check] = observer.checks
        assert check.error is error

    def test_the_files_it_was_sent_are_counted_none_flagged(
        self, service: _Service
    ) -> None:
        service.returns(_http_error(503))

        with _observing() as observer, pytest.raises(AgentRuntimeError):
            _check_and_act(
                _observed(LogAction(), detection_scope=DetectionScope.BOTH),
                attachments=[_FILE],
            )

        [check] = observer.checks
        assert (check.info.files_sent, check.info.files_flagged) == (1, 0)

    @pytest.mark.parametrize("stage", [_PRE, _POST])
    def test_a_raising_rule_engine_is_told(
        self, monkeypatch: pytest.MonkeyPatch, stage: GuardrailExecutionStage
    ) -> None:
        engine_error = KeyError("note")

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise engine_error

        for name in (
            "evaluate_pre_deterministic_guardrail",
            "evaluate_post_deterministic_guardrail",
        ):
            monkeypatch.setattr(DeterministicGuardrailsService, name, broken)
        stages = _rule_stages(
            _rules(_word_rule("input", "query", "secret")),
            GuardrailOptions(observed=True, raw_evaluation_errors=True),
        )

        with _observing() as observer, pytest.raises(KeyError) as raised:
            _check_and_act(
                stages,
                {"query": "secret"},
                scope=_TOOL,
                stage=stage,
                component="lookup",
                tool_args={"query": "secret"},
            )

        assert raised.value is engine_error
        [check] = observer.checks
        assert (check.outcome, check.error) == ("errored", engine_error)
        assert (check.info.guardrail_type, check.info.stage) == ("custom", stage)

    @pytest.mark.parametrize(
        "result",
        [
            GuardrailValidationResultType.ENTITLEMENTS_MISSING,
            GuardrailValidationResultType.FEATURE_DISABLED,
        ],
    )
    def test_a_result_without_a_verdict_is_told_as_a_raise(
        self, service: _Service, result: GuardrailValidationResultType
    ) -> None:
        service.returns(GuardrailValidationResult(result=result, reason="not entitled"))

        with _observing() as observer, pytest.raises(AgentRuntimeError) as raised:
            _check_and_act(
                _observed(BlockAction(), scopes=[_TOOL]),
                scope=_TOOL,
                component="lookup",
            )

        [check] = observer.checks
        assert (check.outcome, check.error) == ("errored", raised.value)
        assert check.info.tool_name == "lookup"
        assert observer.actions == []

    @pytest.mark.parametrize(
        "result",
        [
            GuardrailValidationResultType.ENTITLEMENTS_MISSING,
            GuardrailValidationResultType.FEATURE_DISABLED,
        ],
    )
    def test_a_result_without_a_verdict_is_told_in_its_container(
        self,
        service: _Service,
        exporter: InMemorySpanExporter,
        result: GuardrailValidationResultType,
    ) -> None:
        service.returns(GuardrailValidationResult(result=result, reason="not entitled"))
        tracer = exporter.provider.get_tracer("openinference.instrumentation.langchain")  # type: ignore[attr-defined]
        current: list[Span | None] = [None]
        enable_guardrail_grouping(exporter.provider, lambda: current[0])  # type: ignore[attr-defined]
        written: list[bool] = []

        class _Failing(_Observer):
            def checked(self, event: GuardrailCheckEvent) -> None:
                written.append(fail_running_guardrail_container("formatted"))

        root = tracer.start_span("LangGraph")
        current[0] = tracer.start_span("check", context=trace.set_span_in_context(root))
        with _observing(_Failing()), pytest.raises(AgentRuntimeError):
            _check_and_act(_observed(LogAction()))
        current[0].end()  # type: ignore[union-attr]
        root.end()

        assert written == [True]
        [container] = _typed(
            list(exporter.get_finished_spans()), SpanType.LLM_PRE_GUARDRAILS
        )
        assert (container.attributes or {}).get("error") == "formatted"

    def test_a_result_without_a_verdict_is_not_told_when_not_asked(
        self, service: _Service
    ) -> None:
        service.returns(
            GuardrailValidationResult(
                result=GuardrailValidationResultType.ENTITLEMENTS_MISSING, reason="no"
            )
        )

        with _observing() as observer, pytest.raises(AgentRuntimeError):
            _check_and_act(_stages(LogAction()))

        assert observer.checks == []

    def test_a_pause_is_not_told(self, service: _Service) -> None:
        service.returns(GraphInterrupt(()))

        with _observing() as observer, pytest.raises(GraphInterrupt):
            _check_and_act(_observed(LogAction()))

        assert observer.checks == []

    def test_the_observer_is_told_inside_the_running_container(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_http_error(503))
        tracer = exporter.provider.get_tracer("openinference.instrumentation.langchain")  # type: ignore[attr-defined]
        current: list[Span | None] = [None]
        enable_guardrail_grouping(exporter.provider, lambda: current[0])  # type: ignore[attr-defined]
        written: list[bool] = []

        class _Failing(_Observer):
            def checked(self, event: GuardrailCheckEvent) -> None:
                written.append(fail_running_guardrail_container("formatted run error"))

        root = tracer.start_span("LangGraph")
        current[0] = tracer.start_span("check", context=trace.set_span_in_context(root))
        with _observing(_Failing()), pytest.raises(AgentRuntimeError):
            _check_and_act(_observed(LogAction()))
        current[0].end()  # type: ignore[union-attr]
        root.end()

        assert written == [True]
        [container] = _typed(
            list(exporter.get_finished_spans()), SpanType.LLM_PRE_GUARDRAILS
        )
        assert (container.attributes or {}).get("error") == "formatted run error"
        assert container.status.description == "formatted run error"

    def test_a_harness_that_did_not_ask_is_not_told(self, service: _Service) -> None:
        service.returns(_http_error(503))

        with _observing() as observer, pytest.raises(AgentRuntimeError):
            _check_and_act(_stages(LogAction()))

        assert observer.checks == []

    def test_a_coded_middleware_is_not_told(self, service: _Service) -> None:
        service.returns(_http_error(503))
        middleware = UiPathPIIDetectionMiddleware(
            scopes=[_LLM],
            action=LogAction(),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            name="pii",
        )

        with _observing() as observer, pytest.raises(AgentRuntimeError):
            middleware._check_messages([HumanMessage("mail a@b.com")], _LLM, _PRE)

        assert observer.checks == []


class TestAHostStepOfTheAction:
    """A host's own step of an action, run through ``GuardrailStages.acting``."""

    def _verdict(self, stages: GuardrailStages) -> dict[str, Any]:
        check = asyncio.run(stages.check("mail a@b.com", scope=_LLM, stage=_PRE))
        assert check.verdict is not None
        return check.verdict

    def test_a_step_that_raises_is_told_as_the_action_raising(
        self, service: _Service
    ) -> None:
        service.returns(_FAILED)
        stages = _observed(_ReviewAction())
        error = ValueError("asset not found")

        with _observing() as observer:
            verdict = self._verdict(stages)
            with pytest.raises(ValueError) as raised:
                with stages.acting(verdict, scope=_LLM, stage=_PRE):
                    raise error

        assert raised.value is error
        [acted] = observer.actions
        assert (acted.outcome, acted.error) == ("raised", error)
        assert (acted.info.scope, acted.info.stage) == (_LLM, _PRE)
        assert acted.info.guardrail_name == "pii"

    def test_a_step_that_goes_on_or_pauses_is_not_told(self, service: _Service) -> None:
        service.returns(_FAILED)
        stages = _observed(_ReviewAction())

        with _observing() as observer:
            verdict = self._verdict(stages)
            with stages.acting(verdict, scope=_LLM, stage=_PRE):
                pass
            with pytest.raises(GraphInterrupt):
                with stages.acting(verdict, scope=_LLM, stage=_PRE):
                    raise GraphInterrupt(())

        assert observer.actions == []

    def test_a_harness_that_did_not_ask_is_not_told(self, service: _Service) -> None:
        service.returns(_FAILED)
        stages = _stages(_ReviewAction())

        with _observing() as observer:
            verdict = self._verdict(stages)
            with pytest.raises(ValueError):
                with stages.acting(verdict, scope=_LLM, stage=_PRE):
                    raise ValueError("asset not found")

        assert (observer.checks, observer.actions) == ([], [])

    def test_the_checks_container_ends_failed(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_FAILED)
        tracer = exporter.provider.get_tracer("openinference.instrumentation.langchain")  # type: ignore[attr-defined]
        current: list[Span | None] = [None]
        enable_guardrail_grouping(exporter.provider, lambda: current[0])  # type: ignore[attr-defined]
        options = GuardrailOptions(observed=True, formatted_block_error=True)
        stages = _stages(_ReviewAction(), options)
        _grouping.register_stage_node("check", _LLM, _PRE)
        _grouping.register_stage_node("create", _LLM, _PRE)
        told: list[bool] = []

        class _Rewriting(_Observer):
            def acted(self, event: GuardrailActionEvent) -> None:
                told.append(fail_running_guardrail_container("as the runtime shows it"))

        root = tracer.start_span("LangGraph")
        current[0] = tracer.start_span("check", context=trace.set_span_in_context(root))
        verdict = self._verdict(stages)
        current[0].end()  # type: ignore[union-attr]
        current[0] = tracer.start_span(
            "create", context=trace.set_span_in_context(root)
        )
        with _observing(_Rewriting()), pytest.raises(ValueError):
            with stages.acting(verdict, scope=_LLM, stage=_PRE):
                raise ValueError("asset not found")
        current[0].end()  # type: ignore[union-attr]
        root.end()

        assert told == [True]
        [container] = _typed(
            list(exporter.get_finished_spans()), SpanType.LLM_PRE_GUARDRAILS
        )
        assert (container.attributes or {}).get("error") == "as the runtime shows it"
        assert container.status.description == "as the runtime shows it"


class TestReviews:
    def test_an_approved_review_is_told_paused_then_approved(
        self, service: _Service
    ) -> None:
        service.returns(_FAILED)
        graph = _Graph(_observed(_ReviewAction()))

        with _observing() as observer:
            graph.run({"text": "mail a@b.com"})
            assert [a.outcome for a in observer.actions] == ["paused"]
            graph.run(Command(resume={"approved": True, "edit": "mail [redacted]"}))

        assert [c.outcome for c in observer.checks] == ["failed"]
        paused, approved = observer.actions
        assert approved.outcome == "approved"
        assert approved.error is None
        assert approved.data_modified_by_reviewer is False
        assert approved.info.guardrail_name == "pii"

    def test_a_rejected_review_is_told_with_its_error(self, service: _Service) -> None:
        service.returns(_FAILED)
        graph = _Graph(_observed(_ReviewAction()))

        with _observing() as observer:
            graph.run({"text": "mail a@b.com"})
            with pytest.raises(AgentRuntimeError):
                graph.run(Command(resume={"approved": False}))

        assert [a.outcome for a in observer.actions] == ["paused", "rejected"]
        assert observer.actions[1].error is not None


class TestWithoutAnObserver:
    def test_nothing_is_built(
        self, service: _Service, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service.returns(_FAILED)

        def fail(*args: Any) -> Any:
            raise AssertionError("built without an observer")

        monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_check_info", fail)
        monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_check_event", fail)

        check, _ = _check_and_act(_observed(LogAction()))

        assert not check.passed


class TestAHarnessThatDidNotAsk:
    def test_a_registered_observer_is_told_nothing(self, service: _Service) -> None:
        service.returns(_FAILED)

        with _observing() as observer:
            check, _ = _check_and_act(_stages(LogAction()))

        assert not check.passed
        assert (observer.checks, observer.actions) == ([], [])

    def test_a_coded_middleware_is_not_observed(self, service: _Service) -> None:
        service.returns(_FAILED)
        middleware = UiPathPIIDetectionMiddleware(
            scopes=[_LLM],
            action=LogAction(),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            name="pii",
        )

        with _observing() as observer:
            middleware._check_messages([HumanMessage("mail a@b.com")], _LLM, _PRE)

        assert (observer.checks, observer.actions) == ([], [])


class _Raising:
    def checked(self, event: GuardrailCheckEvent) -> None:
        raise RuntimeError("observer down")

    def acted(self, event: GuardrailActionEvent) -> None:
        raise RuntimeError("observer down")


class _Redact(GuardrailAction):
    def handle_validation_result(
        self, result: GuardrailValidationResult, data: Any, guardrail_name: str
    ) -> Any:
        return data.replace("a@b.com", "[redacted]")


class TestARaisingObserver:
    def test_the_check_and_the_action_go_on(
        self, service: _Service, caplog: pytest.LogCaptureFixture
    ) -> None:
        service.returns(_FAILED)

        with caplog.at_level(logging.WARNING), _observing(_Raising()):
            check, edited = _check_and_act(_observed(_Redact()))

        assert not check.passed
        assert edited == "mail [redacted]"
        assert "The guardrail observer failed on a check" in caplog.text
        assert "The guardrail observer failed on an action" in caplog.text


class TestReportingNeverReplacesTheError:
    """Reporting a failed action is bookkeeping: the original error is what is raised."""

    def _verdict(self, stages: GuardrailStages) -> dict[str, Any]:
        check = asyncio.run(stages.check("mail a@b.com", scope=_LLM, stage=_PRE))
        assert check.verdict is not None
        return check.verdict

    def _low_code(self) -> GuardrailStages:
        return _stages(
            _ReviewAction(),
            GuardrailOptions(observed=True, formatted_block_error=True),
        )

    def test_a_container_that_cannot_be_failed(
        self, service: _Service, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service.returns(_FAILED)
        stages = self._low_code()
        verdict = self._verdict(stages)

        def broken(_: str) -> bool:
            raise RuntimeError("container bookkeeping broke")

        monkeypatch.setattr(_base, "fail_running_container", broken)
        error = ValueError("create failed")

        with pytest.raises(ValueError) as raised:
            with stages.acting(verdict, scope=_LLM, stage=_PRE):
                raise error

        assert raised.value is error

    def test_an_error_that_cannot_be_formatted(self, service: _Service) -> None:
        service.returns(_FAILED)
        stages = self._low_code()
        verdict = self._verdict(stages)

        class Unprintable(Exception):
            def __str__(self) -> str:
                raise TypeError("no text")

        error = Unprintable()

        with pytest.raises(Unprintable) as raised:
            with stages.acting(verdict, scope=_LLM, stage=_PRE):
                raise error

        assert raised.value is error

    def test_a_verdict_without_its_result(self, service: _Service) -> None:
        stages = _observed(_ReviewAction())
        error = ValueError("create failed")

        with _observing():
            with pytest.raises(ValueError) as raised:
                with stages.acting({}, scope=_LLM, stage=_PRE):
                    raise error

        assert raised.value is error

    def test_an_action_whose_error_cannot_be_written_on_its_span(
        self, service: _Service, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service.returns(_FAILED)
        error = ValueError("the action failed")

        class _Failing(GuardrailAction):
            def handle_validation_result(self, *args: Any, **kwargs: Any) -> Any:
                raise error

        stages = _stages(
            _Failing(), GuardrailOptions(observed=True, formatted_block_error=True)
        )
        verdict = self._verdict(stages)

        def broken(_: str) -> bool:
            raise RuntimeError("container bookkeeping broke")

        monkeypatch.setattr(_base, "fail_running_container", broken)

        with pytest.raises(ValueError) as raised:
            stages.act(verdict, "mail a@b.com", scope=_LLM, stage=_PRE)

        assert raised.value is error
