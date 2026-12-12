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
from langgraph.types import Command
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.core.guardrails.guardrails import GuardrailValidationErrorType
from uipath.platform.guardrails import DetectionScope
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    LogAction,
    LoggingSeverityLevel,
)

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import (
    UiPathPIIDetectionMiddleware,
    _grouping,
)
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.middlewares._options import GuardrailOptions
from uipath_langchain.guardrails.middlewares._stages import Check, GuardrailStages
from uipath_langchain.guardrails.models import PIIDetectionEntity
from uipath_langchain.guardrails.tracing import (
    GuardrailActionEvent,
    GuardrailCheckEvent,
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
    _ReviewAction,
    _Service,
    _stages,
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
