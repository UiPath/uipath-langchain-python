"""The span options a low-code host sets on the shared guardrail logic.

Each option at its low-code value gives the span the old low-code guard nodes
wrote; at its default the span is the one coded and advanced agents write today.
The check runs in one node and the action in the next, as the low-code host runs
them through ``GuardrailStages``.
"""

import asyncio
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import Span, StatusCode
from uipath.core.guardrails import (
    DeterministicGuardrail,
    GuardrailValidationResult,
)
from uipath.core.guardrails.guardrails import FieldReference, FieldSource
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    LogAction,
)
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException

from uipath_langchain.agent.advanced.guardrails._filter import FilterAction
from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.react.guardrails._builder import LOW_CODE_OPTIONS
from uipath_langchain.guardrails.middlewares import _grouping
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.middlewares._grouping import (
    enable_guardrail_grouping,
    register_guardrail_node,
)
from uipath_langchain.guardrails.middlewares._span_name import SpanType
from uipath_langchain.guardrails.middlewares._spans import span_guid
from uipath_langchain.guardrails.middlewares._stages import (
    GuardrailOptions,
    GuardrailStages,
    HostedGuardrail,
)

from .test_stages import (
    _FAILED,
    _LLM,
    _POST,
    _PRE,
    _TOOL,
    _pii,
    _rules,
    _Service,
    _typed,
    _word_rule,
)

_DEFAULTS = GuardrailOptions()
_BLOCKED = (
    "Guardrail violation\nDetails:\nExecution was blocked by guardrail [pii], "
    "with reason: no mail\nCode: AGENT_RUNTIME.TERMINATION_GUARDRAIL_VIOLATION\n"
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
class _Run:
    spans: list[ReadableSpan]
    error: BaseException | None = None
    edited: Any = None
    checked: GuardrailValidationResult | None = None
    nodes: list[Span] = field(default_factory=list)

    def one(self, span_type: str) -> ReadableSpan:
        [span] = _typed(self.spans, span_type)
        return span

    def attributes(self, span_type: str) -> dict[str, Any]:
        return dict(self.one(span_type).attributes or {})


def _run(
    exporter: InMemorySpanExporter,
    stages: GuardrailStages,
    payload: Any,
    *,
    scope: Any = _TOOL,
    stage: Any = _PRE,
    tool_args: dict[str, Any] | None = None,
) -> _Run:
    """Check in one node and act in the next, under one root span.

    Both are guardrail nodes of the stage, as the low-code host registers them.
    """
    register_guardrail_node("check", scope, stage)
    register_guardrail_node("act", scope, stage)
    provider = exporter.provider  # type: ignore[attr-defined]
    tracer = provider.get_tracer("openinference.instrumentation.langchain")
    current: list[Span | None] = [None]
    enable_guardrail_grouping(provider, lambda: current[0])
    root = tracer.start_span("LangGraph")
    component = "lookup" if scope == _TOOL else None
    run = _Run(spans=[])

    current[0] = tracer.start_span(
        "check",
        context=trace.set_span_in_context(root),
        attributes={"execution.id": "exec-1"},
    )
    check = asyncio.run(
        stages.check(
            payload,
            scope=scope,
            stage=stage,
            tool_args=tool_args,
            component=component,
        )
    )
    run.checked = check.result
    current[0].end()  # type: ignore[union-attr]
    if check.verdict is not None:
        current[0] = tracer.start_span("act", context=trace.set_span_in_context(root))
        try:
            run.edited = stages.act(
                check.verdict, payload, scope=scope, stage=stage, component=component
            )
        except Exception as error:
            run.error = error
        current[0].end()  # type: ignore[union-attr]
    root.end()
    run.spans = list(exporter.get_finished_spans())
    return run


def _hosted(
    guardrail: Any,
    action: GuardrailAction,
    options: GuardrailOptions,
    scopes: list[Any] | None = None,
) -> GuardrailStages:
    return GuardrailStages(
        HostedGuardrail(
            guardrail,
            action,
            scopes=scopes or [_TOOL],
            tool_names=["lookup"],
            options=options,
        )
    )


def _flag_rule() -> DeterministicGuardrail:
    return _rules(_word_rule("input", "query", "FLAG"))


def _block() -> BlockAction:
    return BlockAction(
        title="Guardrail violation",
        detail="Execution was blocked by guardrail [pii], with reason: no mail",
    )


class TestRuleSpanShowsRules:
    def test_low_code_writes_the_failure_text_the_rules_and_the_input(
        self, exporter: InMemorySpanExporter
    ) -> None:
        guardrail = _flag_rule()
        run = _run(
            exporter,
            _hosted(guardrail, LogAction(), LOW_CODE_OPTIONS),
            {"query": "FLAG"},
        )

        attributes = run.attributes(SpanType.GUARDRAIL_EVALUATION)
        assert run.checked is not None
        assert attributes["validationResult"] == run.checked.reason
        assert json.loads(attributes["details"]) == [
            rule.rule_description for rule in guardrail.rules
        ]
        assert attributes["payload"] == json.dumps({"query": "FLAG"})
        assert attributes["guardrailType"] == "custom"
        assert attributes["uipath_governance.evaluator_result"] == "MATCHED"

    def test_low_code_writes_a_passed_check_too(
        self, exporter: InMemorySpanExporter
    ) -> None:
        run = _run(
            exporter,
            _hosted(_flag_rule(), LogAction(), LOW_CODE_OPTIONS),
            {"query": "ok"},
        )

        attributes = run.attributes(SpanType.GUARDRAIL_EVALUATION)
        assert run.checked is not None
        assert attributes["validationResult"] == run.checked.reason
        assert attributes["payload"] == json.dumps({"query": "ok"})
        assert attributes["uipath_governance.evaluator_result"] == "NOT_MATCHED"

    def test_low_code_writes_the_input_and_the_output_after_the_tool(
        self, exporter: InMemorySpanExporter
    ) -> None:
        guardrail = _rules(_word_rule("output", "output", "secret"))
        run = _run(
            exporter,
            _hosted(guardrail, LogAction(), LOW_CODE_OPTIONS),
            {"output": "secret"},
            stage=_POST,
            tool_args={"query": "q"},
        )

        attributes = run.attributes(SpanType.GUARDRAIL_EVALUATION)
        assert attributes["payload"] == json.dumps(
            {"input": {"query": "q"}, "output": {"output": "secret"}}
        )

    def test_the_default_is_todays_span(self, exporter: InMemorySpanExporter) -> None:
        run = _run(
            exporter, _hosted(_flag_rule(), LogAction(), _DEFAULTS), {"query": "FLAG"}
        )

        attributes = run.attributes(SpanType.GUARDRAIL_EVALUATION)
        assert run.checked is not None
        assert attributes["validationResult"] == "VALIDATION_FAILED"
        assert attributes["details"] == (run.checked.reason,)
        assert "payload" not in attributes


class TestActionSpanLinksRuleCheck:
    def test_low_code_links_the_action_to_its_rule_check(
        self, exporter: InMemorySpanExporter
    ) -> None:
        run = _run(
            exporter,
            _hosted(_flag_rule(), LogAction(), LOW_CODE_OPTIONS),
            {"query": "FLAG"},
        )

        evaluation = run.one(SpanType.GUARDRAIL_EVALUATION)
        action = run.attributes(SpanType.GUARDRAIL_ACTION)
        expected = span_guid(evaluation)  # type: ignore[arg-type]
        assert action["guardrailSpanId"] == expected
        assert run.checked is not None and run.checked.span_id == expected

    def test_the_default_leaves_it_unlinked(
        self, exporter: InMemorySpanExporter
    ) -> None:
        run = _run(
            exporter, _hosted(_flag_rule(), LogAction(), _DEFAULTS), {"query": "FLAG"}
        )

        assert "guardrailSpanId" not in run.attributes(SpanType.GUARDRAIL_ACTION)
        assert run.checked is not None and run.checked.span_id is None


def _filter(**kw: Any) -> FilterAction:
    action = FilterAction(
        fields=[
            FieldReference(path="secret", source=FieldSource.INPUT),
            FieldReference(path="token", source=FieldSource.OUTPUT),
        ]
    )
    action.configured_reason = "drop the secret"
    for name, value in kw.items():
        setattr(action, name, value)
    return action


class TestFilterSpanReason:
    def test_low_code_writes_the_fields_and_the_edit_instead_of_the_reason(
        self, exporter: InMemorySpanExporter
    ) -> None:
        stages = _hosted(
            _rules(_word_rule("input", "secret", "x")), _filter(), LOW_CODE_OPTIONS
        )

        run = _run(exporter, stages, {"query": "q", "secret": "x"})

        attributes = run.attributes(SpanType.GUARDRAIL_ACTION)
        assert attributes["action"] == "Filter"
        assert "reason" not in attributes
        assert attributes["excludedFields"] == json.dumps(["secret", "token"])
        assert attributes["updatedInput"] == json.dumps({"query": "q"})
        assert "updatedOutput" not in attributes
        assert run.edited == {"query": "q"}

    def test_low_code_writes_the_output_after_the_tool(
        self, exporter: InMemorySpanExporter
    ) -> None:
        stages = _hosted(
            _rules(_word_rule("output", "token", "t")), _filter(), LOW_CODE_OPTIONS
        )

        run = _run(
            exporter,
            stages,
            {"result": 1, "token": "t"},
            stage=_POST,
            tool_args={"query": "q"},
        )

        attributes = run.attributes(SpanType.GUARDRAIL_ACTION)
        assert attributes["updatedOutput"] == json.dumps({"result": 1})
        assert "updatedInput" not in attributes

    def test_an_action_can_give_its_own_filter_details(
        self, exporter: InMemorySpanExporter
    ) -> None:
        def filter_details(edited: Any) -> dict[str, Any]:
            return {
                "excluded_fields": ["only"],
                "updated_input": "{'kept': 1}",
                "updated_output": None,
            }

        stages = _hosted(
            _rules(_word_rule("input", "secret", "x")),
            _filter(filter_details=filter_details),
            LOW_CODE_OPTIONS,
        )

        run = _run(exporter, stages, {"query": "q", "secret": "x"})

        attributes = run.attributes(SpanType.GUARDRAIL_ACTION)
        assert attributes["excludedFields"] == json.dumps(["only"])
        assert attributes["updatedInput"] == json.dumps({"kept": 1})
        assert "updatedOutput" not in attributes

    def test_the_default_is_todays_span(self, exporter: InMemorySpanExporter) -> None:
        stages = _hosted(
            _rules(_word_rule("input", "secret", "x")), _filter(), _DEFAULTS
        )

        run = _run(exporter, stages, {"query": "q", "secret": "x"})

        attributes = run.attributes(SpanType.GUARDRAIL_ACTION)
        assert attributes["reason"] == "drop the secret"
        assert not {"excludedFields", "updatedInput", "updatedOutput"} & set(attributes)


class TestFormattedBlockError:
    def test_low_code_writes_the_runtime_error_on_the_action_and_container(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_FAILED)

        run = _run(
            exporter,
            _hosted(_pii(_block())._guardrail, _block(), LOW_CODE_OPTIONS),
            "a",
        )

        action = run.one(SpanType.GUARDRAIL_ACTION)
        container = run.one(SpanType.TOOL_PRE_GUARDRAILS)
        assert isinstance(run.error, AgentRuntimeError)
        assert (action.attributes or {})["error"] == _BLOCKED
        assert action.status.status_code is StatusCode.ERROR
        assert action.status.description == _BLOCKED
        assert (container.attributes or {})["error"] == _BLOCKED
        assert container.status.status_code is StatusCode.ERROR
        assert container.status.description == _BLOCKED

    def test_low_code_writes_it_on_a_block_in_the_checks_node(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_FAILED)
        provider = exporter.provider  # type: ignore[attr-defined]
        tracer = provider.get_tracer("openinference.instrumentation.langchain")
        enable_guardrail_grouping(provider, lambda: node)
        root = tracer.start_span("LangGraph")
        node = tracer.start_span("model", context=trace.set_span_in_context(root))
        hosted = HostedGuardrail(
            _pii(_block())._guardrail, _block(), scopes=[_LLM], options=LOW_CODE_OPTIONS
        )

        with pytest.raises(AgentRuntimeError):
            hosted._check_messages(
                [HumanMessage("a")],
                scope=_LLM,
                stage=_PRE,
            )
        node.end()
        root.end()

        spans = list(exporter.get_finished_spans())
        [container] = _typed(spans, SpanType.LLM_PRE_GUARDRAILS)
        [action] = _typed(spans, SpanType.GUARDRAIL_ACTION)
        assert (action.attributes or {})["error"] == _BLOCKED
        assert (container.attributes or {})["error"] == _BLOCKED
        assert container.status.description == _BLOCKED

    def test_the_default_is_todays_spans(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_FAILED)

        run = _run(
            exporter, _hosted(_pii(_block())._guardrail, _block(), _DEFAULTS), "a"
        )

        action = run.one(SpanType.GUARDRAIL_ACTION)
        container = run.one(SpanType.TOOL_PRE_GUARDRAILS)
        assert "error" not in (action.attributes or {})
        assert action.status.description == (
            "Guardrail violation: Execution was blocked by guardrail [pii], "
            "with reason: no mail"
        )
        assert "error" not in (container.attributes or {})
        assert container.status.status_code is StatusCode.OK


class TestBlockCause:
    def test_low_code_raises_without_a_cause(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_FAILED)

        run = _run(
            exporter,
            _hosted(_pii(_block())._guardrail, _block(), LOW_CODE_OPTIONS),
            "a",
        )

        assert isinstance(run.error, AgentRuntimeError)
        assert run.error.__cause__ is None
        assert run.error.__suppress_context__

    def test_the_default_chains_the_block(
        self, service: _Service, exporter: InMemorySpanExporter
    ) -> None:
        service.returns(_FAILED)

        run = _run(
            exporter, _hosted(_pii(_block())._guardrail, _block(), _DEFAULTS), "a"
        )

        assert isinstance(run.error, AgentRuntimeError)
        assert isinstance(run.error.__cause__, GuardrailBlockException)


class TestContainerExecutionId:
    def test_low_code_copies_no_execution_id(
        self, exporter: InMemorySpanExporter
    ) -> None:
        run = _run(
            exporter,
            _hosted(_flag_rule(), LogAction(), LOW_CODE_OPTIONS),
            {"query": "FLAG"},
        )

        assert "execution.id" not in run.attributes(SpanType.TOOL_PRE_GUARDRAILS)

    def test_the_default_copies_it(self, exporter: InMemorySpanExporter) -> None:
        run = _run(
            exporter, _hosted(_flag_rule(), LogAction(), _DEFAULTS), {"query": "FLAG"}
        )

        assert run.attributes(SpanType.TOOL_PRE_GUARDRAILS)["execution.id"] == "exec-1"


def _unasked_escalate() -> GuardrailAction:
    """An Escalate action whose verdict needs no reviewer: it lets the content on."""

    class EscalateAction(GuardrailAction):
        pauses_run = True

        def handle_validation_result(
            self, result: GuardrailValidationResult, data: Any, guardrail_name: str
        ) -> Any:
            return None

    return EscalateAction()


class TestEscalateSpanWithoutReview:
    def test_low_code_records_no_span(self, exporter: InMemorySpanExporter) -> None:
        run = _run(
            exporter,
            _hosted(_flag_rule(), _unasked_escalate(), LOW_CODE_OPTIONS),
            {"query": "FLAG"},
        )

        assert _typed(run.spans, SpanType.GUARDRAIL_ACTION) == []
        assert run.error is None

    def test_the_default_records_it(self, exporter: InMemorySpanExporter) -> None:
        run = _run(
            exporter,
            _hosted(_flag_rule(), _unasked_escalate(), _DEFAULTS),
            {"query": "FLAG"},
        )

        assert run.one(SpanType.GUARDRAIL_ACTION).name == "Escalate"
