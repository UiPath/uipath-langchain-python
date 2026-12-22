"""A guardrail check that gives no verdict ends a coded agent's run.

The service failing, or answering without a verdict, used to log and let the
content through (AL-754 item 2). Low-code agents end the run in both cases.
"""

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from uipath.core.guardrails import (
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    GuardrailExecutionStage,
    LogAction,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.guardrails import EscalateAction
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import UiPathPIIDetectionMiddleware
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.models import PIIDetectionEntity

_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason="flagged"
)

_Check = tuple[GuardrailScope, GuardrailExecutionStage]
_PRE, _POST = GuardrailExecutionStage.PRE, GuardrailExecutionStage.POST

# check point -> (model calls, tool runs) that happened before it
_CHECKS: dict[_Check, tuple[int, int]] = {
    (GuardrailScope.AGENT, _PRE): (0, 0),
    (GuardrailScope.LLM, _PRE): (0, 0),
    (GuardrailScope.LLM, _POST): (1, 0),
    (GuardrailScope.TOOL, _PRE): (1, 0),
    (GuardrailScope.TOOL, _POST): (1, 1),
    (GuardrailScope.AGENT, _POST): (2, 1),
}
_CHECK_IDS = [f"{scope.value}-{stage.value}" for scope, stage in _CHECKS]

_REQUEST = httpx.Request("POST", "https://cloud.example/guardrails/validate")


def _http_error(status: int) -> EnrichedException:
    response = httpx.Response(status, request=_REQUEST, text="server error")
    return EnrichedException(
        httpx.HTTPStatusError(f"HTTP {status}", request=_REQUEST, response=response)
    )


_ERRORS: dict[str, Callable[[], Exception]] = {
    "runtime-error": lambda: RuntimeError("boom"),
    "http-503": lambda: _http_error(503),
    "read-timeout": lambda: httpx.ReadTimeout("read timeout", request=_REQUEST),
}


class _Model(GenericFakeChatModel):
    model_name: str = "test-model"
    calls: list[str] = []

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(str(messages[-1].content))
        return super()._generate(messages, *args, **kwargs)


class _RaisingAction(GuardrailAction):
    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        raise RuntimeError("action boom")


class _Run:
    """A two-turn agent: the model calls ``lookup``, then answers."""

    def __init__(self, action: GuardrailAction) -> None:
        self.tool_runs: list[str] = []
        self.model = _Model(
            messages=iter(
                [
                    AIMessage(
                        content="looking it up",
                        tool_calls=[
                            {"name": "lookup", "args": {"query": "x"}, "id": "c1"}
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        self.model.calls = []

        def lookup(query: str) -> str:
            self.tool_runs.append(query)
            return f"result for {query}"

        self.graph = create_agent(
            model=self.model,
            tools=[
                StructuredTool.from_function(
                    func=lookup, name="lookup", description="Look something up."
                )
            ],
            middleware=list(
                UiPathPIIDetectionMiddleware(
                    scopes=[
                        GuardrailScope.AGENT,
                        GuardrailScope.LLM,
                        GuardrailScope.TOOL,
                    ],
                    action=action,
                    entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL, 0.5)],
                    tools=["lookup"],
                    name="pii",
                )
            ),
        )

    def start(self) -> dict[str, Any]:
        return asyncio.run(
            self.graph.ainvoke({"messages": [{"role": "user", "content": "hi"}]})
        )


def _service(
    monkeypatch: pytest.MonkeyPatch,
    check: _Check | None,
    outcome: Callable[[], Any],
) -> None:
    """Fake guardrail service: ``outcome()`` at ``check``, a pass anywhere else."""
    evaluating: list[_Check] = []
    real = BuiltInGuardrailMiddlewareMixin._evaluate_guardrail

    def spy(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        evaluating[:] = [(enforcement.scope, enforcement.stage)]
        return real(self, input_data, attachments, enforcement=enforcement)

    def evaluate(input_data: Any, guardrail: Any, **options: Any) -> Any:
        if evaluating != [check]:
            return _PASSED
        result = outcome()
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", spy)
    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin,
        "_get_uipath",
        lambda self: SimpleNamespace(
            guardrails=SimpleNamespace(evaluate_guardrail=evaluate)
        ),
    )


def _code(error: AgentRuntimeError) -> str:
    return error.error_info.code


def test_a_run_with_passing_checks_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    _service(monkeypatch, None, lambda: _PASSED)
    run = _Run(BlockAction())

    result = run.start()

    assert result["messages"][-1].content == "done"
    assert (len(run.model.calls), len(run.tool_runs)) == (2, 1)


@pytest.mark.parametrize(
    "action",
    [BlockAction(), LogAction(), EscalateAction(app_name="Review")],
    ids=["block", "log", "escalate"],
)
@pytest.mark.parametrize("error", list(_ERRORS))
@pytest.mark.parametrize("check", list(_CHECKS), ids=_CHECK_IDS)
def test_a_service_error_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
    check: _Check,
    error: str,
    action: GuardrailAction,
) -> None:
    _service(monkeypatch, check, _ERRORS[error])
    run = _Run(action)

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert _code(exc_info.value) == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert "'pii'" in exc_info.value.error_info.detail
    model_calls, tool_runs = _CHECKS[check]
    assert len(run.model.calls) == model_calls
    assert len(run.tool_runs) == tool_runs


def test_a_service_error_keeps_its_http_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _service(monkeypatch, (GuardrailScope.AGENT, _PRE), lambda: _http_error(503))

    run = _Run(BlockAction())

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert exc_info.value.error_info.status == 503
    assert isinstance(exc_info.value.__cause__, EnrichedException)


@pytest.mark.parametrize(
    "result_type",
    [
        GuardrailValidationResultType.ENTITLEMENTS_MISSING,
        GuardrailValidationResultType.FEATURE_DISABLED,
    ],
    ids=lambda t: t.value,
)
@pytest.mark.parametrize("check", list(_CHECKS), ids=_CHECK_IDS)
def test_a_result_without_a_verdict_ends_the_run_as_on_low_code(
    monkeypatch: pytest.MonkeyPatch,
    check: _Check,
    result_type: GuardrailValidationResultType,
) -> None:
    _service(
        monkeypatch,
        check,
        lambda: GuardrailValidationResult(result=result_type, reason="not licensed"),
    )
    run = _Run(LogAction())

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    info = exc_info.value.error_info
    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.title == "Guardrail validation error"
    assert "not licensed" in info.detail
    model_calls, tool_runs = _CHECKS[check]
    assert len(run.model.calls) == model_calls
    assert len(run.tool_runs) == tool_runs


@pytest.mark.parametrize("check", list(_CHECKS), ids=_CHECK_IDS)
def test_an_action_error_ends_the_run_unchanged(
    monkeypatch: pytest.MonkeyPatch, check: _Check
) -> None:
    _service(monkeypatch, check, lambda: _FAILED)
    run = _Run(_RaisingAction())

    with pytest.raises(RuntimeError, match="action boom"):
        run.start()

    model_calls, tool_runs = _CHECKS[check]
    assert len(run.model.calls) == model_calls
    assert len(run.tool_runs) == tool_runs


def _middleware(action: GuardrailAction | None = None) -> Any:
    return UiPathPIIDetectionMiddleware(
        scopes=[GuardrailScope.AGENT],
        action=action or BlockAction(),
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL, 0.5)],
        name="pii",
    )


def test_evaluate_guardrail_turns_a_service_error_into_a_guardrail_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _service(monkeypatch, (GuardrailScope.AGENT, _PRE), lambda: _http_error(503))
    middleware = _middleware()
    enforcement = middleware._enforcement(GuardrailScope.AGENT, _PRE)

    with pytest.raises(AgentRuntimeError) as exc_info:
        middleware._evaluate_guardrail("a@b.com", enforcement=enforcement)

    info = exc_info.value.error_info
    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert info.category == UiPathErrorCategory.SYSTEM
    assert info.status == 503
    assert "'pii'" in info.detail
    assert isinstance(exc_info.value.__cause__, EnrichedException)


def test_evaluate_guardrail_ends_the_run_when_the_client_cannot_be_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_client(self: Any) -> Any:
        raise ValueError("UIPATH_URL is not set")

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_get_uipath", no_client)

    middleware = _middleware()

    with pytest.raises(AgentRuntimeError) as exc_info:
        middleware._evaluate_guardrail("a@b.com")

    assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert "UIPATH_URL is not set" in exc_info.value.error_info.detail


class _RecordingAction(GuardrailAction):
    def __init__(self) -> None:
        self.calls = 0

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        self.calls += 1
        return None


@pytest.mark.parametrize(
    "result_type",
    [
        GuardrailValidationResultType.ENTITLEMENTS_MISSING,
        GuardrailValidationResultType.FEATURE_DISABLED,
    ],
    ids=lambda t: t.value,
)
def test_handle_validation_result_ends_the_run_without_a_verdict(
    result_type: GuardrailValidationResultType,
) -> None:
    action = _RecordingAction()
    middleware = _middleware(action)
    result = GuardrailValidationResult(result=result_type, reason="not licensed")

    with pytest.raises(AgentRuntimeError) as exc_info:
        middleware._handle_validation_result(result, "a@b.com")

    assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert action.calls == 0


@pytest.mark.parametrize(
    ("result", "calls"), [(_PASSED, 0), (_FAILED, 1)], ids=["passed", "failed"]
)
def test_handle_validation_result_runs_the_action_only_on_a_failure(
    result: GuardrailValidationResult, calls: int
) -> None:
    action = _RecordingAction()

    assert _middleware(action)._handle_validation_result(result, "a@b.com") is None

    assert action.calls == calls


def test_an_error_without_a_message_is_named_by_its_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _service(
        monkeypatch,
        (GuardrailScope.AGENT, _PRE),
        lambda: httpx.ReadTimeout("", request=_REQUEST),
    )

    run = _Run(BlockAction())

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert exc_info.value.error_info.detail.endswith(
        "Guardrail 'pii' could not be evaluated: ReadTimeout"
    )


def test_a_raw_http_error_keeps_its_status(monkeypatch: pytest.MonkeyPatch) -> None:
    response = httpx.Response(502, request=_REQUEST)
    _service(
        monkeypatch,
        (GuardrailScope.AGENT, _PRE),
        lambda: httpx.HTTPStatusError(
            "bad gateway", request=_REQUEST, response=response
        ),
    )

    run = _Run(BlockAction())

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert exc_info.value.error_info.status == 502


def test_an_output_check_error_survives_the_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _service(monkeypatch, (GuardrailScope.LLM, _POST), lambda: _http_error(503))
    run = _Run(BlockAction())
    run.graph.checkpointer = InMemorySaver()
    invocation = run.graph.ainvoke(
        {"messages": [{"role": "user", "content": "hi"}]},
        config={"configurable": {"thread_id": "t"}},
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        asyncio.run(invocation)

    info = exc_info.value.error_info
    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert info.status == 503
    assert info.category == UiPathErrorCategory.SYSTEM
    assert info.detail.count("could not be evaluated") == 1
    assert (len(run.model.calls), len(run.tool_runs)) == (1, 0)


_PNG = "iVBORw0KGgo="


class _InlineFileRun:
    """An agent whose LLM input check asks for files, and a service that counts."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        detection_scope: str,
        action: GuardrailAction,
        tool_result: list[dict[str, Any]],
    ) -> None:
        self.evaluations: list[Any] = []
        self.model = _Model(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "screenshot", "args": {}, "id": "c1"}],
                    ),
                    AIMessage(content="Image received."),
                ]
            )
        )
        self.model.calls = []

        def evaluate(input_data: Any, guardrail: Any, **options: Any) -> Any:
            self.evaluations.append(input_data)
            return _PASSED

        monkeypatch.setattr(
            BuiltInGuardrailMiddlewareMixin,
            "_get_uipath",
            lambda self: SimpleNamespace(
                guardrails=SimpleNamespace(evaluate_guardrail=evaluate)
            ),
        )
        self.graph = create_agent(
            model=self.model,
            tools=[
                StructuredTool.from_function(
                    func=lambda: tool_result,
                    name="screenshot",
                    description="Take a screenshot.",
                )
            ],
            middleware=list(
                UiPathPIIDetectionMiddleware(
                    scopes=[GuardrailScope.LLM],
                    stage=_PRE,
                    action=action,
                    entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL, 0.5)],
                    detection_scope=detection_scope,
                    name="pii",
                )
            ),
        )

    def start(self, content: Any) -> dict[str, Any]:
        return asyncio.run(
            self.graph.ainvoke({"messages": [{"role": "user", "content": content}]})
        )


def _assert_could_not_check(error: AgentRuntimeError) -> None:
    info = error.error_info
    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert info.title == "The guardrail could not check an inline file"
    assert info.category == UiPathErrorCategory.USER
    assert "'pii'" in info.detail


@pytest.mark.parametrize(
    "action",
    [BlockAction(), LogAction(), EscalateAction(app_name="Review")],
    ids=["block", "log", "escalate"],
)
def test_an_inline_image_ends_the_run_before_the_model_reads_it(
    monkeypatch: pytest.MonkeyPatch, action: GuardrailAction
) -> None:
    run = _InlineFileRun(monkeypatch, "Files", action, [])
    image = {"type": "image", "base64": _PNG, "mime_type": "image/png"}

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start([image])

    _assert_could_not_check(exc_info.value)
    assert (len(run.model.calls), len(run.evaluations)) == (0, 0)


def test_an_image_a_tool_returned_ends_the_run_before_the_next_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = {"type": "image", "data": _PNG, "mimeType": "image/png"}
    run = _InlineFileRun(monkeypatch, "Both", BlockAction(), [image])

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start("Take a screenshot.")

    _assert_could_not_check(exc_info.value)
    assert len(run.model.calls) == 1
    assert run.evaluations == ['{"User prompt": "Take a screenshot."}']
