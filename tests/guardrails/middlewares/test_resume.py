"""An action that pauses the run acts in a node of its own, after its check.

On resume LangGraph runs the paused node again from its first line. When the
check ran in that node, it was evaluated again: a check that passed the second
time skipped the reviewer's Reject, and a tool result checked inside the tool's
task made the tool run again (AL-724, AL-754 items 3 and 4). The fake service
fails a check only the first time it is asked, so a check evaluated again on
resume would let the run through.
"""

import asyncio
import json
import operator
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Annotated, Any, ClassVar, NotRequired
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from uipath.core.guardrails import (
    GuardrailScope,
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.action_center.tasks import Task
from uipath.platform.common import CreateTask
from uipath.platform.guardrails import DetectionScope, GuardrailAttachment
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException

from uipath_langchain._utils._attachments import (
    ATTACHMENT_ID_EXTRA,
    ATTACHMENT_MIME_TYPE_EXTRA,
    ATTACHMENT_NAME_EXTRA,
    render_attachments_block,
)
from uipath_langchain._utils.durable_interrupt import durable_interrupt
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.guardrails import (
    BlockAction,
    EscalateAction,
    GuardrailAction,
    GuardrailExecutionStage,
    LogAction,
)
from uipath_langchain.guardrails import escalate_action as escalate_module
from uipath_langchain.guardrails.enums import PIIDetectionEntityType
from uipath_langchain.guardrails.middlewares import (
    UiPathPIIDetectionMiddleware,
    _base,
    _grouping,
    _held_results,
    _review_spans,
    _tool_args,
    _verdicts,
)
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)
from uipath_langchain.guardrails.middlewares._utils import (
    create_modified_tool_request,
)
from uipath_langchain.guardrails.models import PIIDetectionEntity

from ...agent.attachments.fake_uploads import inline_image, patch_uploads
from ._reviews import ReviewTracker, tracking_reviews

_PRE, _POST = GuardrailExecutionStage.PRE, GuardrailExecutionStage.POST
_AGENT, _LLM, _TOOL = GuardrailScope.AGENT, GuardrailScope.LLM, GuardrailScope.TOOL
_APPROVE = Task(action="Approve", data={})
_REJECT = Task(action="Reject", data={"Reason": "reviewer said no"})
_VIOLATION = AgentRuntimeError.full_code(
    AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
)


@dataclass
class _Service:
    """The guardrail service, which fails a check only the first time.

    A guardrail in ``failing`` fails its first check; one in ``failing_each``
    fails the first check of each new text.
    """

    failing: set[str] = field(default_factory=set)
    failing_each: set[str] = field(default_factory=set)
    flag_words: dict[str, list[str]] = field(default_factory=dict)
    calls: list[tuple[str, str, str]] = field(default_factory=list)
    files: dict[str, list[list[str]]] = field(default_factory=dict)

    def count(self, name: str) -> int:
        return sum(1 for called, _, _ in self.calls if called == name)

    def texts(self, name: str) -> list[str]:
        return [text for called, _, text in self.calls if called == name]

    def verdict(
        self,
        guardrail: BuiltInGuardrailMiddlewareMixin,
        payload: Any,
        stage: Any,
        attachments: Any = None,
    ) -> GuardrailValidationResult:
        name, text = guardrail._name, str(payload)
        self.files.setdefault(name, []).append(
            [str(getattr(file, "id", file)) for file in attachments or []]
        )
        first = (
            (name in self.failing and self.count(name) == 0)
            or (name in self.failing_each and text not in self.texts(name))
            or any(word in text for word in self.flag_words.get(name, []))
        )
        self.calls.append((guardrail._name, str(stage), str(payload)))
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if first
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if first else "",
        )


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> _Service:
    fake = _Service()

    def verdict_for(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        return fake.verdict(
            self, input_data, getattr(enforcement, "stage", None), attachments
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_verdict_for", verdict_for)
    return fake


@pytest.fixture(autouse=True)
def _no_platform_config() -> Iterator[None]:
    config = SimpleNamespace(tenant_name=None, base_url=None)
    with patch.object(escalate_module, "UiPathConfig", config):
        yield


class _Model(GenericFakeChatModel):
    """Scripted answers; keeps the messages of every call."""

    model_name: str = "test-model"
    seen: list[list[BaseMessage]] = []

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _model(*script: AIMessage) -> _Model:
    model = _Model(messages=iter([*script, *[AIMessage("all done")] * 5]))
    model.seen = []
    return model


def _call(query: str, call_id: str, name: str = "lookup") -> dict[str, Any]:
    return {"name": name, "args": {"query": query}, "id": call_id}


def _lookup(runs: list[str], return_direct: bool = False) -> BaseTool:
    def lookup(query: str) -> str:
        runs.append(query)
        return f"result for {query}"

    return StructuredTool.from_function(
        func=lookup, name="lookup", description="x", return_direct=return_direct
    )


def _escalating(
    name: str,
    scope: GuardrailScope,
    stage: GuardrailExecutionStage,
    tools: list[str] | None = None,
) -> list[Any]:
    return list(
        UiPathPIIDetectionMiddleware(
            name=name,
            scopes=[scope],
            action=EscalateAction(app_name="app", app_folder_path="Shared"),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            tools=tools or (["lookup"] if scope == _TOOL else None),
            stage=stage,
        )
    )


class _Run:
    """One thread, resumed the way the UiPath runtime does: answers by interrupt id."""

    def __init__(
        self,
        model: _Model,
        tools: list[BaseTool],
        middleware: list[Any],
        state_schema: Any = None,
    ) -> None:
        self.model = model
        self.graph = create_agent(
            model,
            tools=tools,
            middleware=middleware,
            state_schema=state_schema,
            checkpointer=InMemorySaver(),
        )
        self.config: Any = {"configurable": {"thread_id": str(uuid4())}}

    def start(self, text: str = "mail a@b.com") -> dict[str, Any]:
        return asyncio.run(
            self.graph.ainvoke({"messages": [HumanMessage(text)]}, self.config)
        )

    def pending(self) -> list[Any]:
        state = self.graph.get_state(self.config, subgraphs=True)
        found = {i.id: i for i in state.interrupts}
        for task in state.tasks:
            found.update({i.id: i for i in task.interrupts})
        return list(found.values())

    def answer(self, value: Any) -> dict[str, Any]:
        (pending,) = self.pending()
        invocation = self.graph.ainvoke(
            Command(resume={pending.id: value}), self.config
        )
        return asyncio.run(invocation)

    def values(self) -> dict[str, Any]:
        return dict(self.graph.get_state(self.config).values)

    def messages(self) -> list[BaseMessage]:
        return list(self.values()["messages"])

    def read_by_model(self) -> str:
        return " ".join(str(m.content) for call in self.model.seen for m in call)

    def reviews(self) -> list[tuple[str, str]]:
        """The pending reviews: (guardrail, content shown to the reviewer)."""
        return [
            (i.value.data["GuardrailName"], i.value.data["Outputs"])
            for i in self.pending()
        ]

    def stored_results(self) -> list[Any]:
        return [m.content for m in self.messages() if isinstance(m, ToolMessage)]


_STAGES = {
    # check point -> (model calls, tool runs) before it pauses
    (_AGENT, _PRE): (0, 0),
    (_LLM, _PRE): (0, 0),
    (_LLM, _POST): (1, 0),
    (_TOOL, _PRE): (1, 0),
    (_TOOL, _POST): (1, 1),
    (_AGENT, _POST): (2, 1),
}
_STAGE_IDS = [f"{scope.value}-{stage.value}" for scope, stage in _STAGES]


def _two_turns(service: _Service, scope: Any, stage: Any) -> tuple[_Run, list[str]]:
    service.failing = {"pii"}
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_lookup(runs)],
        _escalating("pii", scope, stage),
    )
    return run, runs


@pytest.mark.parametrize(("scope", "stage"), list(_STAGES), ids=_STAGE_IDS)
def test_a_reject_ends_the_run_though_the_check_would_pass_on_resume(
    service: _Service, scope: GuardrailScope, stage: GuardrailExecutionStage
) -> None:
    run, runs = _two_turns(service, scope, stage)
    run.start()
    assert len(run.pending()) == 1
    model_calls, tool_runs = _STAGES[(scope, stage)]

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.answer(_REJECT)

    assert exc_info.value.error_info.code == _VIOLATION
    assert service.count("pii") == 1
    assert len(run.model.seen) == model_calls
    assert len(runs) == tool_runs


@pytest.mark.parametrize(("scope", "stage"), list(_STAGES), ids=_STAGE_IDS)
def test_an_approval_continues_without_checking_again_or_running_twice(
    service: _Service, scope: GuardrailScope, stage: GuardrailExecutionStage
) -> None:
    run, runs = _two_turns(service, scope, stage)
    run.start()

    done = run.answer(_APPROVE)

    assert "__interrupt__" not in done
    assert done["messages"][-1].content == "all done"
    assert runs == ["a@b.com"]
    assert len(run.model.seen) == 2


@pytest.mark.parametrize(("scope", "stage"), list(_STAGES), ids=_STAGE_IDS)
def test_a_paused_check_is_evaluated_once(
    service: _Service, scope: GuardrailScope, stage: GuardrailExecutionStage
) -> None:
    run, _ = _two_turns(service, scope, stage)
    run.start()
    (paused,) = service.texts("pii")

    run.answer(_APPROVE)

    assert service.texts("pii").count(paused) == 1


def test_an_edited_tool_call_is_what_the_tool_and_the_model_get(
    service: _Service,
) -> None:
    run, runs = _two_turns(service, _TOOL, _PRE)
    run.start()

    run.answer(
        Task(action="Approve", data={"ReviewedInputs": json.dumps({"query": "x"})})
    )

    assert runs == ["x"]
    call_message = next(m for m in run.messages() if isinstance(m, AIMessage))
    assert call_message.tool_calls[0]["args"] == {"query": "x"}


def test_an_edited_tool_result_is_what_the_model_reads(service: _Service) -> None:
    run, runs = _two_turns(service, _TOOL, _POST)
    run.start()

    run.answer(
        Task(
            action="Approve", data={"ReviewedOutputs": json.dumps({"output": "hidden"})}
        )
    )

    assert runs == ["a@b.com"]
    read = [m.content for m in run.model.seen[1] if isinstance(m, ToolMessage)]
    assert read == ["hidden"]
    stored = [m.content for m in run.messages() if isinstance(m, ToolMessage)]
    assert stored == ["hidden"]


def test_an_edited_agent_input_is_what_the_model_reads_and_keeps(
    service: _Service,
) -> None:
    run, _ = _two_turns(service, _AGENT, _PRE)
    run.start()

    run.answer(Task(action="Approve", data={"ReviewedInputs": "mail someone"}))

    assert run.model.seen[0][0].content == "mail someone"
    assert run.messages()[0].content == "mail someone"


_CV = GuardrailAttachment(
    id="7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10",
    file_name="cv.pdf",
    mime_type="application/pdf",
)


@pytest.fixture
def sent_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every check is sent the CV."""
    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin,
        "_attachments_for",
        lambda self, **kwargs: [_CV],
    )


def _flagged_field(run: _Run, stage: GuardrailExecutionStage) -> Any:
    (pending,) = run.pending()
    return json.loads(pending.value.data["Inputs" if stage == _PRE else "Outputs"])


@pytest.mark.usefixtures("sent_files")
@pytest.mark.parametrize(("scope", "stage"), list(_STAGES), ids=_STAGE_IDS)
def test_a_task_lists_the_files_its_check_was_sent(
    service: _Service, scope: GuardrailScope, stage: GuardrailExecutionStage
) -> None:
    run, _ = _two_turns(service, scope, stage)
    run.start()

    shown = _flagged_field(run, stage)

    assert shown["Files"] == {"cv.pdf": ""}
    assert shown.keys() == {"Files", "Input" if stage == _PRE else "Output"}
    assert service.files["pii"][0] == [_CV.id]


@pytest.mark.usefixtures("sent_files")
@pytest.mark.parametrize(("scope", "stage"), list(_STAGES), ids=_STAGE_IDS)
def test_an_approval_of_the_task_as_shown_with_files_edits_nothing(
    service: _Service, scope: GuardrailScope, stage: GuardrailExecutionStage
) -> None:
    run, runs = _two_turns(service, scope, stage)
    run.start()
    (pending,) = run.pending()
    data = pending.value.data
    field = "ReviewedInputs" if stage == _PRE else "ReviewedOutputs"

    done = run.answer(
        Task(
            action="Approve",
            data={field: data["Inputs" if stage == _PRE else "Outputs"]},
        )
    )

    assert done["messages"][-1].content == "all done"
    assert runs == ["a@b.com"]
    assert run.messages()[0].content == "mail a@b.com"


@pytest.mark.usefixtures("sent_files")
def test_an_edited_tool_call_listed_with_files_is_what_the_tool_gets(
    service: _Service,
) -> None:
    run, runs = _two_turns(service, _TOOL, _PRE)
    run.start()
    edited = {"Files": {"cv.pdf": "https://elsewhere"}, "Input": {"query": "x"}}

    run.answer(Task(action="Approve", data={"ReviewedInputs": json.dumps(edited)}))

    assert runs == ["x"]


@pytest.mark.usefixtures("sent_files")
def test_an_edited_agent_input_listed_with_files_is_what_the_model_reads(
    service: _Service,
) -> None:
    run, _ = _two_turns(service, _AGENT, _PRE)
    run.start()
    edited = {"Files": {"cv.pdf": ""}, "Input": "mail someone"}

    run.answer(Task(action="Approve", data={"ReviewedInputs": json.dumps(edited)}))

    assert run.model.seen[0][0].content == "mail someone"


def _files(count: int) -> list[str]:
    return [str(uuid4()) for _ in range(count)]


def _holding(text: str, ids: list[str]) -> str:
    """``text`` with the files ``ids`` attached."""
    files = [
        {"id": key, "full_name": f"{i}.pdf", "mime_type": "application/pdf"}
        for i, key in enumerate(ids)
    ]
    return f"{text} {render_attachments_block(files)}"


def _llm_input_check(action: GuardrailAction) -> UiPathPIIDetectionMiddleware:
    return UiPathPIIDetectionMiddleware(
        name="pii",
        scopes=[_LLM],
        action=action,
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        stage=_PRE,
        detection_scope=DetectionScope.BOTH,
    )


_INPUT_ACTIONS = {
    "log": LogAction(),
    "block": BlockAction(),
    "escalate": EscalateAction(app_name="app", app_folder_path="Shared"),
}


@pytest.mark.parametrize("action", list(_INPUT_ACTIONS))
def test_an_llm_input_check_sends_each_held_file_once(
    service: _Service, action: str
) -> None:
    """The check records what it sent in the state, on every path: in the model
    call (Log), in the node before it (Block) and, once approved, in the node of
    its review (Escalate)."""
    service.failing = set() if action == "block" else {"pii"}
    middleware = _llm_input_check(_INPUT_ACTIONS[action])
    hook = middleware._files_sent_key
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("x", "c1")])),
        [_lookup([])],
        list(middleware),
    )
    (cv,) = _files(1)

    run.start(_holding("mail a@b.com", [cv]))
    if action == "escalate":
        assert not run.values().get(_verdicts._FILES_SENT_KEY)
        run.answer(_APPROVE)

    assert run.messages()[-1].content == "all done"
    assert service.files["pii"] == [[cv], []]
    assert run.values()[_verdicts._FILES_SENT_KEY] == {hook: [cv]}


def test_an_approved_check_that_could_not_run_records_no_file(
    service: _Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer let the run go on, but the service read nothing."""
    service.failing = {"pii"}
    verdict = service.verdict

    def unchecked(*args: Any, **kwargs: Any) -> GuardrailValidationResult:
        result = verdict(*args, **kwargs)
        if result.result == GuardrailValidationResultType.PASSED:
            return result
        error = GuardrailValidationErrorType.RATE_LIMIT_EXCEEDED
        return result.model_copy(update={"error_type": error})

    monkeypatch.setattr(service, "verdict", unchecked)
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("x", "c1")])),
        [_lookup([])],
        list(_llm_input_check(_INPUT_ACTIONS["escalate"])),
    )
    (cv,) = _files(1)

    run.start(_holding("mail a@b.com", [cv]))
    run.answer(_APPROVE)

    assert service.files["pii"] == [[cv], [cv]]


def test_a_file_a_reviewer_rejected_is_sent_again_on_the_next_run(
    service: _Service,
) -> None:
    """Only a file its check let through counts as sent."""
    service.failing = {"pii"}
    run = _Run(_model(), [], list(_llm_input_check(_INPUT_ACTIONS["escalate"])))
    (cv,) = _files(1)
    run.start(_holding("mail a@b.com", [cv]))
    with pytest.raises(AgentRuntimeError):
        run.answer(_REJECT)

    run.start("again")

    assert service.files["pii"] == [[cv], [cv]]


def test_an_approved_llm_input_check_sends_the_files_past_five_next(
    service: _Service,
) -> None:
    """The action's node records no file its check didn't send."""
    service.failing = {"pii"}
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("x", "c1")])),
        [_lookup([])],
        list(_llm_input_check(_INPUT_ACTIONS["escalate"])),
    )
    held = _files(7)

    run.start(_holding("mail a@b.com", held))
    run.answer(_APPROVE)

    assert service.files["pii"] == [held[:5], held[5:]]


def test_a_review_of_a_text_only_retry_records_no_file(
    service: _Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service rejected the files, so the check read the text alone."""
    service.failing = {"pii"}
    evaluate = BuiltInGuardrailMiddlewareMixin._verdict_for

    def text_only(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        _base._files_not_sent()
        return evaluate(self, input_data, None, enforcement=enforcement)

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_verdict_for", text_only)
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("x", "c1")])),
        [_lookup([])],
        list(_llm_input_check(_INPUT_ACTIONS["escalate"])),
    )

    run.start(_holding("mail a@b.com", _files(1)))
    run.answer(_APPROVE)

    assert len(service.texts("pii")) == 2
    assert not run.values().get(_verdicts._FILES_SENT_KEY)


def test_a_review_of_files_alone_runs_its_action(service: _Service) -> None:
    """The action's node acts on the files its check sent, which the record holds."""
    service.failing = {"pii"}
    run = _Run(_model(), [], list(_llm_input_check(_INPUT_ACTIONS["escalate"])))
    (cv,) = _files(1)
    extras = {
        ATTACHMENT_ID_EXTRA: cv,
        ATTACHMENT_NAME_EXTRA: "cv.pdf",
        ATTACHMENT_MIME_TYPE_EXTRA: "application/pdf",
    }
    block = {"type": "file", "base64": "JVBERi0=", "mime_type": "application/pdf"}
    message = HumanMessage(content=[{**block, "extras": extras}])

    asyncio.run(run.graph.ainvoke({"messages": [message]}, run.config))
    (pending,) = run.pending()
    done = run.answer(_APPROVE)

    assert json.loads(pending.value.data["Inputs"])["Files"] == {"cv.pdf": ""}
    assert done["messages"][-1].content == "all done"
    assert service.files["pii"] == [[cv]]


def test_a_review_of_an_inline_image_acts_on_its_upload(
    service: _Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The action's node gets the uploaded file, and uploads and checks nothing."""
    uploads = patch_uploads(monkeypatch)
    service.failing = {"pii"}
    middleware = _llm_input_check(_INPUT_ACTIONS["escalate"])
    run = _Run(_model(), [], list(middleware))
    message = HumanMessage(content=[inline_image()])

    asyncio.run(run.graph.ainvoke({"messages": [message]}, run.config))
    (pending,) = run.pending()
    [(name, _)] = uploads.files
    assert json.loads(pending.value.data["Inputs"])["Files"] == {name: ""}
    assert not run.values().get(_verdicts._FILES_SENT_KEY)

    # Resumed in another process, which remembers no upload.
    monkeypatch.setenv("UIPATH_JOB_KEY", str(uuid4()))
    done = run.answer(_APPROVE)

    assert done["messages"][-1].content == "all done"
    assert len(uploads.files) == 1
    assert service.files["pii"] == [uploads.ids]
    assert run.values()[_verdicts._FILES_SENT_KEY] == {
        middleware._files_sent_key: uploads.ids
    }


def test_an_llm_input_check_reads_the_inline_image_of_a_held_result(
    service: _Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The result waits for its review out of the messages; the check reads it as
    the model will."""
    uploads = patch_uploads(monkeypatch)
    service.failing = {"review"}

    def lookup(query: str) -> list[Any]:
        return [{"type": "text", "text": "a@b.com"}, inline_image()]

    tool = StructuredTool.from_function(func=lookup, name="lookup", description="x")
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("x", "c1")])),
        [tool],
        [
            *_llm_input_check(_INPUT_ACTIONS["block"]),
            *_escalating("review", _TOOL, _POST),
        ],
    )

    run.start()
    run.answer(_APPROVE)

    assert service.files["pii"] == [[], uploads.ids]
    assert len(uploads.files) == 1


def test_parallel_tool_results_are_reviewed_in_turn_and_each_tool_runs_once(
    service: _Service,
) -> None:
    service.failing_each = {"pii"}
    runs: list[str] = []
    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[_call("a@b.com", "c1"), _call("c@d.com", "c2")],
            )
        ),
        [_lookup(runs)],
        _escalating("pii", _TOOL, _POST),
    )
    run.start()
    assert sorted(runs) == ["a@b.com", "c@d.com"]

    first = run.pending()
    run.answer(_APPROVE)
    second = run.pending()
    done = run.answer(_APPROVE)

    assert len(first) == len(second) == 1
    assert first[0].id != second[0].id
    assert sorted(runs) == ["a@b.com", "c@d.com"]
    assert done["messages"][-1].content == "all done"
    assert service.count("pii") == 2


def test_two_guardrails_on_one_tool_call_each_read_their_own_answer(
    service: _Service,
) -> None:
    service.failing = {"first", "second"}
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_lookup(runs)],
        [*_escalating("first", _TOOL, _PRE), *_escalating("second", _TOOL, _PRE)],
    )
    run.start()
    # After the model, hooks run in reverse list order: "second" reviews first.
    run.answer(_APPROVE)

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.answer(_REJECT)

    assert exc_info.value.error_info.title == "Guardrail [first] escalation rejected"
    assert (service.count("first"), service.count("second")) == (1, 1)
    assert runs == []


class _SuspendingTool:
    """Like the escalation tool: a ``durable_interrupt`` body creates a task."""

    def __init__(self) -> None:
        self.tasks_created = 0
        self.answers: list[Any] = []

    def tool(self) -> BaseTool:
        @durable_interrupt
        async def create_task(query: str) -> CreateTask:
            self.tasks_created += 1
            return CreateTask(title=f"task {query}", app_name="Tool.App")

        async def ask_human(query: str) -> str:
            answer = await create_task(query)
            self.answers.append(answer)
            return "answered"

        return StructuredTool.from_function(
            coroutine=ask_human, name="ask_human", description="x"
        )


def test_a_tool_that_suspends_still_creates_its_own_task_after_a_review(
    service: _Service,
) -> None:
    service.failing = {"pii"}
    suspending = _SuspendingTool()
    run = _Run(
        _model(AIMessage("asking", tool_calls=[_call("a@b.com", "c1", "ask_human")])),
        [suspending.tool()],
        _escalating("pii", _TOOL, _PRE, tools=["ask_human"]),
    )
    run.start()
    run.answer(_APPROVE)

    (tool_task,) = run.pending()
    run.answer(Task(action="Done", data={}))

    assert isinstance(tool_task.value, CreateTask)
    assert suspending.tasks_created == 1
    assert [getattr(a, "action", a) for a in suspending.answers] == ["Done"]


def test_an_outer_output_check_reviews_the_answer_the_inner_one_approved(
    service: _Service,
) -> None:
    service.failing = {"outer", "inner"}
    run = _Run(
        _model(AIMessage("mail a@b.com")),
        [],
        [*_escalating("outer", _LLM, _POST), *_escalating("inner", _LLM, _POST)],
    )
    run.start()
    # The inner check runs first, after the model.
    run.answer(Task(action="Approve", data={"ReviewedOutputs": "mail someone"}))

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.answer(_REJECT)

    assert exc_info.value.error_info.title == "Guardrail [outer] escalation rejected"
    assert service.texts("inner") == ["mail a@b.com"]
    assert service.texts("outer") == ["mail someone"]


def _blocking(name: str, scope: GuardrailScope, stage: Any) -> list[Any]:
    return list(
        UiPathPIIDetectionMiddleware(
            name=name,
            scopes=[scope],
            action=BlockAction(),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            stage=stage,
        )
    )


@pytest.mark.parametrize(
    ("reviewed", "blocked"),
    [("the secret", True), ("nothing to hide", False)],
    ids=["edit-flagged", "edit-passes"],
)
def test_a_block_listed_first_checks_the_answer_an_escalation_approved(
    service: _Service, reviewed: str, blocked: bool
) -> None:
    service.failing = {"inner"}
    service.flag_words = {"outer": ["secret"]}
    run = _Run(
        _model(AIMessage("mail a@b.com")),
        [],
        [*_blocking("outer", _LLM, _POST), *_escalating("inner", _LLM, _POST)],
    )
    run.start()
    approve = Task(action="Approve", data={"ReviewedOutputs": reviewed})

    if blocked:
        with pytest.raises(AgentRuntimeError) as exc_info:
            run.answer(approve)
        assert exc_info.value.error_info.code == _VIOLATION
    else:
        done = run.answer(approve)
        assert done["messages"][-1].content == reviewed
    assert service.texts("inner") == ["mail a@b.com"]
    assert service.texts("outer") == [reviewed]


class _Opened(SpanProcessor):
    def __init__(self) -> None:
        self.spans: list[Any] = []

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        self.spans.append(span)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[TracerProvider]:
    monkeypatch.setattr(_grouping, "_state", _grouping._GroupingState())
    provider = TracerProvider()
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    yield provider
    provider.shutdown()


@pytest.fixture
def spans(provider: TracerProvider) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def opened(provider: TracerProvider) -> list[Any]:
    processor = _Opened()
    provider.add_span_processor(processor)
    return processor.spans


def _named(spans: Any, name: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name == name]


def _review_tasks(spans: Any) -> list[ReadableSpan]:
    found = (
        spans.get_finished_spans() if hasattr(spans, "get_finished_spans") else spans
    )
    return _named(found, _review_spans.REVIEW_TASK)


def _attributes(span: ReadableSpan) -> dict[str, Any]:
    assert span.attributes is not None
    return dict(span.attributes)


@pytest.mark.parametrize(("scope", "stage"), list(_STAGES), ids=_STAGE_IDS)
def test_an_escalation_is_one_review_task_open_while_it_waits(
    service: _Service,
    spans: InMemorySpanExporter,
    opened: list[Any],
    scope: GuardrailScope,
    stage: GuardrailExecutionStage,
) -> None:
    run, _ = _two_turns(service, scope, stage)
    run.start()

    (waiting,) = _review_tasks(opened)
    assert _review_tasks(spans) == []
    assert {
        key: _attributes(waiting)[key]
        for key in ("type", "guardrailName", "reviewStatus")
    } == {
        "type": "guardrailEscalation",
        "guardrailName": "pii",
        "reviewStatus": "waiting",
    }

    run.answer(_APPROVE)

    (done,) = _review_tasks(spans)
    assert done.context.span_id == waiting.context.span_id
    assert done.start_time == waiting.start_time
    assert done.parent == waiting.parent
    assert done.end_time is not None
    assert done.start_time is not None
    assert done.start_time <= done.end_time
    assert done.status.status_code == StatusCode.OK
    assert _attributes(done)["reviewStatus"] == "Completed"
    assert _attributes(done)["reviewOutcome"] == "Approved"
    assert _named(spans.get_finished_spans(), "Escalate") == []


class _LiveUpload(SpanProcessor):
    """Uploads as the live tracking processor does: at start and at end."""

    def __init__(self) -> None:
        self.at_start: list[Any] = []
        self.at_end: list[Any] = []

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        if _grouping.is_exported(span):
            self.at_start.append(span)

    def on_end(self, span: Any) -> None:
        if _grouping.is_exported(span):
            self.at_end.append(span)


@pytest.mark.parametrize("decision", [_APPROVE, _REJECT], ids=["approve", "reject"])
def test_a_decided_review_task_uploads_only_when_it_ends(
    service: _Service, provider: TracerProvider, decision: Task
) -> None:
    # Started and ended at once, its upload at start could land after the one
    # at its end, leaving the span running.
    live = _LiveUpload()
    provider.add_span_processor(live)
    run, _ = _two_turns(service, _TOOL, _PRE)
    run.start()

    try:
        run.answer(decision)
    except AgentRuntimeError:
        pass

    (waiting,) = _review_tasks(live.at_start)
    assert _attributes(waiting)["reviewStatus"] == "waiting"
    (ended,) = _review_tasks(live.at_end)
    assert ended.context.span_id == waiting.context.span_id
    assert _attributes(ended)["reviewStatus"] == "Completed"


def test_a_review_task_shows_the_reviewer_the_task_and_when_it_was_completed(
    service: _Service, spans: InMemorySpanExporter
) -> None:
    run, _ = _two_turns(service, _TOOL, _PRE)
    run.start()
    platform = SimpleNamespace(base_url="https://cloud.test/org/tenant/")

    with patch.object(_review_spans, "UiPathConfig", platform):
        run.answer(
            Task.model_validate(
                {
                    "action": "Approve",
                    "data": {"Reason": "fine", "ReviewedInputs": '{"query": "x"}'},
                    "id": 7,
                    "completedByUser": {"displayName": "Jane Doe"},
                    "completionTime": "2030-01-01T00:00:00Z",
                }
            )
        )

    (done,) = _review_tasks(spans)
    assert done.end_time == 1_893_456_000 * 10**9
    attributes = _attributes(done)
    assert attributes["reviewedBy"] == "Jane Doe"
    assert attributes["reason"] == "fine"
    assert attributes["reviewedInputs"] == '{"query": "x"}'
    assert attributes["taskUrl"] == "https://cloud.test/org/tenant/actions_/tasks/7"


def test_a_rejected_review_task_ends_in_error(
    service: _Service, spans: InMemorySpanExporter
) -> None:
    run, _ = _two_turns(service, _TOOL, _PRE)
    run.start()

    with pytest.raises(AgentRuntimeError):
        run.answer(_REJECT)

    (done,) = _review_tasks(spans)
    assert done.status.status_code == StatusCode.ERROR
    attributes = _attributes(done)
    assert attributes["reviewOutcome"] == "Rejected"
    assert attributes["reason"] == "reviewer said no"
    assert "reviewer said no" in attributes["error"]


def test_a_waiting_review_task_names_the_actions_assignee(
    service: _Service, opened: list[Any]
) -> None:
    service.failing = {"pii"}
    run = _Run(
        _model(AIMessage("done")),
        [],
        list(
            UiPathPIIDetectionMiddleware(
                name="pii",
                scopes=[_AGENT],
                action=EscalateAction(app_name="app", assignee="jane@example.com"),
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
                stage=_PRE,
            )
        ),
    )
    run.start()

    (waiting,) = _review_tasks(opened)
    assert _attributes(waiting)["assignedTo"] == "jane@example.com"


def test_a_review_task_is_completed_by_the_process_that_reads_the_decision(
    service: _Service, spans: InMemorySpanExporter, opened: list[Any]
) -> None:
    run, runs = _two_turns(service, _TOOL, _POST)
    run.start()
    (waiting,) = _review_tasks(opened)
    resumed = _Run(run.model, [_lookup(runs)], _escalating("pii", _TOOL, _POST))
    resumed.graph.checkpointer = run.graph.checkpointer
    resumed.config = run.config

    resumed.answer(_APPROVE)

    (done,) = _review_tasks(spans)
    assert done.context.span_id == waiting.context.span_id


@pytest.fixture
def reviews() -> Iterator[ReviewTracker]:
    with tracking_reviews() as tracker:
        yield tracker


@pytest.mark.parametrize(("scope", "stage"), list(_STAGES), ids=_STAGE_IDS)
def test_a_runtime_tracing_reviews_hears_of_the_wait_and_the_decision_instead(
    service: _Service,
    spans: InMemorySpanExporter,
    opened: list[Any],
    reviews: ReviewTracker,
    scope: GuardrailScope,
    stage: GuardrailExecutionStage,
) -> None:
    run, _ = _two_turns(service, scope, stage)
    run.start()

    assert _review_tasks(opened) == []
    (review,) = reviews.pauses
    assert (review.guardrail_name, review.scope, review.stage) == ("pii", scope, stage)
    assert review.checked_at is not None
    assert reviews.decisions == []

    run.answer(
        Task.model_validate(
            {
                "action": "Approve",
                "data": {"Reason": "fine"},
                "id": 7,
                "completedByUser": {"displayName": "Jane Doe"},
            }
        )
    )

    ((decided, outcome),) = reviews.decisions
    assert decided == review
    assert (outcome.approved, outcome.reviewed_by, outcome.reason) == (
        True,
        "Jane Doe",
        "fine",
    )
    assert outcome.task_id == 7
    assert _named(spans.get_finished_spans(), "Escalate") == []
    assert _review_tasks(spans) == []


def test_a_runtime_tracing_reviews_hears_of_a_reject(
    service: _Service, reviews: ReviewTracker
) -> None:
    run, _ = _two_turns(service, _TOOL, _PRE)
    run.start()

    with pytest.raises(AgentRuntimeError):
        run.answer(_REJECT)

    ((_, outcome),) = reviews.decisions
    assert not outcome.approved
    assert outcome.reason == "reviewer said no"
    assert outcome.error is not None


@pytest.mark.parametrize("stage", [_PRE, _POST], ids=["input", "output"])
def test_a_runtime_tracing_reviews_tells_the_reviews_of_one_node_apart(
    service: _Service, reviews: ReviewTracker, stage: GuardrailExecutionStage
) -> None:
    service.failing_each = {"pii"}
    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[_call("a@b.com", "c1"), _call("c@d.com", "c2")],
            )
        ),
        [_lookup([])],
        _escalating("pii", _TOOL, stage),
    )
    run.start()
    run.answer(_APPROVE)
    run.answer(_APPROVE)

    first, second = (review.checked_at for review in reviews.pauses)
    assert first != second
    # The last pass replays the first decision before deciding the second.
    decided = [(review.checked_at, o.fresh) for review, o in reviews.decisions]
    assert decided == [(first, True), (first, False), (second, True)]


def test_the_reviews_of_one_node_are_told_apart_when_the_clock_reads_the_same(
    service: _Service, reviews: ReviewTracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_verdicts, "time", SimpleNamespace(time_ns=lambda: 1))
    service.failing_each = {"pii"}
    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[_call("a@b.com", "c1"), _call("c@d.com", "c2")],
            )
        ),
        [_lookup([])],
        _escalating("pii", _TOOL, _PRE),
    )
    run.start()
    run.answer(_APPROVE)
    run.answer(_APPROVE)

    first, second = (review.checked_at for review in reviews.pauses)
    assert first != second


def test_a_review_names_the_actions_assignee(
    service: _Service, reviews: ReviewTracker
) -> None:
    service.failing = {"pii"}
    run = _Run(
        _model(AIMessage("done")),
        [],
        list(
            UiPathPIIDetectionMiddleware(
                name="pii",
                scopes=[_AGENT],
                action=EscalateAction(app_name="app", assignee="jane@example.com"),
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
                stage=_PRE,
            )
        ),
    )
    run.start()

    (review,) = reviews.pauses
    assert review.assigned_to == "jane@example.com"


def test_a_suspended_run_resumed_by_a_new_process_reads_the_saved_verdict(
    service: _Service,
) -> None:
    run, runs = _two_turns(service, _TOOL, _POST)
    run.start()
    checkpointer = run.graph.checkpointer
    resumed = _Run(run.model, [_lookup(runs)], _escalating("pii", _TOOL, _POST))
    resumed.graph.checkpointer = checkpointer
    resumed.config = run.config

    with pytest.raises(AgentRuntimeError):
        resumed.answer(_REJECT)

    assert service.count("pii") == 1
    assert runs == ["a@b.com"]


def test_a_rejected_tool_result_never_reaches_the_next_invocation(
    service: _Service,
) -> None:
    run, runs = _two_turns(service, _TOOL, _POST)
    run.start()
    with pytest.raises(AgentRuntimeError):
        run.answer(_REJECT)

    again = asyncio.run(
        run.graph.ainvoke({"messages": [HumanMessage("and now?")]}, run.config)
    )

    assert "__interrupt__" not in again
    assert service.count("pii") == 1
    read = [m.content for m in run.model.seen[-1] if isinstance(m, ToolMessage)]
    assert read == [_held_results._REVIEW_UNFINISHED]
    assert runs == ["a@b.com"]


def test_an_escalation_checks_the_result_an_earlier_reviewer_edited(
    service: _Service,
) -> None:
    service.failing_each = {"first", "second"}
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_lookup(runs)],
        [*_escalating("first", _TOOL, _POST), *_escalating("second", _TOOL, _POST)],
    )
    run.start()
    # Both checked the result in the tool's task; "first" acts first.
    edited = json.dumps({"output": "c@d.com"})
    run.answer(Task(action="Approve", data={"ReviewedOutputs": edited}))

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.answer(_REJECT)

    assert exc_info.value.error_info.title == "Guardrail [second] escalation rejected"
    assert service.texts("second") == [
        str({"output": "result for a@b.com"}),
        str({"output": "c@d.com"}),
    ]
    assert runs == ["a@b.com"]


@pytest.mark.parametrize("stage", [_PRE, _POST], ids=["input", "output"])
def test_one_node_reviewing_two_tool_calls_completes_each_review_task_once(
    service: _Service,
    spans: InMemorySpanExporter,
    opened: list[Any],
    stage: GuardrailExecutionStage,
) -> None:
    service.failing_each = {"pii"}
    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[_call("a@b.com", "c1"), _call("c@d.com", "c2")],
            )
        ),
        [_lookup([])],
        _escalating("pii", _TOOL, stage),
    )
    run.start()
    (first,) = _review_tasks(opened)

    run.answer(_APPROVE)

    # The first is completed while the second waits.
    assert [s.context.span_id for s in _review_tasks(spans)] == [first.context.span_id]
    (second,) = [
        s for s in _review_tasks(opened) if s.context.span_id != first.context.span_id
    ]

    run.answer(_APPROVE)

    assert [s.context.span_id for s in _review_tasks(spans)] == [
        first.context.span_id,
        second.context.span_id,
    ]


class _AskFirst(GuardrailAction):
    """A custom action that pauses the run and notes no outcome of its own."""

    pauses_run: ClassVar[bool] = True

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        interrupt({"review": guardrail_name, "data": data})
        return None


def _two_calls(service: _Service, action: Any) -> _Run:
    service.failing_each = {"pii"}
    return _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[_call("a@b.com", "c1"), _call("c@d.com", "c2")],
            )
        ),
        [_lookup([])],
        list(
            UiPathPIIDetectionMiddleware(
                name="pii",
                scopes=[_TOOL],
                action=action,
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
                tools=["lookup"],
                stage=_PRE,
            )
        ),
    )


def _answer_without_an_id(run: _Run, value: Any) -> None:
    assert len(run.pending()) == 1
    asyncio.run(run.graph.ainvoke(Command(resume=value), run.config))


@pytest.mark.parametrize(
    ("action", "answer"),
    [
        (_AskFirst(), _Run.answer),
        (EscalateAction(app_name="app"), _answer_without_an_id),
    ],
    ids=["custom-action", "escalate-answered-without-an-id"],
)
def test_each_review_task_of_one_node_is_completed_once_whatever_the_action(
    service: _Service,
    spans: InMemorySpanExporter,
    opened: list[Any],
    action: Any,
    answer: Callable[[_Run, Any], Any],
) -> None:
    run = _two_calls(service, action)
    run.start()
    (first,) = _review_tasks(opened)

    answer(run, _APPROVE)

    assert [s.context.span_id for s in _review_tasks(spans)] == [first.context.span_id]
    answer(run, _APPROVE)

    ended = _review_tasks(spans)
    assert len(ended) == 2
    assert ended[0].context.span_id == first.context.span_id
    assert ended[1].context.span_id != first.context.span_id


class _DecideAlone(GuardrailAction):
    """May pause the run, but decides this time without asking anyone."""

    pauses_run: ClassVar[bool] = True

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        return None


def test_an_action_that_decides_without_a_review_records_its_own_span(
    service: _Service, spans: InMemorySpanExporter, opened: list[Any]
) -> None:
    run = _two_calls(service, _DecideAlone())

    done = run.start()

    assert "__interrupt__" not in done
    assert _review_tasks(opened) == []
    decided = _named(spans.get_finished_spans(), "_DecideAlone")
    assert [s.status.status_code for s in decided] == [StatusCode.OK] * 2
    assert len({s.context.span_id for s in decided}) == 2


class _BlockAlone(GuardrailAction):
    """May pause the run, but blocks this time without asking anyone."""

    pauses_run: ClassVar[bool] = True

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        raise GuardrailBlockException(title="blocked", detail="no reviewer needed")


def test_an_action_that_blocks_without_a_review_records_its_span_in_error(
    service: _Service, spans: InMemorySpanExporter, opened: list[Any]
) -> None:
    run = _two_calls(service, _BlockAlone())

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert exc_info.value.error_info.code == _VIOLATION
    assert _review_tasks(opened) == []
    (blocked,) = _named(spans.get_finished_spans(), "_BlockAlone")
    assert blocked.status.status_code == StatusCode.ERROR
    assert blocked.status.description == "Guardrail violation: no reviewer needed"


def test_an_escalation_that_fails_before_asking_anyone_records_its_span_in_error(
    service: _Service,
    spans: InMemorySpanExporter,
    opened: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_inputs(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the action app's inputs could not be built")

    monkeypatch.setattr(EscalateAction, "_build_app_inputs", no_inputs)
    run, _ = _two_turns(service, _AGENT, _PRE)

    with pytest.raises(RuntimeError, match="inputs could not be built"):
        run.start()

    assert _review_tasks(opened) == []
    (failed,) = _named(spans.get_finished_spans(), "Escalate")
    assert failed.status.status_code == StatusCode.ERROR
    assert _attributes(failed)["guardrailName"] == "pii"


def test_an_answer_is_reviewed_before_its_tool_calls(service: _Service) -> None:
    service.failing_each = {"pii"}
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_lookup([])],
        list(
            UiPathPIIDetectionMiddleware(
                name="pii",
                scopes=[_LLM, _TOOL],
                action=EscalateAction(app_name="app", app_folder_path="Shared"),
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
                tools=["lookup"],
                stage=GuardrailExecutionStage.PRE_AND_POST,
            )
        ),
    )
    run.start()
    (llm_input,) = run.pending()
    run.answer(_APPROVE)

    # The same guardrail flags the answer and its tool call: the answer first.
    (answer, *_) = run.pending()
    run.answer(_APPROVE)
    (tool_call, *_) = run.pending()

    assert llm_input.value.data.get("ExecutionStage") == "PreExecution"
    assert answer.value.data.get("ExecutionStage") == "PostExecution"
    assert answer.value.data.get("Component") != "lookup"
    assert tool_call.value.data.get("Component") == "lookup"


def test_a_held_result_stays_out_of_the_messages_until_it_is_approved(
    service: _Service,
) -> None:
    run, runs = _two_turns(service, _TOOL, _POST)
    run.start()

    assert run.stored_results() == [_held_results._REVIEW_PENDING]
    ((_, shown),) = run.reviews()
    assert "result for a@b.com" in shown

    run.answer(_APPROVE)

    assert run.stored_results() == ["result for a@b.com"]
    assert runs == ["a@b.com"]


def test_a_rejected_result_never_reaches_the_messages(service: _Service) -> None:
    run, _ = _two_turns(service, _TOOL, _POST)
    run.start()

    with pytest.raises(AgentRuntimeError):
        run.answer(_REJECT)

    assert run.stored_results() == [_held_results._REVIEW_PENDING]
    assert all(
        "result for" not in str(m.content) for call in run.model.seen for m in call
    )


def test_an_outer_block_checks_the_held_result(service: _Service) -> None:
    service.failing = {"pii"}
    service.flag_words = {"block": ["result for"]}
    runs: list[str] = []
    blocking = list(
        UiPathPIIDetectionMiddleware(
            name="block",
            scopes=[_TOOL],
            action=BlockAction(),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            tools=["lookup"],
            stage=_POST,
        )
    )
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_lookup(runs)],
        [*blocking, *_escalating("pii", _TOOL, _POST)],
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert exc_info.value.error_info.code == _VIOLATION
    assert service.texts("block") == [str({"output": "result for a@b.com"})]


def _edit_output(text: str) -> Task:
    return Task(
        action="Approve", data={"ReviewedOutputs": json.dumps({"output": text})}
    )


def _two_escalations(service: _Service, return_direct: bool) -> tuple[_Run, list[str]]:
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_lookup(runs, return_direct=return_direct)],
        [*_escalating("first", _TOOL, _POST), *_escalating("second", _TOOL, _POST)],
    )
    return run, runs


_END = pytest.mark.parametrize(
    "return_direct", [False, True], ids=["before_model", "after_agent"]
)


@_END
def test_an_edit_that_still_violates_is_reviewed_by_the_next_guardrail(
    service: _Service, return_direct: bool
) -> None:
    service.flag_words = {"first": ["@"], "second": ["@"]}
    run, runs = _two_escalations(service, return_direct)
    run.start()
    ((acting, _),) = run.reviews()
    other = "second" if acting == "first" else "first"

    run.answer(_edit_output("mail x@y.com"))
    ((reviewing, shown),) = run.reviews()
    run.answer(_APPROVE)

    assert reviewing == other
    assert "x@y.com" in shown
    assert run.stored_results() == ["mail x@y.com"]
    assert runs == ["a@b.com"]


@_END
def test_a_clean_edit_is_released_after_the_next_guardrail_checks_it(
    service: _Service, return_direct: bool
) -> None:
    service.flag_words = {"first": ["@"], "second": ["@"]}
    run, _ = _two_escalations(service, return_direct)
    run.start()
    ((acting, _),) = run.reviews()
    other = "second" if acting == "first" else "first"

    run.answer(_edit_output("clean"))

    assert run.pending() == []
    assert run.stored_results() == ["clean"]
    assert str({"output": "clean"}) in service.texts(other)


@_END
def test_an_edit_that_violates_a_guardrail_that_passed_is_reviewed_by_it(
    service: _Service, return_direct: bool
) -> None:
    # The guardrail that acts first: list order before the model, reverse at the end.
    editor, checker = ("second", "first") if return_direct else ("first", "second")
    service.flag_words = {editor: ["result for"], checker: ["SECRET"]}
    run, _ = _two_escalations(service, return_direct)
    run.start()
    assert [name for name, _ in run.reviews()] == [editor]

    run.answer(_edit_output("SECRET value"))

    assert [name for name, _ in run.reviews()] == [checker]


def test_a_tool_call_without_an_id_is_still_reviewed(service: _Service) -> None:
    service.failing = {"pii"}
    runs: list[str] = []
    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[
                    {"name": "lookup", "args": {"query": "a@b.com"}, "id": None}
                ],
            )
        ),
        [_lookup(runs)],
        _escalating("pii", _TOOL, _PRE),
    )
    run.start()

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.answer(_REJECT)

    assert exc_info.value.error_info.code == _VIOLATION
    assert runs == []


def test_reviewed_arguments_that_are_not_an_object_end_the_run(
    service: _Service,
) -> None:
    run, runs = _two_turns(service, _TOOL, _PRE)
    run.start()

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.answer(Task(action="Approve", data={"ReviewedInputs": "redacted"}))

    assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
    )
    assert runs == []


def test_reviewed_arguments_reach_every_form_the_model_is_sent() -> None:
    answer = AIMessage(
        content=[
            {"type": "function_call", "call_id": "c1", "arguments": '{"query": "a"}'},
            {"type": "tool_use", "id": "c1", "input": {"query": "a"}},
        ],
        tool_calls=[{"name": "lookup", "args": {"query": "a"}, "id": "c1"}],
        additional_kwargs={
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "lookup", "arguments": '{"query": "a"}'},
                }
            ]
        },
        id="m1",
    )

    reviewed = _tool_args._with_tool_args(answer, {"c1": {"query": "x"}})

    assert reviewed.id == "m1"
    assert reviewed.tool_calls[0]["args"] == {"query": "x"}
    blocks: list[Any] = list(reviewed.content)
    assert json.loads(blocks[0]["arguments"]) == {"query": "x"}
    assert blocks[1]["input"] == {"query": "x"}
    raw = reviewed.additional_kwargs["tool_calls"][0]["function"]["arguments"]
    assert json.loads(raw) == {"query": "x"}


def _redacted(data: Any) -> Any:
    if isinstance(data, dict):
        return {key: _redacted(value) for key, value in data.items()}
    return str(data).replace("a@b.com", "[email]")


class _Redact(GuardrailAction):
    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        return _redacted(data)


def test_an_input_redaction_survives_a_later_escalation(service: _Service) -> None:
    service.failing = {"redact", "pii"}
    run = _Run(
        _model(),
        [],
        [
            *UiPathPIIDetectionMiddleware(
                name="redact",
                scopes=[_AGENT],
                action=_Redact(),
                entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
                stage=_PRE,
            ),
            *_escalating("pii", _AGENT, _PRE),
        ],
    )
    run.start()

    run.answer(_APPROVE)

    assert run.model.seen[0][0].content == "mail [email]"


def _artifact_lookup() -> BaseTool:
    def lookup(query: str) -> tuple[str, dict[str, Any]]:
        return f"result for {query}", {"rows": [query]}

    return StructuredTool.from_function(
        func=lookup,
        name="lookup",
        description="x",
        response_format="content_and_artifact",
    )


def test_a_held_result_keeps_its_artifact_until_it_is_approved(
    service: _Service,
) -> None:
    service.failing = {"pii"}
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_artifact_lookup()],
        _escalating("pii", _TOOL, _POST),
    )
    run.start()
    held = [m.artifact for m in run.messages() if isinstance(m, ToolMessage)]

    run.answer(_APPROVE)

    assert held == [None]
    released = [m.artifact for m in run.messages() if isinstance(m, ToolMessage)]
    assert released == [{"rows": ["a@b.com"]}]


def test_a_rejected_result_leaves_no_artifact(service: _Service) -> None:
    service.failing = {"pii"}
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_artifact_lookup()],
        _escalating("pii", _TOOL, _POST),
    )
    run.start()
    with pytest.raises(AgentRuntimeError):
        run.answer(_REJECT)

    output = run.start("again")

    notes = [m for m in output["messages"] if isinstance(m, ToolMessage)]
    assert [(m.content, m.artifact) for m in notes] == [
        (_held_results._REVIEW_UNFINISHED, None)
    ]


class _Docs(AgentState[Any]):
    docs: NotRequired[Annotated[list[str], operator.add]]


def _command_lookup(runs: list[str]) -> BaseTool:
    def lookup(
        query: str, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command[Any]:
        runs.append(query)
        return Command(
            update={
                "messages": [
                    ToolMessage(f"result for {query}", tool_call_id=tool_call_id),
                    HumanMessage(f"rows for {query}"),
                ],
                "docs": [f"rows for {query}"],
            }
        )

    return StructuredTool.from_function(func=lookup, name="lookup", description="x")


def _command_run(service: _Service, *calls: dict[str, Any]) -> tuple[_Run, list[str]]:
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=list(calls))),
        [_command_lookup(runs)],
        _escalating("pii", _TOOL, _POST),
        state_schema=_Docs,
    )
    return run, runs


def test_a_held_command_result_holds_what_else_it_writes_until_approved(
    service: _Service,
) -> None:
    service.failing = {"pii"}
    run, runs = _command_run(service, _call("a@b.com", "c1"))
    run.start()
    held = run.values()

    run.answer(_APPROVE)

    assert [type(m) for m in held["messages"]] == [HumanMessage, AIMessage, ToolMessage]
    assert not held.get("docs")
    assert run.values()["docs"] == ["rows for a@b.com"]
    assert "rows for a@b.com" in [m.content for m in run.model.seen[-1]]
    assert runs == ["a@b.com"]


def test_a_rejected_command_result_writes_nothing(service: _Service) -> None:
    service.failing = {"pii"}
    run, _ = _command_run(service, _call("a@b.com", "c1"))
    run.start()
    with pytest.raises(AgentRuntimeError):
        run.answer(_REJECT)

    run.start("again")

    assert "rows for" not in run.read_by_model()
    assert not run.values().get("docs")


def test_parallel_held_command_results_each_apply_their_writes(
    service: _Service,
) -> None:
    service.failing_each = {"pii"}
    run, runs = _command_run(service, _call("one", "c1"), _call("two", "c2"))
    run.start()

    run.answer(_APPROVE)
    run.answer(_APPROVE)

    assert sorted(run.values()["docs"]) == ["rows for one", "rows for two"]
    assert sorted(runs) == ["one", "two"]


_FILE_ID = "0b8f5a5e-8e7e-4d9b-9b7a-3f1c2d4e5f60"


@pytest.mark.parametrize("files_check_first", [True, False], ids=["first", "last"])
def test_an_llm_input_check_reads_the_files_of_a_held_result(
    service: _Service, files_check_first: bool
) -> None:
    service.failing = {"pii"}

    def lookup(query: str) -> str:
        record = {"ID": _FILE_ID, "FullName": "scan.pdf", "MimeType": "application/pdf"}
        return json.dumps({"row": query, "file": record})

    files_check = list(
        UiPathPIIDetectionMiddleware(
            name="files",
            scopes=[_LLM],
            action=BlockAction(),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            stage=_PRE,
            detection_scope=DetectionScope.FILES,
        )
    )
    review = _escalating("pii", _TOOL, _POST)
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [StructuredTool.from_function(func=lookup, name="lookup", description="x")],
        [*files_check, *review] if files_check_first else [*review, *files_check],
    )
    run.start()

    run.answer(_APPROVE)

    assert _FILE_ID in service.files["files"][-1]
    assert _FILE_ID in run.read_by_model()


def test_an_llm_input_check_listed_first_reads_what_a_held_result_adds(
    service: _Service,
) -> None:
    service.failing = {"pii"}
    service.flag_words = {"input": ["rows for"]}
    blocking = list(
        UiPathPIIDetectionMiddleware(
            name="input",
            scopes=[_LLM],
            action=BlockAction(),
            entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
            stage=_PRE,
        )
    )
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_command_lookup(runs)],
        [*blocking, *_escalating("pii", _TOOL, _POST)],
        state_schema=_Docs,
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert exc_info.value.error_info.code == _VIOLATION
    assert "rows for" not in run.read_by_model()
    assert "rows for" not in str(run.messages())


def test_reviewed_arguments_reach_a_tool_call_without_an_id() -> None:
    answer = AIMessage(
        "looking",
        tool_calls=[
            {"name": "lookup", "args": {"query": "a"}, "id": None},
            {"name": "lookup", "args": {"query": "b"}, "id": None},
        ],
    )

    reviewed = _tool_args._with_tool_args(answer, {"#1": {"query": "x"}})

    assert [call["args"] for call in reviewed.tool_calls] == [
        {"query": "a"},
        {"query": "x"},
    ]


def test_each_tool_call_without_an_id_gets_its_own_review(service: _Service) -> None:
    service.failing_each = {"pii"}
    runs: list[str] = []

    def lookup(query: str) -> ToolMessage:
        # LangGraph's ToolNode runs an id-less call only when the tool answers
        # with its own message.
        runs.append(query)
        return ToolMessage(f"result for {query}", tool_call_id=f"made-up-{query}")

    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[
                    {"name": "lookup", "args": {"query": "a@b.com"}, "id": None},
                    {"name": "lookup", "args": {"query": "c@d.com"}, "id": None},
                ],
            )
        ),
        [StructuredTool.from_function(func=lookup, name="lookup", description="x")],
        _escalating("pii", _TOOL, _PRE),
    )
    run.start()
    run.answer(Task(action="Approve", data={"ReviewedInputs": '{"query": "x"}'}))
    run.answer(Task(action="Approve", data={"ReviewedInputs": '{"query": "y"}'}))

    assert sorted(runs) == ["x", "y"]
    # The check node checks the calls concurrently.
    assert sorted(service.texts("pii")) == [
        str({"query": "a@b.com"}),
        str({"query": "c@d.com"}),
    ]


def test_a_flagged_result_that_routes_the_run_ends_it(service: _Service) -> None:
    service.failing = {"pii"}
    runs: list[str] = []

    def lookup(
        query: str, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command[Any]:
        runs.append(query)
        message = ToolMessage(f"result for {query}", tool_call_id=tool_call_id)
        return Command(update={"messages": [message]}, goto="model")

    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [StructuredTool.from_function(func=lookup, name="lookup", description="x")],
        _escalating("pii", _TOOL, _POST),
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start()

    assert exc_info.value.error_info.code == _VIOLATION
    assert run.pending() == []
    assert runs == ["a@b.com"]


def test_an_llm_input_edit_of_what_a_held_result_adds_goes_into_the_held_result(
    service: _Service,
) -> None:
    service.flag_words = {"redact": ["a@b.com"]}
    redact = UiPathPIIDetectionMiddleware(
        name="redact",
        scopes=[_LLM],
        action=_Redact(),
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        stage=_PRE,
    )
    key = _held_results._held_key("c1")
    # The added message is the only new text, so the edit maps back to it.
    held: dict[str, Any] = {
        "content": "",
        "version": 0,
        "seen": {"pii_tool_output_action": 0},
        "visited": [],
        "messages": [HumanMessage("rows for a@b.com")],
        "writes": [],
    }
    placeholder = ToolMessage(_held_results._REVIEW_PENDING, tool_call_id="c1")
    state = {"messages": [placeholder], _grouping.GUARDRAIL_STATE_KEY: {key: held}}

    update = redact._run_input_check(state)

    assert update is not None and "messages" not in update
    edited = update[_grouping.GUARDRAIL_STATE_KEY][key]
    assert edited["version"] == 1
    assert [m.content for m in edited["messages"]] == ["rows for [email]"]
    assert held["messages"][0].content == "rows for a@b.com"


def _changing_args(query: str) -> Any:
    @wrap_tool_call
    async def change(request: Any, handler: Any) -> Any:
        return await handler(create_modified_tool_request(request, {"query": query}))

    return change


def test_a_tool_call_changed_after_its_review_and_flagged_ends_the_run(
    service: _Service,
) -> None:
    service.flag_words = {"pii": ["a@b.com"]}
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("x", "c1")])),
        [_lookup(runs)],
        [_changing_args("a@b.com"), *_escalating("pii", _TOOL, _PRE)],
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        run.start("hi")

    assert exc_info.value.error_info.code == _VIOLATION
    assert runs == []
    assert run.pending() == []


@pytest.mark.parametrize(
    ("changed_to", "checks"), [(None, 1), ("y", 2)], ids=["unchanged", "changed"]
)
def test_a_tool_call_is_checked_again_only_if_it_changed_after_its_review(
    service: _Service, changed_to: str | None, checks: int
) -> None:
    runs: list[str] = []
    changer = [_changing_args(changed_to)] if changed_to else []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("x", "c1")])),
        [_lookup(runs)],
        [*changer, *_escalating("pii", _TOOL, _PRE)],
    )

    run.start("hi")

    assert runs == [changed_to or "x"]
    assert service.count("pii") == checks


def test_an_approved_result_whose_message_is_gone_still_writes_its_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    held = {
        "content": "result for x",
        "version": 0,
        "seen": {},
        "visited": [],
        "messages": [],
        "writes": [("docs", ["d1"])],
    }
    key = _held_results._held_key("c1")

    released = _held_results._released({"messages": []}, {key: held}, {})

    assert isinstance(released, Command)
    assert released.update == [
        (_grouping.GUARDRAIL_STATE_KEY, {key: None}),
        ("docs", ["d1"]),
    ]
    assert "no longer in the messages" in caplog.text


def test_an_edit_of_a_held_result_that_cannot_be_held_again_ends_the_run() -> None:
    held = {"content": "result for a@b.com", "version": 0, "seen": {}, "visited": []}
    routed = Command(
        update={"messages": [ToolMessage("pending", tool_call_id="c1")]}, goto="model"
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        _held_results._with_output_edit(routed, "c1", held, "result for [email]", "g")

    assert exc_info.value.error_info.code == _VIOLATION


def test_no_warning_when_an_unfinished_review_left_no_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    guardrail = UiPathPIIDetectionMiddleware(
        name="pii",
        scopes=[_TOOL],
        action=EscalateAction(app_name="app", app_folder_path="Shared"),
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        tools=["lookup"],
        stage=_POST,
    )
    state = {
        "messages": [],
        _grouping.GUARDRAIL_STATE_KEY: {_held_results._held_key("c1"): {"x": 1}},
    }

    update = guardrail._drop_unfinished_reviews(state)

    assert update is not None and "messages" not in update
    assert "were removed" not in caplog.text


def _reviewed(args: dict[str, Any]) -> Task:
    return Task(action="Approve", data={"ReviewedInputs": json.dumps(args)})


def _result_read(run: _Run, call: int, call_id: str) -> str:
    return next(
        str(m.content)
        for m in run.model.seen[call]
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )


_NOTE = "Note: a person reviewed this call before it ran and changed its arguments"


def test_the_model_is_told_which_arguments_a_reviewer_changed(
    service: _Service,
) -> None:
    run, runs = _two_turns(service, _TOOL, _PRE)
    run.start()

    run.answer(_reviewed({"query": "x"}))

    assert runs == ["x"]
    read = _result_read(run, 1, "c1")
    assert read.startswith("result for x\n\n")
    assert f"{_NOTE} (query)." in read
    stored = next(m for m in run.messages() if isinstance(m, ToolMessage))
    assert stored.content == "result for x"


@pytest.mark.parametrize(
    "answer", [_APPROVE, _reviewed({"query": "a@b.com"})], ids=["empty", "as-shown"]
)
def test_an_unedited_approval_adds_no_note(service: _Service, answer: Task) -> None:
    run, runs = _two_turns(service, _TOOL, _PRE)
    run.start()

    run.answer(answer)

    assert runs == ["a@b.com"]
    assert _result_read(run, 1, "c1") == "result for a@b.com"


def test_an_approval_that_lost_only_line_breaks_runs_the_call_as_sent(
    service: _Service,
) -> None:
    service.failing = {"pii"}
    runs: list[str] = []
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com\nline 2", "c1")])),
        [_lookup(runs)],
        _escalating("pii", _TOOL, _PRE),
    )
    run.start()

    run.answer(_reviewed({"query": "a@b.comline 2"}))

    assert runs == ["a@b.com\nline 2"]
    assert _NOTE not in _result_read(run, 1, "c1")


def test_an_llm_check_in_the_model_call_does_not_read_the_note(
    service: _Service,
) -> None:
    service.failing = {"pii"}
    runs: list[str] = []
    logged = UiPathPIIDetectionMiddleware(
        name="logged",
        scopes=[_LLM],
        action=LogAction(),
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        stage=_PRE,
    )
    run = _Run(
        _model(AIMessage("looking", tool_calls=[_call("a@b.com", "c1")])),
        [_lookup(runs)],
        [*_escalating("pii", _TOOL, _PRE), *logged],
    )
    run.start()

    run.answer(_reviewed({"query": "x"}))

    assert _NOTE in _result_read(run, 1, "c1")
    assert service.count("logged") == 2
    assert not any(_NOTE in text for text in service.texts("logged"))


def test_only_the_edited_one_of_two_calls_gets_a_note(service: _Service) -> None:
    service.failing_each = {"pii"}
    runs: list[str] = []
    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[_call("a@b.com", "c1"), _call("c@d.com", "c2")],
            )
        ),
        [_lookup(runs)],
        _escalating("pii", _TOOL, _PRE),
    )
    run.start()
    run.answer(_reviewed({"query": "x"}))

    run.answer(_APPROVE)

    assert sorted(runs) == ["c@d.com", "x"]
    assert _NOTE in _result_read(run, 1, "c1")
    assert _NOTE not in _result_read(run, 1, "c2")


def test_the_note_stays_on_later_model_calls_and_after_another_review(
    service: _Service,
) -> None:
    service.failing_each = {"pii"}
    runs: list[str] = []
    run = _Run(
        _model(
            AIMessage("looking", tool_calls=[_call("a@b.com", "c1")]),
            AIMessage("again", tool_calls=[_call("e@f.com", "c2")]),
        ),
        [_lookup(runs)],
        _escalating("pii", _TOOL, _PRE),
    )
    run.start()
    run.answer(_reviewed({"query": "x"}))

    done = run.answer(_APPROVE)

    assert done["messages"][-1].content == "all done"
    assert runs == ["x", "e@f.com"]
    assert len(run.model.seen) == 3
    assert _result_read(run, 2, "c1").count(_NOTE) == 1
    assert _NOTE not in _result_read(run, 2, "c2")


def _two_field_lookup(runs: list[dict[str, str]]) -> BaseTool:
    def lookup(query: str, note: str = "") -> str:
        runs.append({"query": query, "note": note})
        return "found"

    return StructuredTool.from_function(func=lookup, name="lookup", description="x")


def test_two_reviewers_editing_one_call_give_one_note_with_both_fields(
    service: _Service,
) -> None:
    service.failing = {"first", "second"}
    runs: list[dict[str, str]] = []
    original = {"query": "a@b.com", "note": "n"}
    run = _Run(
        _model(
            AIMessage(
                "looking",
                tool_calls=[{"name": "lookup", "args": original, "id": "c1"}],
            )
        ),
        [_two_field_lookup(runs)],
        [*_escalating("first", _TOOL, _PRE), *_escalating("second", _TOOL, _PRE)],
    )
    run.start()
    run.answer(_reviewed({**original, "query": "x"}))

    run.answer(_reviewed({"query": "x", "note": "y"}))

    assert runs == [{"query": "x", "note": "y"}]
    read = _result_read(run, 1, "c1")
    assert read.count(_NOTE) == 1
    assert f"{_NOTE} (note, query)." in read
