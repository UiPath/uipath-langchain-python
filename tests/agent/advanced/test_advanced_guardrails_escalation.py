"""Escalate on an advanced agent, main agent and subagent."""

import asyncio
import json
from typing import Any, cast
from uuid import uuid4

import pytest
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, TypeAdapter
from uipath.agent.models.agent import AgentGuardrail, AssetRecipient
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.action_center.tasks import TaskRecipientType
from uipath.platform.guardrails import GuardrailAttachment
from uipath.platform.guardrails.decorators import GuardrailExecutionStage

from uipath_langchain.agent.advanced import (
    build_advanced_agent_guardrails,
    create_advanced_agent,
    create_advanced_agent_graph,
)
from uipath_langchain.agent.advanced.guardrails._builder import _convert_action
from uipath_langchain.agent.advanced.guardrails._escalate import (
    AGENT_INPUT_STATE_KEY,
    AgentInputStateMiddleware,
    AgentJsonEscalateAction,
    _resolve_without_io,
)
from uipath_langchain.agent.advanced.job_attachments_middleware import (
    JOB_ATTACHMENTS_STATE_KEY,
)
from uipath_langchain.agent.advanced.utils import create_state_with_input
from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)

from ..attachments.fake_orchestrator import patch_orchestrator
from .test_job_attachments_middleware import CHILD_ID, _reader

_FLAG = "FLAG"


class _CountingModel(GenericFakeChatModel):
    """Scripted model that records the last message of every call it gets."""

    model_name: str = "test-model"
    seen: list[str] = []

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_CountingModel":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.seen.append(str(messages[-1].content)[:40])
        return super()._generate(messages, *args, **kwargs)


@pytest.fixture(autouse=True)
def evaluated(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fake guardrail service; records every text it evaluates."""
    seen: list[str] = []

    def evaluate(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        seen.append(str(input_data))
        failed = _FLAG in str(input_data)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    )
    return seen


_REVIEWER = {"type": "UserEmail", "value": "reviewer@example.com"}
_BLOCK_ACTION = {"$actionType": "block", "reason": "blocked"}


def _escalate_action(
    recipient: dict[str, Any] = _REVIEWER, folder: str = "Shared"
) -> dict[str, Any]:
    return {
        "$actionType": "escalate",
        "app": {"name": "Guardrail.Escalation.App", "folderName": folder, "version": 1},
        "recipient": recipient,
    }


def _pii(
    scopes: list[str],
    action: dict[str, Any] | None = None,
    detection_scope: str | None = None,
) -> Any:
    selector: dict[str, Any] = {"scopes": scopes}
    if "Tool" in scopes:
        selector["matchNames"] = ["lookup", "other"]
    adapter: TypeAdapter[Any] = TypeAdapter(cast(Any, AgentGuardrail))
    return adapter.validate_python(
        {
            "$guardrailType": "builtInValidator",
            "id": "id-pii",
            "name": "pii",
            "description": "pii",
            "enabledForEvals": True,
            "selector": selector,
            "action": action or _escalate_action(),
            "validatorType": "pii_detection",
            "validatorParameters": [
                {"$parameterType": "enum-list", "id": "entities", "value": ["Email"]},
                {
                    "$parameterType": "map-enum",
                    "id": "entityThresholds",
                    "value": {"Email": 0.5},
                },
                *(
                    [
                        {
                            "$parameterType": "enum",
                            "id": "detectionScope",
                            "value": detection_scope,
                        }
                    ]
                    if detection_scope
                    else []
                ),
            ],
        }
    )


def _escalate(scopes: list[str], *, subagents: bool) -> tuple[list[Any], list[Any]]:
    """Escalate middleware from an ``agent.json`` guardrail, through the converter."""
    converted = build_advanced_agent_guardrails(
        [_pii(scopes)],
        [
            StructuredTool.from_function(
                func=lambda query: "", name="lookup", description="x"
            )
        ],
    )
    return converted.main, (converted.subagents if subagents else [])


def _tools(calls: dict[str, list[str]]) -> list[BaseTool]:
    def make(name: str) -> BaseTool:
        def run(query: str) -> str:
            calls.setdefault(name, []).append(query)
            return f"{name} result"

        return StructuredTool.from_function(func=run, name=name, description=name)

    return [make("lookup"), make("other")]


def _call(name: str, query: str, call_id: str) -> dict[str, Any]:
    return {"name": name, "args": {"query": query}, "id": call_id}


def _ai(*calls: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def _task(description: str) -> AIMessage:
    return _ai(
        {
            "name": "task",
            "args": {"description": description, "subagent_type": "general-purpose"},
            "id": "task_1",
        }
    )


class _Run:
    """One agent thread: start it, then resume it."""

    def __init__(
        self,
        script: list[AIMessage],
        middleware: tuple[list[Any], list[Any]],
        tools: list[BaseTool] | None = None,
    ) -> None:
        self.calls: dict[str, list[str]] = {}
        self.model = _CountingModel(
            messages=iter([*script, *[AIMessage(content="done")] * 10])
        )
        self.model.seen = []
        self.graph = create_advanced_agent(
            model=self.model,
            tools=tools or _tools(self.calls),
            middleware=middleware[0],
            subagent_middleware=middleware[1],
        )
        self.graph.checkpointer = InMemorySaver()
        self.config: Any = {"configurable": {"thread_id": str(uuid4())}}

    def start(self, user: str = "hi", **state: Any) -> dict[str, Any]:
        return asyncio.run(
            self.graph.ainvoke(
                {"messages": [{"role": "user", "content": user}], **state},
                config=self.config,
            )
        )

    def resume(self, value: Any) -> dict[str, Any]:
        return asyncio.run(
            self.graph.ainvoke(Command(resume=value), config=self.config)
        )

    def interrupts(self) -> list[Any]:
        """The pending interrupts, each once (subgraph ones included)."""
        state = self.graph.get_state(self.config, subgraphs=True)
        found = {i.id: i for i in state.interrupts}
        for task in state.tasks:
            found.update({i.id: i for i in task.interrupts})
        return list(found.values())


_APPROVE = {"action": "Approve", "data": {}}
_REJECT = {"action": "Reject", "data": {"Reason": "no"}}


def test_main_agent_tool_escalation_suspends_and_resumes_once() -> None:
    run = _Run(
        [_ai(_call("lookup", f"mail {_FLAG}", "c1"))],
        _escalate(["Tool"], subagents=False),
    )

    first = run.start()

    assert "__interrupt__" in first
    assert run.calls == {}
    assert len(run.interrupts()) == 1
    model_calls_before = len(run.model.seen)

    final = run.resume(_APPROVE)

    assert final["messages"][-1].content == "done"
    assert run.calls == {"lookup": [f"mail {_FLAG}"]}  # ran once, after approval
    assert len(run.model.seen) == model_calls_before + 1


def test_main_agent_tool_escalation_rejected_ends_the_run() -> None:
    run = _Run(
        [_ai(_call("lookup", f"mail {_FLAG}", "c1"))],
        _escalate(["Tool"], subagents=False),
    )
    run.start()

    with pytest.raises(AgentRuntimeError):
        run.resume(_REJECT)
    assert run.calls == {}


def test_subagent_tool_escalation_suspends_the_whole_run() -> None:
    run = _Run(
        [
            _task("look it up"),
            _ai(_call("other", "first", "s1")),  # finished work before the escalation
            _ai(_call("lookup", f"mail {_FLAG}", "s2")),
        ],
        _escalate(["Tool"], subagents=True),
    )

    first = run.start()

    assert "__interrupt__" in first
    assert run.calls == {"other": ["first"]}
    assert len(run.interrupts()) >= 1


def test_subagent_tool_escalation_resume_does_not_rerun_finished_work() -> None:
    run = _Run(
        [
            _task("look it up"),
            _ai(_call("other", "first", "s1")),
            _ai(_call("lookup", f"mail {_FLAG}", "s2")),
        ],
        _escalate(["Tool"], subagents=True),
    )
    run.start()
    seen_before = list(run.model.seen)

    final = run.resume(_APPROVE)

    assert final["messages"][-1].content == "done"
    assert run.calls == {"other": ["first"], "lookup": [f"mail {_FLAG}"]}
    assert run.model.seen[: len(seen_before)] == seen_before
    assert len(run.model.seen) == len(seen_before) + 2


def test_subagent_tool_escalation_rejected_ends_the_run() -> None:
    run = _Run(
        [_task("look it up"), _ai(_call("lookup", f"mail {_FLAG}", "s1"))],
        _escalate(["Tool"], subagents=True),
    )
    run.start()

    with pytest.raises(AgentRuntimeError):
        run.resume(_REJECT)
    assert run.calls == {}


def test_two_parallel_tool_call_escalations_are_reviewed_in_turn() -> None:
    # The arguments are checked after the model and reviewed in one node, one
    # call after the other, before either tool runs.
    run = _Run(
        [_ai(_call("lookup", f"a {_FLAG}", "c1"), _call("other", f"b {_FLAG}", "c2"))],
        _escalate(["Tool"], subagents=False),
    )
    run.start()
    first = run.interrupts()
    assert len(first) == 1

    run.resume({first[0].id: _APPROVE})
    second = run.interrupts()
    assert len(second) == 1
    assert second[0].id != first[0].id
    assert run.calls == {}

    final = run.resume({second[0].id: _APPROVE})

    assert final["messages"][-1].content == "done"
    assert run.calls == {"lookup": [f"a {_FLAG}"], "other": [f"b {_FLAG}"]}


@pytest.mark.parametrize("scope", ["Agent", "Llm"])
def test_reject_without_a_reason_still_ends_the_run(scope: str) -> None:
    run = _Run([], _escalate([scope], subagents=False))
    run.start(user=f"mail {_FLAG}")

    with pytest.raises(AgentRuntimeError) as exc:
        run.resume({"action": "Reject", "data": {}})
    assert exc.value.error_info.code.endswith("TERMINATION_GUARDRAIL_VIOLATION")
    assert "No reason provided." in exc.value.error_info.detail
    assert "flagged" not in exc.value.error_info.detail


def test_a_passing_check_keeps_later_slots_aligned_on_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    def only_escalates(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        failed = self._name == "escalates" and _FLAG in str(input_data)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", only_escalates
    )
    passes = _named("passes", _escalate_action())
    run = _Run([_ai(_call("lookup", f"mail {_FLAG}", "c1"))], ([], []))
    run.graph = create_advanced_agent(
        model=run.model,
        tools=_tools(run.calls),
        middleware=build_advanced_agent_guardrails(
            [passes, _named("escalates", _escalate_action())],
            [
                StructuredTool.from_function(
                    func=lambda query: "", name="lookup", description="x"
                )
            ],
        ).main,
    )
    run.graph.checkpointer = InMemorySaver()
    first = run.start()
    assert [i.value.data["GuardrailName"] for i in first["__interrupt__"]] == [
        "escalates"
    ]

    final = run.resume(_APPROVE)

    assert final["messages"][-1].content == "done"
    assert run.calls == {"lookup": [f"mail {_FLAG}"]}


def _leak_tools(calls: dict[str, list[str]]) -> list[BaseTool]:
    """Tools whose output is flagged, counting their calls."""

    def make(name: str) -> BaseTool:
        def leak(query: str) -> str:
            calls.setdefault(name, []).append(query)
            return f"{name} saw the {_FLAG} value"

        return StructuredTool.from_function(func=leak, name=name, description=name)

    return [make("lookup"), make("other")]


class _LeakRun(_Run):
    """A run whose tools return flagged output, counting their calls."""

    def __init__(self, script: list[AIMessage], *, subagents: bool = False) -> None:
        super().__init__(script, _escalate(["Tool"], subagents=subagents))
        self.calls.clear()

        middleware = _escalate(["Tool"], subagents=subagents)
        self.graph = create_advanced_agent(
            model=self.model,
            tools=_leak_tools(self.calls),
            middleware=middleware[0],
            subagent_middleware=middleware[1],
        )
        self.graph.checkpointer = InMemorySaver()


def test_tool_output_escalation_rejected_ends_the_run() -> None:
    run = _LeakRun([_ai(_call("lookup", "plain", "c1"))])
    run.start()

    with pytest.raises(AgentRuntimeError):
        run.resume(_REJECT)
    assert run.model.seen == ["hi"]  # never shown the rejected output


def _converted_action(action: dict[str, Any]) -> AgentJsonEscalateAction:
    escalate = _convert_action(_pii(["Llm"], action))
    assert isinstance(escalate, AgentJsonEscalateAction)
    return escalate


def test_escalate_maps_app_folder_and_title() -> None:
    action = _converted_action(_escalate_action())

    assert action.app_name == "Guardrail.Escalation.App"
    assert action.app_folder_path == "Shared"
    assert action.title == "Agents Guardrail Task"


def test_solution_local_folder_is_resolved_just_in_time() -> None:
    assert (
        _converted_action(_escalate_action(folder="solution_folder")).app_folder_path
        is None
    )


@pytest.mark.parametrize(
    ("recipient", "value", "kind"),
    [
        ({"type": "UserEmail", "value": "a@b.com"}, "a@b.com", TaskRecipientType.EMAIL),
        (
            {"type": "GroupName", "value": "Reviewers"},
            "Reviewers",
            TaskRecipientType.GROUP_NAME,
        ),
        ({"type": "UserId", "value": "u-1"}, "u-1", TaskRecipientType.USER_ID),
        (
            {"type": "Workload", "value": "g-1", "displayName": "Ops"},
            "Ops",
            TaskRecipientType.WORKLOAD,
        ),
    ],
)
def test_static_recipients_are_resolved_up_front(
    recipient: dict[str, Any], value: str, kind: TaskRecipientType
) -> None:
    resolved = _converted_action(_escalate_action(recipient)).recipient

    assert resolved is not None
    assert (resolved.value, resolved.type) == (value, kind)


_ARGUMENT_EMAIL = {"type": "ArgumentEmail", "argumentName": "reviewer.email"}
_REVIEWER_INPUT: dict[str, Any] = {
    AGENT_INPUT_STATE_KEY: {"reviewer": {"email": "ana@example.com"}}
}


def _argument_run(
    scopes: list[str], script: list[AIMessage], *, subagents: bool = False
) -> _Run:
    converted = build_advanced_agent_guardrails(
        [_pii(scopes, _escalate_action(_ARGUMENT_EMAIL))],
        _tools({}),
    )
    return _Run(script, (converted.main, converted.subagents if subagents else []))


def test_argument_recipient_is_read_from_the_run_input() -> None:
    run = _argument_run(["Agent"], [])

    run.start(user=f"mail {_FLAG}", **_REVIEWER_INPUT)

    recipient = run.interrupts()[0].value.recipient
    assert (recipient.value, recipient.type) == (
        "ana@example.com",
        TaskRecipientType.EMAIL,
    )


def test_argument_recipient_is_read_inside_the_subagent() -> None:
    run = _argument_run(
        ["Tool"],
        [_task("look it up"), _ai(_call("lookup", f"mail {_FLAG}", "s1"))],
        subagents=True,
    )

    run.start(**_REVIEWER_INPUT)

    assert run.calls == {}
    assert run.interrupts()[0].value.recipient.value == "ana@example.com"


def test_argument_recipient_without_a_value_ends_the_run() -> None:
    run = _argument_run(["Agent"], [])

    with pytest.raises(AgentRuntimeError, match="could not be resolved"):
        run.start(user=f"mail {_FLAG}", **{AGENT_INPUT_STATE_KEY: {}})
    assert run.model.seen == []


def test_argument_recipients_add_the_input_state_key() -> None:
    with_argument = build_advanced_agent_guardrails(
        [_pii(["Agent"], _escalate_action(_ARGUMENT_EMAIL))]
    )
    without = build_advanced_agent_guardrails([_pii(["Agent"])])

    assert any(isinstance(m, AgentInputStateMiddleware) for m in with_argument.main)
    assert not any(isinstance(m, AgentInputStateMiddleware) for m in without.main)


class _ReviewerInput(BaseModel):
    reviewer: dict[str, Any] = {}
    question: str = ""


@pytest.mark.parametrize("keeps_input", [True, False])
def test_wrapper_keeps_the_run_input_only_for_argument_recipients(
    keeps_input: bool,
) -> None:
    guardrails = build_advanced_agent_guardrails(
        [_pii(["Agent"], _escalate_action(_ARGUMENT_EMAIL) if keeps_input else None)]
    )
    graph: Any = create_advanced_agent_graph(
        model=_CountingModel(messages=iter([])),
        tools=[],
        system_prompt="sys",
        backend=None,
        response_format=None,
        input_schema=_ReviewerInput,
        output_schema=_ReviewerInput,
        build_user_message=lambda args: args["question"],
        middleware=guardrails.main,
    )
    state = create_state_with_input(_ReviewerInput)(
        reviewer={"email": "ana@example.com"}, question="q"
    )

    update = asyncio.run(graph.nodes["transform_input"].runnable.ainvoke(state))

    if keeps_input:
        assert update[AGENT_INPUT_STATE_KEY] == {
            "reviewer": {"email": "ana@example.com"},
            "question": "q",
        }
    else:
        assert AGENT_INPUT_STATE_KEY not in update


def test_asset_recipient_is_read_when_the_escalation_fires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[str] = []

    async def fake_asset(name: str, folder: str | None) -> str:
        reads.append(name)
        return "ops@example.com"

    monkeypatch.setattr(
        "uipath_langchain.agent.tools.escalation_recipient._resolve_asset", fake_asset
    )
    asset = {
        "type": "AssetUserEmail",
        "assetName": "ReviewerEmail",
        "folderPath": "Shared",
    }
    run = _Run([], ([], []))
    run.graph = create_advanced_agent(
        model=run.model,
        tools=_tools(run.calls),
        middleware=build_advanced_agent_guardrails(
            [_pii(["Agent"], _escalate_action(asset))]
        ).main,
    )
    run.graph.checkpointer = InMemorySaver()
    assert reads == []

    run.start(user=f"mail {_FLAG}")

    pending = run.interrupts()
    assert reads == ["ReviewerEmail"]
    assert pending[0].value.recipient.value == "ops@example.com"


def test_escalation_task_carries_the_mapped_app_and_recipient() -> None:
    run = _Run([], _escalate(["Agent"], subagents=False))
    run.start(user=f"mail {_FLAG}")

    task = run.interrupts()[0].value
    assert task.app_name == "Guardrail.Escalation.App"
    assert task.app_folder_path == "Shared"
    assert task.title == "Agents Guardrail Task"
    assert task.recipient.value == "reviewer@example.com"


_CV = GuardrailAttachment(
    id="7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10",
    file_name="cv.pdf",
    mime_type="application/pdf",
)


@pytest.fixture
def sent_cv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin,
        "_attachments_for",
        lambda self, **kwargs: [_CV],
    )


@pytest.mark.usefixtures("sent_cv")
@pytest.mark.parametrize(
    ("scopes", "script", "edited"),
    [
        (["Agent"], [], "mail someone"),
        (["Tool"], [_ai(_call("lookup", f"mail {_FLAG}", "c1"))], {"query": "x"}),
    ],
    ids=["agent", "tool"],
)
def test_escalation_task_lists_the_files_and_unwraps_the_edit(
    scopes: list[str], script: list[AIMessage], edited: Any
) -> None:
    run = _Run(script, _escalate(scopes, subagents=False))
    run.start(user=f"mail {_FLAG}")
    task = run.interrupts()[0].value

    inputs = json.loads(task.data["Inputs"])
    assert inputs["Files"] == {"cv.pdf": ""}
    assert task.data["ToolInputs"] == task.data["Inputs"]

    reviewed = json.dumps({**inputs, "Input": edited})
    run.resume({"action": "Approve", "data": {"ReviewedInputs": reviewed}})

    if scopes == ["Tool"]:
        assert run.calls == {"lookup": ["x"]}
    else:
        assert run.model.seen[0] == "mail someone"


def _named(name: str, action: dict[str, Any]) -> Any:
    guardrail = _pii(["Tool"], action)
    guardrail.name = name
    return guardrail


def test_another_guardrails_block_on_the_same_output_still_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    def evaluate(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        failed = self._name == "blocker" and _FLAG in str(input_data)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    )
    run = _LeakRun([_ai(_call("lookup", "plain", "c1"))])
    middleware = build_advanced_agent_guardrails(
        [_named("escalator", _escalate_action()), _named("blocker", _BLOCK_ACTION)],
        [
            StructuredTool.from_function(
                func=lambda query: "", name="lookup", description="x"
            )
        ],
    ).main
    run.graph = create_advanced_agent(
        model=run.model, tools=_leak_tools(run.calls), middleware=middleware
    )
    run.graph.checkpointer = InMemorySaver()

    with pytest.raises(AgentRuntimeError):
        run.start()
    assert run.interrupts() == []


@pytest.fixture
def asset_down(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    async def broken(name: str, folder: str | None) -> str:
        raise RuntimeError("asset service down")

    monkeypatch.setattr(
        "uipath_langchain.agent.tools.escalation_recipient._resolve_asset", broken
    )
    return _escalate_action(
        {"type": "AssetUserEmail", "assetName": "Reviewer", "folderPath": "Shared"}
    )


def test_unresolvable_recipient_ends_an_agent_escalation(
    asset_down: dict[str, Any],
) -> None:
    run = _Run([], ([], []))
    run.graph = create_advanced_agent(
        model=run.model,
        tools=_tools(run.calls),
        middleware=build_advanced_agent_guardrails([_pii(["Agent"], asset_down)]).main,
    )
    run.graph.checkpointer = InMemorySaver()

    with pytest.raises(AgentRuntimeError, match="could not be resolved"):
        run.start(user=f"mail {_FLAG}")
    assert run.model.seen == []


def test_unresolvable_recipient_ends_a_tool_input_escalation(
    asset_down: dict[str, Any],
) -> None:
    run = _Run([_ai(_call("lookup", f"mail {_FLAG}", "c1"))], ([], []))
    run.graph = create_advanced_agent(
        model=run.model,
        tools=_tools(run.calls),
        middleware=build_advanced_agent_guardrails(
            [_pii(["Tool"], asset_down)],
            [
                StructuredTool.from_function(
                    func=lambda query: "", name="lookup", description="x"
                )
            ],
        ).main,
    )
    run.graph.checkpointer = InMemorySaver()

    with pytest.raises(AgentRuntimeError, match="could not be resolved"):
        run.start()
    assert run.calls == {}


def test_unresolvable_recipient_ends_a_deferred_tool_output_escalation(
    asset_down: dict[str, Any],
) -> None:
    run = _LeakRun([_ai(_call("lookup", "plain", "c1"))])
    run.graph = create_advanced_agent(
        model=run.model,
        tools=_leak_tools(run.calls),
        middleware=build_advanced_agent_guardrails(
            [_pii(["Tool"], asset_down)],
            [
                StructuredTool.from_function(
                    func=lambda query: "", name="lookup", description="x"
                )
            ],
        ).main,
    )
    run.graph.checkpointer = InMemorySaver()

    with pytest.raises(AgentRuntimeError, match="could not be resolved"):
        run.start()
    assert run.model.seen == ["hi"]  # the flagged output never reached the model


def _edit(text: str) -> dict[str, Any]:
    """An approval with an edit, JSON-encoded as the app sends it back."""
    edited = json.dumps(text)
    return {
        "action": "Approve",
        "data": {"ReviewedOutputs": edited, "ReviewedInputs": edited},
    }


def _edit_object(edited: dict[str, Any]) -> dict[str, Any]:
    """An approval with an edit of an object, JSON-encoded as the app sends it back."""
    return {
        "action": "Approve",
        "data": {
            "ReviewedOutputs": json.dumps(edited),
            "ReviewedInputs": json.dumps(edited),
        },
    }


def _llm_and_tool_run(scopes: list[list[str]]) -> _LeakRun:
    run = _LeakRun([_ai(_call("lookup", "x", "c1"))])
    run.graph = create_advanced_agent(
        model=run.model,
        tools=_leak_tools(run.calls),
        middleware=build_advanced_agent_guardrails(
            [_pii(scope) for scope in scopes],
            [
                StructuredTool.from_function(
                    func=lambda query: "", name="lookup", description="x"
                )
            ],
        ).main,
    )
    run.graph.checkpointer = InMemorySaver()
    return run


def test_an_llm_input_check_listed_first_reviews_a_held_tool_output() -> None:
    run = _llm_and_tool_run([["Llm"], ["Tool"]])
    result = run.start()
    first = result["__interrupt__"][0].value.data

    assert first["ExecutionStage"] == "PreExecution"  # the model's input, first
    assert json.loads(first["Inputs"]) == {"lookup": f"lookup saw the {_FLAG} value"}
    result = run.resume(_edit_object({"lookup": "redacted"}))
    assert "__interrupt__" not in result  # the Tool guardrail checked the edit again
    assert run.model.seen[-1] == "redacted"


def test_a_tool_output_listed_first_is_reviewed_before_the_model_input_check() -> None:
    run = _llm_and_tool_run([["Tool"], ["Llm"]])
    result = run.start()
    first = result["__interrupt__"][0].value.data

    assert first["ExecutionStage"] == "PostExecution"  # the tool output, first
    assert first["Component"] == "lookup"
    result = run.resume(_edit("redacted"))
    assert "__interrupt__" not in result  # the model input check read the edit
    assert run.model.seen[-1] == "redacted"


def test_edit_to_the_agents_input_is_what_the_model_reads() -> None:
    run = _Run([], _escalate(["Agent"], subagents=False))
    run.start(user=f"mail {_FLAG}")

    run.resume(_edit("mail redacted"))

    assert run.model.seen[0] == "mail redacted"


def test_an_edit_of_parallel_tool_results_goes_to_each() -> None:
    run = _llm_and_tool_run([["Llm"]])
    run.model.messages = iter(
        [
            _ai(_call("lookup", "x", "c1"), _call("other", "y", "c2")),
            *[AIMessage(content="done")] * 5,
        ]
    )
    result = run.start()
    shown = json.loads(result["__interrupt__"][0].value.data["Inputs"])

    assert shown == {
        "lookup": f"lookup saw the {_FLAG} value",
        "other": f"other saw the {_FLAG} value",
    }
    result = run.resume(
        _edit_object({"lookup": "lookup saw a value", "other": "other saw a value"})
    )

    assert "__interrupt__" not in result
    assert run.model.seen[-1] == "other saw a value"
    assert not any(_FLAG in str(m.content) for m in result["messages"])


def _structured_run() -> _Run:
    final = AIMessage(
        content="",
        tool_calls=[{"name": "answer", "args": {"reply": f"mail {_FLAG}"}, "id": "a1"}],
    )
    run = _Run([final], _escalate(["Llm"], subagents=False))
    run.graph = create_advanced_agent(
        model=run.model,
        middleware=_escalate(["Llm"], subagents=False)[0],
        response_format=ToolStrategy(
            {
                "title": "answer",
                "type": "object",
                "properties": {"reply": {"type": "string"}},
            }
        ),
    )
    run.graph.checkpointer = InMemorySaver()
    return run


def test_an_edit_of_the_structured_answer_is_the_agents_output() -> None:
    run = _structured_run()
    result = run.start()
    shown = result["__interrupt__"][0].value.data["Outputs"]

    assert json.loads(shown) == {"answer": {"reply": f"mail {_FLAG}"}}
    result = run.resume(_edit_object({"answer": {"reply": "mail redacted"}}))

    assert "__interrupt__" not in result
    assert result["structured_response"] == {"reply": "mail redacted"}
    assert not any(_FLAG in str(m.content) for m in result["messages"])


def test_an_edit_of_the_structured_answer_that_breaks_it_ends_the_run() -> None:
    run = _structured_run()
    run.start()
    edit = _edit("mail redacted")

    with pytest.raises(AgentRuntimeError) as raised:
        run.resume(edit)

    assert "doesn't map back" in str(raised.value.error_info.detail)


def test_a_blocked_message_stays_blocked_when_another_follows() -> None:
    run = _Run(
        [],
        (
            build_advanced_agent_guardrails(
                [_pii(["Agent", "Llm"], _BLOCK_ACTION)], []
            ).main,
            [],
        ),
    )
    with pytest.raises(AgentRuntimeError):
        run.start(user=f"my card {_FLAG}")

    with pytest.raises(AgentRuntimeError):
        run.start(user="thanks, continue")  # same thread, the blocked one unanswered
    assert not any(_FLAG in seen for seen in run.model.seen)


def test_a_single_value_resume_answers_only_the_check_that_escalated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked: list[str] = []

    def evaluate(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        checked.append(self._name)
        failed = self._name == "first" and _FLAG in str(input_data)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    )
    first, second = _pii(["Tool"]), _pii(["Tool"])
    first.name, second.name = "first", "second"
    tools = [
        StructuredTool.from_function(
            func=lambda query: "", name="lookup", description="x"
        )
    ]
    run = _Run(
        [_ai(_call("lookup", f"mail {_FLAG}", "c1"))],
        (build_advanced_agent_guardrails([first, second], tools).main, []),
    )
    first_round = run.start()
    assert len(first_round["__interrupt__"]) == 1

    final = run.resume(_APPROVE)

    assert "__interrupt__" not in final
    assert "second" in checked
    assert run.calls == {"lookup": [f"mail {_FLAG}"]}


def test_tool_output_recipients_are_left_unassigned() -> None:
    recipient = {
        "type": "UserId",
        "source": "toolOutput",
        "toolName": "lookup",
        "outputPath": "owner",
    }
    assert _converted_action(_escalate_action(recipient)).recipient is None


def test_a_passing_result_does_not_escalate() -> None:
    passed = GuardrailValidationResult(
        result=GuardrailValidationResultType.PASSED, reason=""
    )
    assert (
        _converted_action(_escalate_action()).handle_validation_result(
            passed, "text", "pii"
        )
        is None
    )


def test_resolving_an_asset_without_io_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def needs_io(*_: Any, **__: Any) -> str:
        await asyncio.sleep(0)
        return "reviewer@example.com"

    monkeypatch.setattr(
        "uipath_langchain.agent.tools.escalation_recipient._resolve_asset", needs_io
    )
    asset = AssetRecipient.model_validate(
        {"type": "AssetUserEmail", "assetName": "Reviewer", "folderPath": "Shared"}
    )
    with pytest.raises(RuntimeError, match="needs I/O"):
        _resolve_without_io(asset)


def test_parallel_subagents_with_an_argument_recipient_finish() -> None:
    def task(call_id: str) -> dict[str, Any]:
        args = {"description": "look", "subagent_type": "general-purpose"}
        return {"name": "task", "args": args, "id": call_id}

    run = _argument_run(["Tool"], [_ai(task("t1"), task("t2"))], subagents=True)

    final = run.start(**_REVIEWER_INPUT)

    assert final["messages"][-1].content == "done"
    assert final[AGENT_INPUT_STATE_KEY] == _REVIEWER_INPUT[AGENT_INPUT_STATE_KEY]


def _fails_once(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    stage: str,
    always: frozenset[str] = frozenset(),
) -> list[tuple[str, str, str]]:
    """Fake service: ``name``'s first check at ``stage`` fails, ``always``' checks
    always fail, and any other passes.

    A check evaluated again on resume would pass and let the run through.
    """
    from uipath.platform.guardrails.decorators import GuardrailExecutionStage

    wanted = GuardrailExecutionStage(stage)
    seen: list[tuple[str, str, str]] = []

    def evaluate(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        at = getattr(enforcement, "stage", None)
        at_value = at.value if at is not None else ""
        failed = self._name in always or (
            self._name == name
            and at == wanted
            and not any(n == name and s == at_value for n, s, _ in seen)
        )
        seen.append((self._name, at_value, str(input_data)))
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    )
    return seen


@pytest.mark.parametrize("subagent", [False, True], ids=["main", "subagent"])
def test_a_tool_result_review_does_not_run_the_tool_again(
    monkeypatch: pytest.MonkeyPatch, subagent: bool
) -> None:
    seen = _fails_once(monkeypatch, "pii", "post")
    script = [_ai(_call("lookup", "a", "c1"))]
    run = _Run(
        [_task("look it up"), *script] if subagent else script,
        _escalate(["Tool"], subagents=subagent),
    )
    run.start()
    assert len(run.interrupts()) == 1
    assert run.calls == {"lookup": ["a"]}

    final = run.resume(_APPROVE)

    assert final["messages"][-1].content == "done"
    assert run.calls == {"lookup": ["a"]}
    outputs = [text for name, stage, text in seen if stage == "post"]
    assert outputs.count(outputs[0]) == 1


@pytest.mark.parametrize(
    ("scope", "stage", "script"),
    [
        ("Agent", "pre", []),
        ("Llm", "pre", []),
        ("Llm", "post", [_ai(_call("lookup", "a", "c1"))]),
        ("Tool", "pre", [_ai(_call("lookup", "a", "c1"))]),
        ("Tool", "post", [_ai(_call("lookup", "a", "c1"))]),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_reject_is_read_though_the_check_would_pass_on_resume(
    monkeypatch: pytest.MonkeyPatch, scope: str, stage: str, script: list[AIMessage]
) -> None:
    seen = _fails_once(monkeypatch, "pii", stage)
    run = _Run(script, _escalate([scope], subagents=False))
    run.start()
    assert len(run.interrupts()) == 1
    checks = len(seen)

    with pytest.raises(AgentRuntimeError) as exc:
        run.resume(_REJECT)

    assert exc.value.error_info.code.endswith("TERMINATION_GUARDRAIL_VIOLATION")
    assert len(seen) == checks
    # The LLM output check reviews the tool call itself, so a Reject stops the tool.
    ran = scope == "Tool" and stage == "post"
    assert run.calls.get("lookup", []) == (["a"] if ran else [])


def test_a_log_listed_after_an_escalation_leaves_its_review_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The Log also flags the answer: it used to make the escalation check it again.
    seen = _fails_once(monkeypatch, "escalator", "post", always=frozenset({"logger"}))
    escalator, logger_ = (
        _pii(["Llm"]),
        _pii(["Llm"], {"$actionType": "log", "severityLevel": "Warning"}),
    )
    escalator.name, logger_.name = "escalator", "logger"
    middleware = build_advanced_agent_guardrails(
        [escalator, logger_],
        [
            StructuredTool.from_function(
                func=lambda query: "", name="lookup", description="x"
            )
        ],
    ).main
    run = _Run([AIMessage(content="an answer")], (middleware, []))
    run.start()
    assert len(run.interrupts()) == 1

    with pytest.raises(AgentRuntimeError):
        run.resume(_REJECT)

    assert [n for n, s, _ in seen if s == "post"].count("escalator") == 1


class _PromptModel(_CountingModel):
    """Scripted model that records the whole last message of every call."""

    prompts: list[str] = []

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.prompts.append(str(messages[-1].content))
        return super()._generate(messages, *args, **kwargs)


def test_an_edit_of_a_forks_task_reaches_the_fork_after_a_resume() -> None:
    middleware = _escalate(["Llm"], subagents=True)
    run = _Run([], middleware)
    run.model = _PromptModel(
        messages=iter(
            [
                _ai(
                    {
                        "name": "task",
                        "args": {
                            "description": f"check {_FLAG}",
                            "subagent_type": "reviewer",
                        },
                        "id": "task_1",
                    }
                ),
                *[AIMessage(content="done")] * 10,
            ]
        )
    )
    run.model.prompts = []
    saver = InMemorySaver()

    def graph() -> Any:
        """A new graph on the same checkpoints, as a resumed job builds."""
        built = create_advanced_agent(
            model=run.model,
            tools=_tools(run.calls),
            middleware=middleware[0],
            subagent_middleware=middleware[1],
            subagents=cast(
                Any,
                [
                    {
                        "name": "reviewer",
                        "description": "reviews",
                        "mode": "fork",
                        "system_prompt": "Act as a reviewer.",
                    }
                ],
            ),
        )
        built.checkpointer = saver
        return built

    run.graph = graph()
    run.start()
    run.resume(_APPROVE)  # the main agent's call to the fork, as it wrote it
    (review,) = run.interrupts()
    shown = json.loads(review.value.data["Inputs"])
    run.graph = graph()
    run.resume(_edit_object({"User prompt": "check redacted"}))

    assert shown == {"User prompt": f"check {_FLAG}"}
    fork_prompt = run.model.prompts[1]
    assert fork_prompt.endswith("Act as a reviewer.\n\ncheck redacted")
    assert "prior conversation" in fork_prompt


_CV_ID = "11111111-1111-1111-1111-111111111111"
_HELD_CV: dict[str, Any] = {
    JOB_ATTACHMENTS_STATE_KEY: {
        _CV_ID: {"ID": _CV_ID, "FullName": "cv.pdf", "MimeType": "application/pdf"}
    }
}


@pytest.fixture
def flags_every_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake service: fails any check it is given a file with, and reads that file."""

    def evaluate(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        ids = [a.id for a in attachments or []]
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if ids
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if ids else "",
            inspected_attachment_ids=ids,
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    )


def _llm_files_escalate() -> tuple[list[Any], list[Any]]:
    converted = build_advanced_agent_guardrails(
        [_pii(["Llm"], detection_scope="Files")]
    )
    return converted.main, converted.subagents


def _files_listed(run: _Run, side: str = "Inputs") -> list[str]:
    (task,) = run.interrupts()
    return list(json.loads(task.value.data[side])["Files"])


@pytest.mark.usefixtures("flags_every_file")
def test_a_subagent_does_not_escalate_again_a_file_its_parent_approved() -> None:
    run = _Run([_task("read the CV")], _llm_files_escalate())

    run.start(**_HELD_CV)
    assert _files_listed(run) == ["cv.pdf"]
    final = run.resume(_APPROVE)

    assert "__interrupt__" not in final
    assert final["messages"][-1].content == "done"


@pytest.mark.usefixtures("flags_every_file")
def test_a_resumed_subagent_still_skips_the_files_its_parent_sent() -> None:
    """The subagent's answer names the CV and is reviewed; once resumed, its next
    input check doesn't send the CV again."""
    read = _ai(
        {"name": "read_document", "args": {"document": {"ID": _CV_ID}}, "id": "r1"}
    )
    run = _Run(
        [_task("read the CV"), read],
        _llm_files_escalate(),
        tools=[_reader([])],
    )

    run.start(**_HELD_CV)
    run.resume(_APPROVE)
    assert _files_listed(run, "Outputs") == ["cv.pdf"]
    final = run.resume(_APPROVE)

    assert "__interrupt__" not in final
    assert final["messages"][-1].content == "done"


def test_a_file_a_subagent_escalated_on_is_not_sent_again_after_the_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The subagent hands back its record when it ends, the resumed run included,
    so its parent's next check raises no second task for the same file."""
    patch_orchestrator(monkeypatch, existing={CHILD_ID: "rpa.md"})
    sent: list[list[str]] = []

    def evaluate(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        ids = [a.id for a in attachments or []]
        if enforcement.stage == GuardrailExecutionStage.PRE:
            sent.append(ids)
        failed = CHILD_ID in ids
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
            inspected_attachment_ids=ids,
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    )
    converted = build_advanced_agent_guardrails(
        [_pii(["Llm"], detection_scope="Files")], []
    )
    read = _ai(
        {"name": "read_document", "args": {"document": {"ID": CHILD_ID}}, "id": "r1"}
    )
    run = _Run(
        [_task("read the file"), read, AIMessage(content="read")],
        (converted.main, converted.subagents),
        tools=[_reader([])],
    )

    run.start()
    assert len(run.interrupts()) == 1
    run.resume(_APPROVE)

    assert run.interrupts() == []
    assert sent == [[], [], [CHILD_ID], []]
