"""Run a low-code agent with guardrails and record everything a user could see.

The guardrail service and Action Center are faked at the SDK boundary the guard
nodes end in. The graph is driven as the UiPath runtime drives it: until it
interrupts, then resumed with the completed Action Center task.
"""

import copy
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.messages.content import create_tool_call
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, TypeAdapter
from uipath.agent.models.agent import AgentGuardrail
from uipath.core.guardrails import (
    DeterministicGuardrailsService,
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.action_center._tasks_service import TasksService
from uipath.platform.action_center.tasks import Task, TaskRecipient
from uipath.platform.errors import EnrichedException, GuardrailValidationTimeoutError
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    GuardrailAttachment,
    GuardrailScope,
    GuardrailsService,
    GuardrailTerminationMode,
)
from uipath.runtime.errors import UiPathBaseRuntimeError

from uipath_langchain.agent.react.agent import create_agent
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.tools.internal_tools.schema_utils import (
    JOB_ATTACHMENT_DEFINITION,
)

from .conftest import guardrails_for

BASE_URL = "https://cloud.uipath.test/parity-org/parity-tenant"
ENVIRONMENT = {
    "UIPATH_URL": BASE_URL,
    "UIPATH_ACCESS_TOKEN": "parity-token",
    "UIPATH_TENANT_NAME": "ParityTenant",
    "UIPATH_TENANT_ID": "11111111-1111-1111-1111-111111111111",
    "UIPATH_ORGANIZATION_ID": "22222222-2222-2222-2222-222222222222",
    "UIPATH_FOLDER_KEY": "33333333-3333-3333-3333-333333333333",
    "UIPATH_PROCESS_UUID": "44444444-4444-4444-4444-444444444444",
    "UIPATH_TRACE_ID": "55555555555555555555555555555555",
    "UIPATH_PROCESS_VERSION": "1.0.7",
    "PROJECT_KEY": "66666666-6666-6666-6666-666666666666",
}
UNSET_ENVIRONMENT = ("UIPATH_PROJECT_ID", "UIPATH_JOB_KEY", "UIPATH_FOLDER_PATH")

LOOKUP = "lookup_customer"
NOTIFY = "notify_team"
FILES = "read_file"

CV_ID = "0b6f3a2d-5e4c-4b1a-8f9e-1d2c3b4a5f60"

_GUARDRAIL = TypeAdapter(AgentGuardrail)

_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task": {"type": "string"},
        "reviewer": {"type": "string"},
        "cv": {"$ref": "#/definitions/job-attachment"},
    },
    "required": ["task"],
    "definitions": {"job-attachment": JOB_ATTACHMENT_DEFINITION},
}
_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


Outcome = GuardrailValidationResult | BaseException
"""What the guardrail service answers one request with: a verdict, or a raised error."""


def passed(reason: str = "No issues found.") -> GuardrailValidationResult:
    """A passing verdict."""
    return GuardrailValidationResult(
        result=GuardrailValidationResultType.PASSED, reason=reason
    )


def failed(
    reason: str = "Violation found.",
    *,
    error_type: GuardrailValidationErrorType | None = None,
    flagged: Sequence[str] | None = None,
) -> GuardrailValidationResult:
    """A failed verdict, fail-closed when ``error_type`` is set."""
    data: dict[str, Any] = {"result": "validation_failed", "reason": reason}
    if error_type is not None:
        data["errorType"] = error_type.value
    if flagged is not None:
        data["flaggedAttachmentIds"] = list(flagged)
    return GuardrailValidationResult.model_validate(data)


def not_entitled(
    result: GuardrailValidationResultType = (
        GuardrailValidationResultType.ENTITLEMENTS_MISSING
    ),
    reason: str = "Guardrail entitlement is missing.",
) -> GuardrailValidationResult:
    """What the SDK makes of a 403 entitlement or feature answer."""
    return GuardrailValidationResult(result=result, reason=reason)


_VALIDATE_URL = f"{BASE_URL}/agentsruntime_/api/execution/guardrails/validate"


def http_error(status: int, body: str = '{"message": "Service failure"}') -> Exception:
    """The error the SDK raises for an HTTP error answer."""
    request = httpx.Request("POST", _VALIDATE_URL)
    response = httpx.Response(status, request=request, text=body)
    return EnrichedException(
        httpx.HTTPStatusError(str(status), request=request, response=response)
    )


def timeout(guardrail_name: str) -> Exception:
    """The error the SDK raises when the service does not answer in time."""
    return GuardrailValidationTimeoutError(
        guardrail_name, 150.0, request=httpx.Request("POST", _VALIDATE_URL)
    )


def connection_error() -> Exception:
    """The error the SDK raises when it cannot reach the service."""
    return httpx.ConnectError(
        "connection refused", request=httpx.Request("POST", _VALIDATE_URL)
    )


def call(name: str, args: dict[str, Any], call_id: str) -> Any:
    """One tool call of a scripted answer."""
    return create_tool_call(name=name, args=args, id=call_id)


def answer(*calls: Any, text: str = "", message_id: str | None = None) -> AIMessage:
    """A scripted model answer."""
    return AIMessage(content=text, tool_calls=list(calls), id=message_id)


def finish(text: str = "Done.", call_id: str = "end") -> AIMessage:
    """A scripted answer that ends the run with ``text`` as the agent output."""
    return answer(call("end_execution", {"answer": text}, call_id))


def review(
    action: str | None = "Approve",
    *,
    reviewed_inputs: str | None = None,
    reviewed_outputs: str | None = None,
    reason: str | None = None,
    by: str | None = "Reviewer One",
) -> Task:
    """A completed Action Center task as the runtime resumes a job with it."""
    data: dict[str, Any] = {}
    if reviewed_inputs is not None:
        data["ReviewedInputs"] = reviewed_inputs
    if reviewed_outputs is not None:
        data["ReviewedOutputs"] = reviewed_outputs
    if reason is not None:
        data["Reason"] = reason
    completed_by = (
        {"displayName": by, "emailAddress": "reviewer@parity.test"} if by else None
    )
    return Task(
        id=9000, action=action, data=data, status=2, completed_by_user=completed_by
    )


ToolOutput = Any | Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class World:
    """What the outside world of a generated scenario answers, as functions.

    Attributes:
        verdict_of: The service's answer to a request (its body), given how many
            requests of that guardrail, scope and stage came before it.
        review_of: What a pending interrupt is resumed with, given its value.
        task_creation_fails: Whether Action Center fails to create a task.
        asset_value: What an asset recipient resolves to; ``None`` fails the
            lookup. Assets are not faked when unset.
        rule_fails: Whether the rule engine raises, given the custom guardrail's
            name, the stage (``pre`` or ``post``) and how often it ran before.
        max_resumes: How often a run is resumed before it is left suspended.
    """

    verdict_of: Callable[[Mapping[str, Any], int], "Outcome"]
    review_of: Callable[[Any], Any]
    task_creation_fails: bool = False
    asset_value: str | None = "asset@parity.test"
    rule_fails: Callable[[str, str, int], bool] | None = None
    max_resumes: int = 8


@dataclass(frozen=True)
class Scenario:
    """One low-code agent run with guardrails.

    Attributes:
        name: The scenario id.
        guardrails: ``agent.json`` guardrail definitions, in order.
        answers: The model's answers, in order.
        verdicts: Per guardrail name, the service's answers in order; then passes.
        tool_outputs: Per tool name, what each call returns in order; then "ok".
        reviews: What each interrupt is resumed with, in order: a completed task
            for an escalation.
        agent_input: The job input.
        prompt: The user message content; by default it names the input's task.
        for_evals: Whether guardrails are built for an evaluation run.
        rows: The plan rows the scenario covers.
        tools: The tools the agent has; all of them when unset.
        output_schema: The agent's output schema; ``{"answer": str}`` when unset.
        world: The outside world as functions; replaces ``verdicts`` and
            ``reviews`` when set.
    """

    name: str
    guardrails: tuple[dict[str, Any], ...]
    answers: tuple[AIMessage, ...]
    verdicts: Mapping[str, tuple[Outcome, ...]] = field(default_factory=dict)
    tool_outputs: Mapping[str, tuple[ToolOutput, ...]] = field(default_factory=dict)
    reviews: tuple[Any, ...] = ()
    agent_input: Mapping[str, Any] = field(
        default_factory=lambda: {"task": "Find Ada Lovelace's account."}
    )
    prompt: Any = None
    for_evals: bool = False
    rows: tuple[str, ...] = ()
    tools: tuple[str, ...] | None = None
    output_schema: Mapping[str, Any] | None = None
    world: World | None = None

    def __str__(self) -> str:
        return self.name

    def agent_tools(self, tools: list[BaseTool]) -> list[BaseTool]:
        """The tools of ``tools`` the agent has."""
        return [t for t in tools if self.tools is None or t.name in self.tools]

    @property
    def agent_output_schema(self) -> Mapping[str, Any]:
        """The agent's output schema."""
        return self.output_schema or _OUTPUT_SCHEMA


def validator(
    name: str,
    scopes: Sequence[str],
    action: dict[str, Any],
    *,
    validator_type: str = "pii_detection",
    tools: Sequence[str] | None = None,
    detection_scope: str | None = None,
    enabled_for_evals: bool = True,
) -> dict[str, Any]:
    """An ``agent.json`` built-in validator guardrail."""
    parameters: list[dict[str, Any]] = [
        {"$parameterType": "enum-list", "id": "entities", "value": ["Person"]}
    ]
    if detection_scope is not None:
        parameters.append(
            {"$parameterType": "enum", "id": "detectionScope", "value": detection_scope}
        )
    selector: dict[str, Any] = {"scopes": list(scopes)}
    if tools is not None:
        selector["matchNames"] = list(tools)
    return {
        "$guardrailType": "builtInValidator",
        "id": f"id-{name}",
        "name": name,
        "description": f"Checks {name}.",
        "enabledForEvals": enabled_for_evals,
        "selector": selector,
        "validatorType": validator_type,
        "validatorParameters": parameters,
        "action": action,
    }


def custom(
    name: str,
    tool: str,
    rules: Sequence[dict[str, Any]],
    action: dict[str, Any],
    *,
    scopes: Sequence[str] = ("Tool",),
    enabled_for_evals: bool = True,
) -> dict[str, Any]:
    """An ``agent.json`` custom guardrail of rules on a tool's fields."""
    return {
        "$guardrailType": "custom",
        "id": f"id-{name}",
        "name": name,
        "description": f"Rules {name}.",
        "enabledForEvals": enabled_for_evals,
        "selector": {"scopes": list(scopes), "matchNames": [tool]},
        "rules": list(rules),
        "action": action,
    }


def word_rule(
    path: str, source: str, operator: str, value: str | None
) -> dict[str, Any]:
    """A word rule on one field of a tool's input or output."""
    rule: dict[str, Any] = {
        "$ruleType": "word",
        "fieldSelector": {
            "$selectorType": "specific",
            "fields": [{"path": path, "source": source}],
        },
        "operator": operator,
    }
    if value is not None:
        rule["value"] = value
    return rule


def always_rule(source: str) -> dict[str, Any]:
    """A rule that always fires for the stage of ``source``."""
    return {"$ruleType": "always", "applyTo": source}


def block(reason: str = "Not allowed.") -> dict[str, Any]:
    """An ``agent.json`` Block action."""
    return {"$actionType": "block", "reason": reason}


def log(severity: str = "Warning", message: str | None = None) -> dict[str, Any]:
    """An ``agent.json`` Log action."""
    action: dict[str, Any] = {"$actionType": "log", "severityLevel": severity}
    if message is not None:
        action["message"] = message
    return action


def filter_fields(*fields_: tuple[str, str]) -> dict[str, Any]:
    """An ``agent.json`` Filter action removing ``(path, source)`` fields."""
    return {
        "$actionType": "filter",
        "fields": [{"path": path, "source": source} for path, source in fields_],
    }


def escalate(recipient: dict[str, Any] | None = None) -> dict[str, Any]:
    """An ``agent.json`` Escalate action."""
    return {
        "$actionType": "escalate",
        "app": {
            "name": "GuardrailReview",
            "folderName": "/Shared/Review",
            "version": 1,
        },
        "recipient": recipient
        or {"type": "UserEmail", "value": "admin@parity.test", "displayName": "Admin"},
    }


class _LookupArgs(BaseModel):
    name: str = Field(description="Who to look up.")
    note: str = Field(default="", description="A note for the record.")
    urgent: bool = Field(default=False, description="Whether it is urgent.")


class _NotifyArgs(BaseModel):
    message: str = Field(description="What to tell the team.")


class _FileArgs(BaseModel):
    attachment: dict[str, Any] = Field(description="The file to read.")
    question: str = Field(description="What to find in it.")


_TOOL_ARGS: dict[str, type[BaseModel]] = {
    LOOKUP: _LookupArgs,
    NOTIFY: _NotifyArgs,
    FILES: _FileArgs,
}


def _tools(
    outputs: Mapping[str, tuple[ToolOutput, ...]],
    calls: list[tuple[str, dict[str, Any]]],
) -> list[BaseTool]:
    tools: list[BaseTool] = []
    for name, schema in _TOOL_ARGS.items():
        queue = copy.deepcopy(list(outputs.get(name, ())))

        def run(_name: str = name, _queue: list[Any] = queue, **kwargs: Any) -> Any:
            calls.append((_name, kwargs))
            result = _queue.pop(0) if _queue else "ok"
            return result(kwargs) if callable(result) else result

        tools.append(
            StructuredTool.from_function(
                func=run,
                name=name,
                description=f"The {name} tool.",
                args_schema=schema,
            )
        )
    return tools


class ScriptExhausted(Exception):
    """The model was called more often than the scenario scripted."""


class _StubChatAnthropic(ChatAnthropic):
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


def _scripted_model(answers: Sequence[AIMessage], seen: list[list[Any]]) -> Any:
    queue = [message.model_copy(deep=True) for message in answers]
    model: Any = _StubChatAnthropic.model_construct(model="claude-parity")
    model.model_details = {}
    model.bind_tools = lambda *args, **kwargs: model

    async def ainvoke(messages: Sequence[AnyMessage], *args: Any, **kwargs: Any) -> Any:
        seen.append([message_view(message) for message in messages])
        if not queue:
            raise ScriptExhausted("the model was called more often than scripted")
        return queue.pop(0)

    model.ainvoke = ainvoke
    return model


@dataclass
class _Service:
    verdicts: dict[str, list[Outcome]]
    requests: list[dict[str, Any]] = field(default_factory=list)
    verdict_of: Callable[[Mapping[str, Any], int], Outcome] | None = None

    def evaluate_guardrail(
        self,
        input_data: str | dict[str, Any],
        guardrail: BuiltInValidatorGuardrail,
        *,
        attachments: list[GuardrailAttachment] | None = None,
        termination_mode: GuardrailTerminationMode | None = None,
        scope: GuardrailScope | None = None,
        execution_stage: str | None = None,
        action_type: str | None = None,
    ) -> GuardrailValidationResult:
        body = GuardrailsService._build_validate_payload(
            input_data,
            guardrail,
            attachments,
            termination_mode,
            scope=scope,
            execution_stage=execution_stage,
            action_type=action_type,
        )
        body.pop("parameters", None)
        if self.verdict_of is not None:
            key = ("guardrailName", "scope", "executionStage")
            before = sum(
                all(r.get(k) == body.get(k) for k in key) for r in self.requests
            )
            self.requests.append(body)
            outcome = self.verdict_of(copy.deepcopy(body), before)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        self.requests.append(body)
        queue = self.verdicts.get(guardrail.name) or []
        outcome = queue.pop(0) if queue else passed()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@dataclass
class _ActionCenter:
    tasks: list[dict[str, Any]] = field(default_factory=list)
    fails: bool = False

    async def create_async(
        self,
        title: str,
        data: dict[str, Any] | None = None,
        *,
        app_name: str | None = None,
        app_folder_path: str | None = None,
        recipient: TaskRecipient | None = None,
        **kwargs: Any,
    ) -> Task:
        if self.fails:
            request = httpx.Request("POST", f"{BASE_URL}/orchestrator_/tasks/AppTasks")
            response = httpx.Response(500, request=request, text='{"message": "Down"}')
            raise EnrichedException(
                httpx.HTTPStatusError("500", request=request, response=response)
            )
        self.tasks.append(
            {
                "title": title,
                "data": copy.deepcopy(data),
                "app_name": app_name,
                "app_folder_path": app_folder_path,
                "recipient": (
                    recipient.model_dump(mode="json", by_alias=True)
                    if recipient is not None
                    else None
                ),
                "other": {k: v for k, v in kwargs.items() if v is not None},
            }
        )
        task_id = 1000 + len(self.tasks)
        return Task(
            id=task_id,
            key=f"task-key-{task_id}",
            title=title,
            data=data,
            status=0,
        )


class _LogRecorder(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list[tuple[str, str, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append((record.name, record.levelname, record.getMessage()))


@dataclass
class Observation:
    """Everything one run showed, normalised for comparison with another run.

    Attributes:
        requests: The guardrail service requests, as sent, in order.
        tasks: The Action Center tasks created, with their full data.
        interrupts: Every interrupt the run suspended on: type and payload.
        nodes: The graph nodes run, in order, subgraph nodes as ``parent/child``.
        output: The job output, when the run finished.
        error: The job error, when the run failed.
        messages: The final messages of the run.
        model_inputs: The messages each model call received.
        logs: Log lines under ``uipath_langchain`` at INFO and above.
        tool_calls: The arguments each tool call received, in order.
    """

    requests: list[dict[str, Any]] = field(default_factory=list)
    tasks: list[dict[str, Any]] = field(default_factory=list)
    interrupts: list[dict[str, Any]] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)
    output: Any = None
    error: dict[str, Any] | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    model_inputs: list[list[dict[str, Any]]] = field(default_factory=list)
    logs: list[tuple[str, str, str]] = field(default_factory=list)
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    @property
    def error_code(self) -> str | None:
        """The error code without its prefix, when the run failed."""
        if self.error is None:
            return None
        return str(self.error.get("code", "")).rsplit(".", 1)[-1]

    def nodes_under(self, parent: str) -> list[str]:
        """The subgraph nodes run under ``parent``, in order."""
        prefix = f"{parent}/"
        return [node[len(prefix) :] for node in self.nodes if node.startswith(prefix)]


def message_view(message: Any) -> dict[str, Any]:
    """The parts of a message a user or the model can see."""
    view: dict[str, Any] = {
        "type": message.type,
        "content": copy.deepcopy(message.content),
    }
    if isinstance(message, AIMessage) and message.tool_calls:
        view["tool_calls"] = [
            {"name": c["name"], "id": c["id"], "args": copy.deepcopy(c["args"])}
            for c in message.tool_calls
        ]
    if message.type == "tool":
        view["tool_call_id"] = message.tool_call_id
        view["status"] = message.status
    view["id"] = message.id
    return view


def _error_view(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, UiPathBaseRuntimeError):
        info = exc.error_info
        view: dict[str, Any] = {
            "code": info.code,
            "title": info.title,
            "detail": info.detail,
            "category": getattr(info.category, "value", info.category),
            "status": info.status,
        }
        review_data = getattr(exc, "escalation_review_data", None)
        if review_data is not None:
            view["review_data"] = review_data
        return view
    return {"type": type(exc).__name__, "message": str(exc)}


def _interrupt_view(value: Any) -> dict[str, Any]:
    payload = (
        value.model_dump(mode="json", exclude_none=True)
        if isinstance(value, BaseModel)
        else value
    )
    return {"type": type(value).__name__, "value": payload}


_TASK_SUFFIX = re.compile(r":[^|/]*$")


def _node_path(namespace: tuple[str, ...], name: str) -> str:
    parents = [_TASK_SUFFIX.sub("", part) for part in namespace]
    return "/".join([*parents, name])


def _normalise_ids(observation: Observation) -> None:
    """Replace generated message ids by their order of first appearance."""
    known: dict[str, str] = {}

    def stable(message_id: Any) -> Any:
        if not isinstance(message_id, str):
            return message_id
        return known.setdefault(message_id, f"msg-{len(known) + 1}")

    for view in [
        *observation.messages,
        *(v for m in observation.model_inputs for v in m),
    ]:
        view["id"] = stable(view.get("id"))


def _prompt(scenario: Scenario) -> Callable[[Any], list[SystemMessage | HumanMessage]]:
    def messages(state: Any) -> list[SystemMessage | HumanMessage]:
        content = (
            f"Task: {state.task}"
            if scenario.prompt is None
            else copy.deepcopy(scenario.prompt)
        )
        return [
            SystemMessage(content="You look up customers. Use the tools."),
            HumanMessage(content=content),
        ]

    return messages


async def run_scenario(scenario: Scenario) -> Observation:
    """Run ``scenario`` and record what it showed."""
    observation = Observation()
    service = _Service(
        verdicts={name: list(queue) for name, queue in scenario.verdicts.items()}
    )
    action_center = _ActionCenter()
    recorder = _LogRecorder()
    package_logger = logging.getLogger("uipath_langchain")
    previous_level = package_logger.level

    with pytest.MonkeyPatch.context() as patch:
        for key, value in ENVIRONMENT.items():
            patch.setenv(key, value)
        for key in UNSET_ENVIRONMENT:
            patch.delenv(key, raising=False)
        fake_world(patch, scenario, service, action_center)
        package_logger.addHandler(recorder)
        package_logger.setLevel(logging.INFO)
        try:
            await _drive(scenario, observation)
        finally:
            package_logger.removeHandler(recorder)
            package_logger.setLevel(previous_level)

    observation.requests = service.requests
    observation.tasks = action_center.tasks
    observation.logs = recorder.lines
    _normalise_ids(observation)
    return observation


def fake_world(
    patch: pytest.MonkeyPatch,
    scenario: Scenario,
    service: _Service,
    action_center: _ActionCenter,
) -> None:
    """Answer the guardrail service, Action Center and the scenario's world."""
    world = scenario.world
    if world is not None:
        service.verdict_of = world.verdict_of
        action_center.fails = world.task_creation_fails
    patch.setattr(GuardrailsService, "evaluate_guardrail", _bound(service))
    patch.setattr(TasksService, "create_async", _bound_async(action_center))
    if world is None:
        return
    value = world.asset_value

    async def resolve_asset(asset_name: str, folder_path: str | None) -> str:
        if value is None:
            raise ValueError(
                f"Failed to resolve asset '{asset_name}' in folder '{folder_path}': "
                "Asset not found."
            )
        return value

    patch.setattr(
        "uipath_langchain.agent.tools.escalation_recipient._resolve_asset",
        resolve_asset,
    )
    if world.rule_fails is not None:
        _fail_rules(patch, world.rule_fails)


def _fail_rules(
    patch: pytest.MonkeyPatch, fails: Callable[[str, str, int], bool]
) -> None:
    runs: dict[tuple[str, str], int] = {}

    def failing(stage: str, original: Any) -> Any:
        def evaluate(self: Any, *args: Any, **kwargs: Any) -> Any:
            guardrail = kwargs.get("guardrail") or args[-1]
            key = (guardrail.name, stage)
            before = runs.get(key, 0)
            runs[key] = before + 1
            if fails(guardrail.name, stage, before):
                raise RuntimeError(f"The rule engine failed on {guardrail.name}.")
            return original(self, *args, **kwargs)

        return evaluate

    for stage in ("pre", "post"):
        name = f"evaluate_{stage}_deterministic_guardrail"
        patch.setattr(
            DeterministicGuardrailsService,
            name,
            failing(stage, getattr(DeterministicGuardrailsService, name)),
        )


def _bound(service: _Service) -> Any:
    def evaluate_guardrail(_self: Any, *args: Any, **kwargs: Any) -> Any:
        return service.evaluate_guardrail(*args, **kwargs)

    return evaluate_guardrail


def _bound_async(action_center: _ActionCenter) -> Any:
    async def create_async(_self: Any, *args: Any, **kwargs: Any) -> Task:
        return await action_center.create_async(*args, **kwargs)

    return create_async


async def _drive(scenario: Scenario, observation: Observation) -> None:
    tools = scenario.agent_tools(_tools(scenario.tool_outputs, observation.tool_calls))
    try:
        definitions = [
            _GUARDRAIL.validate_python(copy.deepcopy(g)) for g in scenario.guardrails
        ]
        guardrails = guardrails_for(definitions, tools, for_evals=scenario.for_evals)
        graph: Any = create_agent(
            _scripted_model(scenario.answers, observation.model_inputs),
            tools,
            _prompt(scenario),
            input_schema=create_model(_INPUT_SCHEMA),
            output_schema=create_model(dict(scenario.agent_output_schema)),
            guardrails=guardrails,
        ).compile(checkpointer=InMemorySaver())
    except Exception as exc:
        observation.error = _error_view(exc)
        return

    config: Any = {"configurable": {"thread_id": f"parity-{scenario.name}"}}
    reviews = list(scenario.reviews)
    step: Any = dict(scenario.agent_input)
    world = scenario.world
    resumes = 0
    try:
        while True:
            async for namespace, _mode, chunk in graph.astream(
                step, config, stream_mode=["tasks"], subgraphs=True
            ):
                if "input" in chunk:
                    observation.nodes.append(_node_path(namespace, chunk["name"]))
            snapshot = await graph.aget_state(config)
            pending = list(snapshot.interrupts)
            if not pending:
                observation.output = _output(
                    snapshot.values, scenario.agent_output_schema
                )
                break
            observation.interrupts.extend(_interrupt_view(i.value) for i in pending)
            if world is not None:
                if resumes >= world.max_resumes:
                    break
                resumes += 1
                step = Command(resume={i.id: world.review_of(i.value) for i in pending})
                continue
            if not reviews:
                break
            step = Command(resume=reviews.pop(0))
    except Exception as exc:
        observation.error = _error_view(exc)
    snapshot = await graph.aget_state(config)
    observation.messages = [
        message_view(m) for m in snapshot.values.get("messages", [])
    ]


def _output(
    values: Mapping[str, Any], schema: Mapping[str, Any] = _OUTPUT_SCHEMA
) -> Any:
    return {key: values[key] for key in schema["properties"] if key in values}


def observation_diff(left: Observation, right: Observation) -> str:
    """A readable account of every field where two observations differ."""
    return golden_diff(golden_view(left), golden_view(right))


def golden_view(observation: Observation) -> dict[str, Any]:
    """The observation as JSON, the form a golden holds."""
    return json.loads(json.dumps(asdict(observation), default=str))


def golden_diff(expected: Mapping[str, Any], observed: Mapping[str, Any]) -> str:
    """A readable account of every field where an observation differs from a golden."""
    parts: list[str] = []
    for item in fields(Observation):
        left = expected.get(item.name)
        right = observed.get(item.name)
        if left == right:
            continue
        parts.append(
            f"--- {item.name}\n"
            f"expected: {json.dumps(left, indent=2)}\n"
            f"observed: {json.dumps(right, indent=2)}"
        )
    return "\n".join(parts)
