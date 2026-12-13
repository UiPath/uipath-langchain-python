"""Base class for built-in UiPath guardrail middlewares."""

import ast
import asyncio
import copy
import dataclasses
import json
import logging
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from enum import Enum
from functools import partial
from typing import Any, Literal, Sequence, cast
from uuid import uuid4

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    after_agent,
    before_agent,
    wrap_tool_call,
)
from langchain.agents.structured_output import ProviderStrategyBinding
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command
from opentelemetry import context as otel_context
from opentelemetry import trace
from pydantic import BaseModel, TypeAdapter
from uipath.core.guardrails import (
    DeterministicGuardrail,
    DeterministicGuardrailsService,
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform import UiPath
from uipath.platform.attachments import Attachment
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import (
    DETECTION_SCOPE_PARAMETER_ID,
    BuiltInValidatorGuardrail,
    DetectionScope,
    GuardrailAttachment,
    detection_scope_includes_files,
)
from uipath.platform.guardrails.decorators import (
    GuardrailExecutionStage,
    LogAction,
    LoggingSeverityLevel,
)
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.attachments.job_attachments import (
    files_read,
    files_sent_key,
    referenced_guardrail_attachments,
    unsent_attachments,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    centralized_guardrail_error,
)
from uipath_langchain.agent.messages.guardrail_payloads import (
    ForkTask,
    Payload,
    answer_payload,
    apply_answer_edit,
    apply_input_edit,
    input_payload,
    payload_text,
    read_fork_task,
)

from .._action_context import (
    GuardrailActionContext,
    _action_context,
    component_label,
)
from .._observer import (
    ActionOutcome,
    GuardrailActionEvent,
    GuardrailCheckEvent,
    GuardrailCheckInfo,
    observe_action,
    observe_check,
)
from .._reviews import (
    GuardrailReview,
    GuardrailReviewOutcome,
    GuardrailReviewTracker,
    action_assignee,
    action_review_details,
    noting_review_outcomes,
    reading_answers,
    review_outcome,
    review_tracker,
)
from ..models import GuardrailAction
from ._attachments import (
    NO_TEXT_PLACEHOLDER,
    build_registry,
    output_references,
    registry_references,
    tool_result_references,
)
from ._enforcement import EnforcementContext, action_type
from ._grouping import (
    checked_container_context,
    fail_running_container,
    guardrail_stage,
    guardrails_in_use,
    register_guardrail_node,
)
from ._held_results import (
    _HELD_PREFIX,
    _REVIEW_UNFINISHED,
    _as_released,
    _content_after,
    _held_after_edits,
    _held_in,
    _held_key,
    _hold,
    _released,
    _tool_checks,
    _tool_message,
    _with_held_results,
    _with_output_edit,
)
from ._nodes import (
    _HOOK_STAGES,
    StateHook,
    _AfterAgentNode,
    _AfterModelNode,
    _BeforeAgentNode,
    _BeforeModelNode,
    _ModelGuardrailHook,
    _ToolOutputActionNode,
    _ToolOutputNode,
    _WithInputCheck,
    _WithInputCheckAndOutputAction,
    _WithOutputAction,
)
from ._options import GuardrailOptions
from ._review_spans import action_span_id, review_task_spans
from ._spans import (
    current_span_context,
    filter_attributes,
    guardrail_action_span,
    guardrail_evaluation_span,
    record_action_span,
    runtime_error_text,
    set_rule_check_result,
    set_validation_result,
    span_guid,
)
from ._tool_args import (
    _call_key,
    _cleared_call,
    _cleared_key,
    _tool_input,
    _was_cleared,
    _with_tool_args,
)
from ._utils import (
    convert_block_exception,
    create_modified_tool_request,
    extract_text_from_messages,
    sanitize_tool_name,
)
from ._verdicts import (
    _FILES_SENT_KEY,
    _OUTPUT_ACTIONS_KEY,
    _acting_on,
    _checked_at,
    _evaluation_error,
    _last_ai_message,
    _mark_pending,
    _pending,
    _pending_answers,
    _pending_key,
    _require_verdict,
    _restored_error,
    _review,
    _saved_error,
    _saving_verdicts,
    _verdict_for_node,
    _with_container,
    _with_output_action,
    _with_update,
)

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _FilesSent:
    attachments: list[GuardrailAttachment] | None


_files_sent: ContextVar[_FilesSent | None] = ContextVar(
    "uipath_guardrail_files_sent", default=None
)


def _files_not_sent() -> None:
    """Record that the evaluation in flight read the text only."""
    record = _files_sent.get()
    if record is not None:
        record.attachments = None


def _saved_attachments(
    verdict: Mapping[str, Any],
) -> list[GuardrailAttachment] | None:
    """The files a saved verdict was given with; none for one saved without them."""
    saved = verdict.get("attachments")
    if not saved:
        return None
    return [GuardrailAttachment.model_validate(item) for item in saved]


def _output_attachments(
    scope: GuardrailScope,
    state: Mapping[str, Any] | None,
    registry: Mapping[str, Attachment],
) -> list[GuardrailAttachment] | None:
    """The held files an output check forwards: those its output names."""
    state = state or {}
    output = next(
        (
            message
            for message in reversed(state.get("messages") or [])
            if isinstance(message, AIMessage)
        ),
        None,
    )
    if scope == GuardrailScope.AGENT:
        return output_references(
            output,
            registry,
            structured_response=state.get("structured_response"),
        )
    return output_references(output, registry)


def _files_rejected(guardrail_name: str) -> AgentRuntimeError:
    """The run's end when the service rejects the files of a check with no text."""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
        title="The guardrail could not check the files",
        detail=f"Guardrail '{guardrail_name}': the service rejected the "
        "files, and there is no text to check without them.",
        category=UiPathErrorCategory.USER,
    )


#: ``$guardrailType`` discriminator for built-in validator guardrails. Typed as
#: a ``Literal`` so it satisfies ``BuiltInValidatorGuardrail.guardrail_type``.
BUILT_IN_VALIDATOR_GUARDRAIL_TYPE: Literal["builtInValidator"] = "builtInValidator"

_DETECTION_SCOPE_VALUES = frozenset(member.value for member in DetectionScope)
_DETECTION_SCOPE_NAMES = {
    member.value.lower(): member.value for member in DetectionScope
}


def _rules_payload(
    stage: GuardrailExecutionStage | None,
    input_data: str | dict[str, Any],
    tool_args: dict[str, Any] | None,
) -> dict[str, Any]:
    """The data a custom rule check read: the call's input, and after it its output."""
    if stage == GuardrailExecutionStage.POST:
        return {"input": tool_args, "output": input_data}
    return {"input": input_data, "output": None}


def _observe_action(
    info: Callable[[], GuardrailCheckInfo] | None,
    outcome: ActionOutcome,
    *,
    error: BaseException | None = None,
) -> None:
    if info is not None:
        observe_action(lambda: GuardrailActionEvent(info(), outcome, error=error))


def _observe_decision(
    info: Callable[[], GuardrailCheckInfo] | None, outcome: GuardrailReviewOutcome
) -> None:
    """Tell an observer a review's decision, on the pass that read it."""
    if info is None or not outcome.fresh:
        return
    observe_action(
        lambda: GuardrailActionEvent(
            info(),
            "approved" if outcome.approved else "rejected",
            error=outcome.error,
            reviewed_by=outcome.reviewed_by,
            data_modified_by_reviewer=(
                outcome.reviewed_inputs is not None
                or outcome.reviewed_outputs is not None
            ),
        )
    )


def _declares_detection_scope(guardrail: BuiltInValidatorGuardrail) -> bool:
    try:
        return any(
            parameter.id.lower() == DETECTION_SCOPE_PARAMETER_ID.lower()
            and isinstance(parameter.value, str)
            and bool(parameter.value.strip())
            for parameter in guardrail.validator_parameters
        )
    except Exception:
        return False


def _get_tool_message_content(result: ToolMessage | Command[Any]) -> Any:
    """Return the raw content from a ToolMessage or the first ToolMessage in a Command."""
    if isinstance(result, ToolMessage):
        return result.content
    if isinstance(result, Command):
        update = result.update if hasattr(result, "update") else {}
        messages = update.get("messages", []) if isinstance(update, dict) else []
        tool_msg = next((m for m in messages if isinstance(m, ToolMessage)), None)
        return tool_msg.content if tool_msg is not None else None
    return None


def _parse_str_content(content: str) -> dict[str, Any]:
    """Parse a string into a dict, trying JSON then ast.literal_eval."""
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else {"output": parsed}
    except json.JSONDecodeError:
        pass
    try:
        parsed = ast.literal_eval(content)
        return parsed if isinstance(parsed, dict) else {"output": parsed}
    except (ValueError, SyntaxError):
        return {"output": content}


def _apply_text_modification(
    messages: list[BaseMessage],
    original: str,
    modified: str | dict[str, Any] | None,
) -> None:
    """Substitute ``original`` with ``modified`` in the first matching message.

    No-op unless ``modified`` is a string that differs from ``original``.
    """
    if not isinstance(modified, str) or modified == original:
        return
    for msg in messages:
        if (
            isinstance(msg, (HumanMessage, AIMessage))
            and isinstance(msg.content, str)
            and original in msg.content
        ):
            msg.content = msg.content.replace(original, modified, 1)
            return


def _model_input_text(
    messages: Sequence[BaseMessage], task: ForkTask | None = None
) -> dict[str, str] | None:
    """The input the model answered, from the messages before its answer."""
    return input_payload(messages, task) or None


def _structured_text(answer: AIMessage) -> str:
    """The answer's text as langchain reads a native structured response from it."""
    return ProviderStrategyBinding._extract_text_content_from_message(answer)


def _checked_text(
    messages: list[BaseMessage],
    *,
    llm_input: bool,
    llm_output: bool,
    task: ForkTask | None = None,
) -> Payload:
    """What a check reads: at LLM scope its payload, else the messages' text."""
    if llm_input:
        return input_payload(messages, task)
    if llm_output:
        answer = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        return answer_payload(answer) if answer is not None else ""
    return extract_text_from_messages(messages)


_MODEL_ANSWER = "model's answer"
_MODEL_INPUT = "model's input"
_UNSAVED = object()
_STRUCTURED_PREFIX = "Returning structured response: "


def _reshaped(original: Any, edited: Any) -> Any:
    """``edited`` in the shape of the structured response ``original``.

    A model or dataclass is validated as its type; an object keeps its keys, a
    list's items each fit one of the original items, and a value keeps its type.
    Raises ``ValueError`` (or a validation error) when ``edited`` doesn't fit.
    """
    if isinstance(original, BaseModel) or (
        dataclasses.is_dataclass(original) and not isinstance(original, type)
    ):
        return TypeAdapter(type(original)).validate_python(edited)
    if isinstance(original, dict):
        if not isinstance(edited, dict) or edited.keys() != original.keys():
            raise ValueError("the edit changed the response's fields")
        return {key: _reshaped(original[key], edited[key]) for key in original}
    if isinstance(original, list):
        return _reshaped_list(original, edited)
    return _reshaped_value(original, edited)


def _reshaped_list(originals: list[Any], edited: Any) -> list[Any]:
    if not isinstance(edited, list):
        raise ValueError("the edit changed a list")
    if not originals:
        return edited
    return [_reshaped_item(originals, item) for item in edited]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_JSON_VALUES = (str, int, float, bool)


def _reshaped_value(original: Any, edited: Any) -> Any:
    if original is None:
        if edited is None:
            return edited
        raise ValueError("the edit gave a value to an empty field")
    if _is_number(original):
        if _is_number(edited):
            return edited
    elif type(edited) is type(original):
        return edited
    elif not isinstance(original, _JSON_VALUES) or isinstance(original, Enum):
        return TypeAdapter(type(original)).validate_python(edited)
    raise ValueError("the edit changed a value's type")


def _reshaped_item(originals: list[Any], edited: Any) -> Any:
    for original in originals:
        try:
            return _reshaped(original, edited)
        except Exception:
            continue
    raise ValueError("the edit changed a list's items")


_UNFIT = object()


def _rebuilt(structured: Any, edited: Any) -> Any:
    """The structured response for ``edited``, or ``_UNFIT``."""
    try:
        return _reshaped(structured, edited)
    except Exception:
        logger.warning("The edited structured response doesn't fit its schema.")
        return _UNFIT


def _parses_to(text: str, structured: Any) -> bool:
    """Whether the structured response was parsed from ``text``."""
    try:
        return bool(_reshaped(structured, json.loads(text)) == structured)
    except Exception:
        return False


def _structured_update(
    state: Mapping[str, Any], answer: AIMessage, reviewed: AIMessage
) -> dict[str, Any] | None:
    """The state update for an edit of an answer the model's turn already used.

    A structured-output call is answered in the model's turn: its parsed value
    is the ``structured_response``, and a tool message returns it. With a
    provider's native structured output, the response is the answer's text,
    parsed. Either is rebuilt from the edit, in the response's shape. None when
    that can't be done.
    """
    structured = state.get("structured_response")
    messages = list(state.get("messages", []))
    position = next(
        (
            i
            for i, m in enumerate(messages)
            if m is answer or (answer.id is not None and m.id == answer.id)
        ),
        len(messages),
    )
    original = {call["id"]: call["args"] for call in answer.tool_calls}
    edited = {
        call["id"]: call["args"]
        for call in reviewed.tool_calls
        if original.get(call["id"]) != call["args"]
    }
    answered = [
        m
        for m in messages[position + 1 :]
        if isinstance(m, ToolMessage) and m.tool_call_id in edited
    ]
    if answered:
        if structured is None or len(answered) != 1:
            return None
        rebuilt = _rebuilt(structured, edited[answered[0].tool_call_id])
        if rebuilt is _UNFIT:
            return None
        returned = answered[0].model_copy(
            update={"content": f"{_STRUCTURED_PREFIX}{rebuilt}"}
        )
        return {"structured_response": rebuilt, "messages": [returned]}
    text = _structured_text(answer)
    if structured is None or answer.tool_calls or not _parses_to(text, structured):
        return {}
    edited_text = _structured_text(reviewed)
    if edited_text == text:
        return {}
    try:
        rebuilt = _rebuilt(structured, json.loads(edited_text))
    except ValueError:
        return None
    return None if rebuilt is _UNFIT else {"structured_response": rebuilt}


class BuiltInGuardrailMiddlewareMixin:
    """Mixin providing shared evaluation logic for built-in guardrail middlewares.

    Subclasses must set:
        _guardrail (BuiltInValidatorGuardrail | DeterministicGuardrail): The
            guardrail configuration. A ``DeterministicGuardrail`` is an
            ``agent.json`` custom guardrail: Tool scope only, its rules run locally.
        _name (str): The guardrail name used in log messages.
        action (GuardrailAction): The action to take on violation.
        _tool_names (list[str] | None): Tool names to intercept; None skips all tools.
        _tool_stage (GuardrailExecutionStage): PRE, POST, or PRE_AND_POST evaluation.

    Subclasses may set:
        detection_scope (DetectionScope | None): Which content the guardrail
            evaluates, set through ``_resolve_detection_scope``; None sends no
            ``detectionScope`` parameter.
        options (GuardrailOptions): What a harness changes in the shared logic;
            the defaults are what coded and advanced agents get.
    """

    _guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail
    _name: str
    action: GuardrailAction
    scopes: Sequence[GuardrailScope]
    _tool_names: list[str] | None = None
    _tool_stage: GuardrailExecutionStage = GuardrailExecutionStage.PRE_AND_POST
    _uipath: UiPath | None = None
    detection_scope: DetectionScope | None = None
    guardrail_options: GuardrailOptions = GuardrailOptions()

    @staticmethod
    def _resolve_detection_scope(
        value: DetectionScope | str | None,
    ) -> DetectionScope | None:
        """Validate a ``detection_scope`` constructor argument.

        Raises:
            ValueError: When ``value`` is neither None, a ``DetectionScope`` member nor
                one of its exact wire values.
        """
        if value is None or isinstance(value, DetectionScope):
            return value
        if isinstance(value, str) and value in _DETECTION_SCOPE_VALUES:
            return DetectionScope(value)
        raise ValueError(
            "detection_scope must be a DetectionScope member or one of 'Text', 'Files', 'Both'"
        )

    def _resolve_tool_names(
        self, tools: Sequence[str | BaseTool] | None
    ) -> list[str] | None:
        """Normalize a mix of tool names / ``BaseTool`` objects to sanitized names.

        Shared by the multi-scope built-in middlewares so their tool handling can't
        drift apart. Returns ``None`` when no tools are given.
        """
        if tools is None:
            return None
        names: list[str] = []
        for tool_or_name in tools:
            if isinstance(tool_or_name, BaseTool):
                names.append(sanitize_tool_name(tool_or_name.name))
            elif isinstance(tool_or_name, str):
                names.append(sanitize_tool_name(tool_or_name))
            else:
                raise ValueError(
                    f"tools must contain strings or BaseTool objects, got {type(tool_or_name)}"
                )
        return names

    def _require_tools_for_tool_scope(self, scopes: Sequence[GuardrailScope]) -> None:
        """Ensure a TOOL-scoped guardrail specifies at least one tool."""
        if GuardrailScope.TOOL in scopes and not self._tool_names:
            raise ValueError(
                "Tool scope is specified but tools is None or empty. "
                "Tool scope guardrails require at least one tool to be specified."
            )

    def _build_scope_instances(self, guardrail_name: str) -> list["AgentMiddleware"]:
        """Build hooks for each configured scope: AGENT/LLM message hooks + TOOL wrap.

        Shared by the multi-scope built-in middlewares (PII / harmful content /
        LLM-as-judge) so their scope wiring stays consistent.
        """
        if isinstance(self._guardrail, DeterministicGuardrail) and any(
            scope != GuardrailScope.TOOL for scope in self.scopes
        ):
            raise ValueError(
                f"Custom guardrail '{self._name}' can only be used with Tool scope."
            )
        instances: list[AgentMiddleware] = []
        if GuardrailScope.AGENT in self.scopes:
            instances.extend(
                self._build_message_hooks(
                    GuardrailScope.AGENT, self._tool_stage, guardrail_name
                )
            )
        if GuardrailScope.LLM in self.scopes:
            instances.extend(
                self._build_message_hooks(
                    GuardrailScope.LLM, self._tool_stage, guardrail_name
                )
            )
        if GuardrailScope.TOOL in self.scopes:
            first, rest = self._build_tool_hooks(guardrail_name)
            instances = [*first, *instances, *rest]
        return instances

    def _get_uipath(self) -> UiPath:
        """Get or create UiPath instance."""
        if self._uipath is None:
            self._uipath = UiPath()
        return self._uipath

    def _enforcement(
        self,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
    ) -> EnforcementContext:
        """Where a check of this guardrail runs and what it does on a violation."""
        return EnforcementContext(
            scope=scope,
            stage=stage,
            action=self.action,
            guardrail_name=self._name,
            guardrail_type=(
                "custom"
                if isinstance(self._guardrail, DeterministicGuardrail)
                else self._guardrail.validator_type
            ),
            unevaluated_evidence=self.guardrail_options.unevaluated_evidence,
        )

    @property
    def _pauses(self) -> bool:
        """Whether the action may pause the run, so it acts in a node of its own.

        An action that calls ``interrupt()`` declares ``pauses_run = True``, as
        ``EscalateAction`` does. On resume a node runs again from its first
        line, so its check must not run in the same node.
        """
        return getattr(self.action, "pauses_run", False) is True

    def _evaluated(
        self,
        payload: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        tool_args: dict[str, Any] | None = None,
    ) -> GuardrailValidationResult:
        """The verdict on ``payload``: the saved one in an action's node, else a new one."""
        review = _review.get()
        if review is not None and review.verdict is not None:
            return GuardrailValidationResult.model_validate(review.verdict["result"])
        if scope == GuardrailScope.TOOL and stage is not None:
            return self._evaluate_tool_call(stage, payload, attachments, tool_args)
        return self._evaluate_guardrail(
            payload, attachments, enforcement=self._enforcement(scope, stage)
        )

    def _evaluated_with_files(
        self,
        payload: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        tool_args: dict[str, Any] | None = None,
        *,
        component: str | None = None,
    ) -> tuple[GuardrailValidationResult, list[GuardrailAttachment] | None]:
        """The verdict on ``payload``, and the files sent with it.

        No files after a retry with the text alone. In an action's node, the
        files saved with its verdict. An observed evaluation that raises is told
        to the observer, in the check's container, then raised as it is.
        """
        record = _FilesSent(attachments)
        token = _files_sent.set(record)
        try:
            result = self._evaluated(payload, attachments, scope, stage, tool_args)
        except GraphBubbleUp:
            raise
        except Exception as error:
            if self.guardrail_options.observed:
                observe_check(
                    partial(
                        self._error_event,
                        error,
                        scope,
                        stage,
                        component,
                        record.attachments,
                    )
                )
            raise
        finally:
            _files_sent.reset(token)
        review = _review.get()
        if review is not None and review.verdict is not None:
            return result, _saved_attachments(review.verdict)
        return result, record.attachments

    def _evaluate_guardrail(
        self,
        input_data: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None = None,
        *,
        enforcement: EnforcementContext | None = None,
    ) -> GuardrailValidationResult:
        """Evaluate the guardrail against input data via the UiPath API.

        ``attachments`` is sent when there is at least one and the scope includes
        files. An empty list, meaning files apply and there are none, is sent only
        when the guardrail asks for files (``Files`` or ``Both``); ``None`` says
        nothing about files, so a text-only evaluation sends the same request as
        before files were supported. When the service
        rejects the attachment references (HTTP 400), the input is evaluated again
        without them, so a file never disables the guardrail. A check the
        organization's AI Trust Layer policy blocked is not retried: it stops the run.
        ``enforcement`` adds the check's ``scope``, ``execution_stage`` and
        ``action_type`` to the request.

        A check that cannot run never lets the content through, as on low-code
        agents: any other error ends the run with ``TERMINATION_GUARDRAIL_ERROR``.
        """
        try:
            return self._verdict_for(input_data, attachments, enforcement=enforcement)
        except (AgentRuntimeError, GraphBubbleUp):
            raise
        except Exception as exc:
            if self.guardrail_options.raw_evaluation_errors:
                raise
            raise _evaluation_error(self._name, exc) from exc

    def _verdict_for(
        self,
        input_data: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None = None,
        *,
        enforcement: EnforcementContext | None = None,
    ) -> GuardrailValidationResult:
        """Ask the guardrail service for a verdict; any failure raises."""
        guardrail = cast(BuiltInValidatorGuardrail, self._guardrail)
        options = enforcement.evaluation_options() if enforcement else {}
        if self.guardrail_options.termination_mode and enforcement is not None:
            options["termination_mode"] = enforcement.termination_mode()
        evaluate = partial(
            self._send_for_evaluation, self._get_uipath(), input_data, options
        )
        files_apply = detection_scope_includes_files(guardrail)
        files_requested = files_apply and (
            self.detection_scope in (DetectionScope.FILES, DetectionScope.BOTH)
            or _declares_detection_scope(guardrail)
        )
        if not files_apply:
            _files_not_sent()
        if not files_apply or attachments is None:
            return evaluate()
        if not attachments:
            return evaluate(attachments=[]) if files_requested else evaluate()
        try:
            return evaluate(attachments=attachments)
        except EnrichedException as exc:
            # Without the files, a check of the no-text placeholder reads nothing.
            if exc.status_code != 400:
                raise
            if input_data == NO_TEXT_PLACEHOLDER:
                if self.guardrail_options.files_rejection_is_user_error:
                    raise _files_rejected(guardrail.name) from exc
                raise
            self._evaluation_logger().warning(
                "Guardrail '%s' rejected the attachment references (HTTP 400); "
                "re-evaluating without attachments.",
                self._name,
            )
            _files_not_sent()
            return evaluate(
                centralized_block=not self.guardrail_options.raw_evaluation_errors
            )

    def _evaluation_logger(self) -> logging.Logger:
        """The logger of the lines an evaluation writes."""
        name = self.guardrail_options.evaluation_logger
        return logging.getLogger(name) if name else logger

    def _send_for_evaluation(
        self,
        uipath: UiPath,
        input_data: str | dict[str, Any],
        options: dict[str, Any],
        *,
        centralized_block: bool = True,
        **files: Any,
    ) -> GuardrailValidationResult:
        """Send one evaluation request; a centralized block raises its violation.

        With ``centralized_block`` off the service's own error is raised for it too.
        """
        try:
            return uipath.guardrails.evaluate_guardrail(
                input_data,
                cast(BuiltInValidatorGuardrail, self._guardrail),
                **files,
                **options,
            )
        except EnrichedException as exc:
            if not centralized_block:
                raise
            if (blocked := centralized_guardrail_error(exc)) is not None:
                raise blocked from exc
            raise

    def _evaluate_rules(
        self,
        input_data: str | dict[str, Any],
        tool_args: dict[str, Any] | None,
        *,
        enforcement: EnforcementContext,
    ) -> GuardrailValidationResult:
        """Evaluate a custom guardrail's rules locally, as the standard path does.

        Before the tool runs ``input_data`` is the call's arguments. After it ran
        ``input_data`` is the tool's output and ``tool_args`` the arguments the
        tool received, so a rule can combine both. A rule engine that raises ends
        the run with ``TERMINATION_GUARDRAIL_ERROR``.
        """
        guardrail = cast(DeterministicGuardrail, self._guardrail)
        if not self.guardrail_options.rule_span_after_evaluation:
            with guardrail_evaluation_span(self._name, guardrail.description) as span:
                result = self._rules_result(input_data, tool_args, enforcement)
                return self._recorded_rule_check(
                    span, result, input_data, tool_args, enforcement
                )
        started = time.time_ns()
        result = self._rules_result(input_data, tool_args, enforcement)
        with guardrail_evaluation_span(
            self._name, guardrail.description, start_time=started
        ) as span:
            return self._recorded_rule_check(
                span, result, input_data, tool_args, enforcement
            )

    def _rules_result(
        self,
        input_data: str | dict[str, Any],
        tool_args: dict[str, Any] | None,
        enforcement: EnforcementContext,
    ) -> GuardrailValidationResult:
        guardrail = cast(DeterministicGuardrail, self._guardrail)
        service = DeterministicGuardrailsService()
        data = input_data if isinstance(input_data, dict) else {"input": input_data}
        try:
            if enforcement.stage == GuardrailExecutionStage.POST:
                return service.evaluate_post_deterministic_guardrail(
                    input_data=tool_args or {},
                    output_data=data,
                    guardrail=guardrail,
                )
            return service.evaluate_pre_deterministic_guardrail(
                input_data=data, guardrail=guardrail
            )
        except Exception as exc:
            if self.guardrail_options.raw_evaluation_errors:
                raise
            # The engine's message can quote the checked tool data, so only its
            # type is logged or raised, and the cause is not chained.
            error_type = type(exc).__name__
            logger.error(
                "Guardrail '%s' could not be evaluated (%s)", self._name, error_type
            )
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
                title="Guardrail could not be evaluated",
                detail=(
                    f"Guardrail '{self._name}' could not be evaluated ({error_type})."
                ),
                category=UiPathErrorCategory.SYSTEM,
            ) from None

    def _recorded_rule_check(
        self,
        span: trace.Span,
        result: GuardrailValidationResult,
        input_data: str | dict[str, Any],
        tool_args: dict[str, Any] | None,
        enforcement: EnforcementContext,
    ) -> GuardrailValidationResult:
        """``result`` written on the rule check's evaluation span."""
        guardrail = cast(DeterministicGuardrail, self._guardrail)
        if self.guardrail_options.rule_span_shows_rules:
            set_rule_check_result(
                span,
                result,
                enforcement,
                guardrail,
                _rules_payload(enforcement.stage, input_data, tool_args),
            )
        else:
            set_validation_result(span, result, enforcement)
        if self.guardrail_options.action_span_links_rule_check:
            result = result.model_copy(update={"span_id": span_guid(span)})
        return result

    def _evaluate_tool_call(
        self,
        stage: GuardrailExecutionStage,
        input_data: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None,
        tool_args: dict[str, Any] | None,
    ) -> GuardrailValidationResult:
        """Evaluate one Tool scope check: custom rules locally, others via the API."""
        enforcement = self._enforcement(GuardrailScope.TOOL, stage)
        if isinstance(self._guardrail, DeterministicGuardrail):
            return self._evaluate_rules(input_data, tool_args, enforcement=enforcement)
        return self._evaluate_guardrail(
            input_data, attachments, enforcement=enforcement
        )

    def _attachments_for(
        self,
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        state: Mapping[str, Any] | None,
        tool_args: Any = None,
        tool_result: Any = None,
    ) -> list[GuardrailAttachment] | None:
        """Return the attachment references one evaluation forwards.

        An agent input check forwards every file the run holds; an LLM input check
        those it has not sent yet (see :meth:`_llm_input_attachments`); an output
        check only the held files the output names. A tool call forwards the held
        files its arguments name, and its result also the files the tool returned.
        ``None`` says nothing about files: the guardrail is scoped to text, by
        ``detection_scope`` or by a ``detectionScope`` validator parameter, or the
        state cannot be read, so the text is evaluated as before instead of failing.

        The files of a tool result held for review count, except at the start of
        a run, where an earlier run left it unreviewed and it is removed.
        """
        if (
            isinstance(self._guardrail, DeterministicGuardrail)
            or self.detection_scope is DetectionScope.TEXT
            or not detection_scope_includes_files(self._guardrail)
        ):
            return None
        try:
            run_starts = (
                scope == GuardrailScope.AGENT and stage == GuardrailExecutionStage.PRE
            )
            viewed = state if run_starts else _with_held_results(state)
            registry = build_registry(viewed)
            if scope == GuardrailScope.TOOL:
                if stage == GuardrailExecutionStage.PRE:
                    return referenced_guardrail_attachments(tool_args, registry)
                return tool_result_references(tool_result, registry)
            if stage == GuardrailExecutionStage.PRE:
                if scope == GuardrailScope.LLM:
                    return self._llm_input_attachments(state, registry)
                return registry_references(registry)
            return _output_attachments(scope, state, registry)
        except Exception:
            logger.debug(
                "Could not collect attachments for guardrail '%s'; evaluating "
                "without files.",
                self._name,
                exc_info=True,
            )
            return None

    _files_sent_key: str = ""

    def _llm_input_attachments(
        self, state: Mapping[str, Any] | None, registry: Mapping[str, Attachment]
    ) -> list[GuardrailAttachment]:
        """The held files this LLM input check has not sent yet.

        The state records the files each LLM input check sent, by its hook and
        settings; an action's node is given the files its verdict was saved with.
        """
        review = _review.get()
        if review is not None and review.verdict is not None:
            saved = _saved_attachments(review.verdict)
            if saved is not None:
                return saved
        record = (state or {}).get(_FILES_SENT_KEY)
        return registry_references(
            unsent_attachments(registry, record, self._files_sent_key)
        )

    def _files_sent_update(
        self, sent: list[GuardrailAttachment] | None
    ) -> dict[str, Any]:
        """The state update recording the files this LLM input check sent."""
        if not sent:
            return {}
        return {_FILES_SENT_KEY: {self._files_sent_key: [a.id.lower() for a in sent]}}

    def _handle_validation_result(
        self,
        result: GuardrailValidationResult,
        input_data: str | dict[str, Any],
        *,
        scope: GuardrailScope | None = None,
        stage: GuardrailExecutionStage | None = None,
        component: str | None = None,
        input_payload: str | None = None,
        attachments: list[GuardrailAttachment] | None = None,
    ) -> str | dict[str, Any] | None:
        """Delegate to the action when a violation is detected.

        Publishes the guardrail context (scope / stage / component / the
        guardrail's description, plus the original ``input_payload`` on a POST
        output check, and the ``attachments`` the evaluation was sent) for the
        duration of the action call so context-aware actions (e.g.
        ``EscalateAction``) can read it instead of requiring it to be hardcoded.
        A result without a verdict ends the run; an observer is told it as a
        check that raised.

        In a check node for an action that may pause the run, the failed verdict
        is saved for the action's node instead, with its files; the action's
        node publishes the files saved with the verdict.
        """
        review = _review.get()
        checking = self.guardrail_options.observed and (
            review is None or review.verdict is None
        )
        try:
            _require_verdict(result)
        except Exception as error:
            if checking:
                observe_check(
                    partial(
                        self._error_event, error, scope, stage, component, attachments
                    )
                )
            raise
        if checking:
            observe_check(
                partial(self._check_event, result, scope, stage, component, attachments)
            )
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        if review is not None and review.saved is not None:
            saved: dict[str, Any] = {
                "result": result.model_dump(mode="json"),
                "checked_at": _checked_at(),
            }
            saved["payload"] = input_data
            if attachments:
                saved["attachments"] = [a.model_dump(mode="json") for a in attachments]
            review.saved.append(_with_container(saved))
            return None
        if review is not None and review.verdict is not None:
            attachments = _saved_attachments(review.verdict)
        token = _action_context.set(
            GuardrailActionContext(
                scope=scope,
                execution_stage=stage,
                component=component,
                description=getattr(self._guardrail, "description", None),
                input_payload=input_payload,
                attachments=tuple(attachments or ()),
            )
        )
        # A copy, so an action that edits an object in place still returns an edit.
        data = copy.deepcopy(input_data)
        info = (
            partial(self._check_info, result, scope, stage, component, attachments)
            if self.guardrail_options.observed
            else None
        )
        try:
            if review is not None and review.verdict is not None:
                return self._act_once(result, data, scope, stage, review.verdict, info)
            return self._act_in_node(result, data, scope, stage, info)
        except GraphBubbleUp:
            raise
        except Exception as error:
            if self.guardrail_options.formatted_block_error:
                try:
                    fail_running_container(runtime_error_text(error))
                except Exception as failure:
                    logger.warning(
                        "Could not write the error of guardrail '%s' on its span (%s)",
                        self._name,
                        type(failure).__name__,
                    )
            raise
        finally:
            _action_context.reset(token)

    def _action_step_failed(
        self,
        error: BaseException,
        verdict: Mapping[str, Any],
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        component: str | None,
    ) -> None:
        """A host's step of the action on ``verdict`` raised, as an action that raised.

        Runs in the check's container, which ends failed if this process holds it.
        """
        if self.guardrail_options.formatted_block_error:
            fail_running_container(runtime_error_text(error))
        if not self.guardrail_options.observed:
            return
        result = GuardrailValidationResult.model_validate(verdict["result"])
        info = partial(
            self._check_info,
            result,
            scope,
            stage,
            component,
            _saved_attachments(verdict),
        )
        _observe_action(info, "raised", error=error)

    def _act_in_node(
        self,
        result: GuardrailValidationResult,
        input_data: str | dict[str, Any],
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        info: Callable[[], GuardrailCheckInfo] | None,
    ) -> str | dict[str, Any] | None:
        """Run the action in the check's node, in its action span."""
        with guardrail_action_span(
            self._name,
            self.action,
            result,
            enforcement=self._enforcement(scope, stage),
            show_reason=self.guardrail_options.filter_span_reason,
            formatted_error=self.guardrail_options.formatted_block_error,
        ) as span:
            try:
                modified = self.action.handle_validation_result(
                    result, input_data, self._name
                )
            except GraphBubbleUp:
                _observe_action(info, "paused")
                raise
            except Exception as error:
                _observe_action(info, "raised", error=error)
                raise
            span.set_attributes(self._filter_span_attributes())
        _observe_action(info, "completed")
        return modified

    def _filter_span_attributes(self) -> dict[str, Any]:
        """A Filter span's attributes when its ``reason`` is not shown."""
        if (
            self.guardrail_options.filter_span_reason
            or action_type(self.action) != "Filter"
        ):
            return {}
        return filter_attributes(self.action)

    def _act_once(
        self,
        result: GuardrailValidationResult,
        input_data: str | dict[str, Any],
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        verdict: Mapping[str, Any],
        info: Callable[[], GuardrailCheckInfo] | None = None,
    ) -> str | dict[str, Any] | None:
        """Run the action in its own node, as a review that starts at the check.

        A runtime that traces reviews is told when the review waits and when it
        is decided. Without one, the review is a 'Review task' span.
        """
        context = checked_container_context() or current_span_context()
        review = self._review_of(result, scope, stage, context, verdict)
        tracker = review_tracker() or review_task_spans
        recorded = (
            self.guardrail_options.escalate_span_without_review
            or action_type(self.action) != "Escalate"
        )

        def unreviewed(
            error: BaseException | None, modified: str | dict[str, Any] | None
        ) -> None:
            if recorded:
                record_action_span(
                    self._name,
                    self.action,
                    result,
                    self._enforcement(scope, stage),
                    error,
                    context=context,
                    start_time=review.checked_at,
                    span_id=action_span_id(review),
                    show_reason=self.guardrail_options.filter_span_reason,
                    formatted_error=self.guardrail_options.formatted_block_error,
                    extra=self._filter_span_attributes(),
                )
            outcome: ActionOutcome = "completed" if error is None else "raised"
            _observe_action(info, outcome, error=error)

        return self._act_tracked(tracker, review, result, input_data, unreviewed, info)

    def _act_tracked(
        self,
        tracker: GuardrailReviewTracker,
        review: GuardrailReview,
        result: GuardrailValidationResult,
        input_data: str | dict[str, Any],
        unreviewed: Callable[[BaseException | None, str | dict[str, Any] | None], None],
        info: Callable[[], GuardrailCheckInfo] | None = None,
    ) -> str | dict[str, Any] | None:
        """Run the action, telling ``tracker`` when its review waits and ends.

        A decision a later pass replays is told as not ``fresh``. One made
        without asking anyone is no review: ``unreviewed`` records it with the
        action's error or edit. ``info`` is what an observer is told about the
        review; a decision is told to it once, on the pass that read it.
        """
        with noting_review_outcomes() as outcomes, reading_answers() as answers:
            try:
                modified = self.action.handle_validation_result(
                    result, input_data, self._name
                )
            except GraphBubbleUp:
                tracker.paused(review)
                _observe_action(info, "paused")
                raise
            except Exception as error:
                if answers.read:
                    outcome = review_outcome(outcomes, error, fresh=answers.fresh())
                    tracker.decided(review, outcome)
                    _observe_decision(info, outcome)
                else:
                    unreviewed(error, None)
                raise
        if answers.read:
            outcome = review_outcome(outcomes, None, fresh=answers.fresh())
            tracker.decided(review, outcome)
            _observe_decision(info, outcome)
        else:
            unreviewed(None, modified)
        return modified

    def _check_info(
        self,
        result: GuardrailValidationResult | None,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        component: str | None,
        attachments: list[GuardrailAttachment] | None,
    ) -> GuardrailCheckInfo:
        """What an observer is told identifies one check of this guardrail."""
        guardrail = self._guardrail
        validator_type = (
            guardrail.validator_type
            if isinstance(guardrail, BuiltInValidatorGuardrail)
            else None
        )
        severity = getattr(self.action, "severity_level", None)
        recipient = getattr(self.action, "agent_recipient", None) or getattr(
            self.action, "recipient", None
        )
        recipient_type = getattr(recipient, "type", None)
        flagged = {
            i.lower()
            for i in (result.flagged_attachment_ids if result is not None else None)
            or []
        }
        sent = attachments or []
        return GuardrailCheckInfo(
            guardrail=guardrail,
            guardrail_name=self._name,
            guardrail_type=guardrail.guardrail_type,
            validator_type=validator_type,
            detection_scope=(
                self._detection_scope_name() if validator_type is not None else None
            ),
            enabled_for_evals=getattr(guardrail, "enabled_for_evals", None),
            guardrail_scopes=tuple(getattr(self, "scopes", None) or ()),
            scope=scope,
            stage=stage,
            tool_name=component if scope == GuardrailScope.TOOL else None,
            action=self.action,
            action_type=action_type(self.action),
            severity_level=(
                severity.name.title()
                if isinstance(severity, LoggingSeverityLevel)
                else None
            ),
            recipient_type=(
                str(getattr(recipient_type, "value", recipient_type))
                if recipient_type is not None
                else None
            ),
            files_sent=len(sent),
            files_flagged=sum(1 for a in sent if a.id.lower() in flagged),
        )

    def _detection_scope_name(self) -> str:
        """``Text``, ``Files`` or ``Both``: the scope set, else the validator's, else Text."""
        if self.detection_scope is not None:
            return self.detection_scope.value
        guardrail = cast(BuiltInValidatorGuardrail, self._guardrail)
        for parameter in guardrail.validator_parameters:
            if parameter.id.lower() == DETECTION_SCOPE_PARAMETER_ID.lower() and (
                isinstance(parameter.value, str)
            ):
                return _DETECTION_SCOPE_NAMES.get(
                    parameter.value.strip().lower(), DetectionScope.TEXT.value
                )
        return DetectionScope.TEXT.value

    def _check_event(
        self,
        result: GuardrailValidationResult,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        component: str | None,
        attachments: list[GuardrailAttachment] | None,
    ) -> GuardrailCheckEvent:
        if result.result == GuardrailValidationResultType.PASSED:
            outcome: Literal["passed", "failed", "not_evaluated"] = "passed"
        elif result.error_type is not None:
            outcome = "not_evaluated"
        else:
            outcome = "failed"
        return GuardrailCheckEvent(
            info=self._check_info(result, scope, stage, component, attachments),
            outcome=outcome,
            reason=result.reason or None,
            error_type=(
                result.error_type.value if result.error_type is not None else None
            ),
            evaluation_span_id=result.span_id,
        )

    def _error_event(
        self,
        error: BaseException,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        component: str | None,
        attachments: list[GuardrailAttachment] | None,
    ) -> GuardrailCheckEvent:
        return GuardrailCheckEvent(
            info=self._check_info(None, scope, stage, component, attachments),
            outcome="errored",
            reason=None,
            error_type=None,
            evaluation_span_id=None,
            error=error,
        )

    def _review_of(
        self,
        result: GuardrailValidationResult,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        context: otel_context.Context,
        verdict: Mapping[str, Any],
    ) -> GuardrailReview:
        parent = trace.get_current_span(context).get_span_context()
        details = action_review_details(self.action, verdict)
        return GuardrailReview(
            guardrail_name=self._name,
            scope=scope,
            stage=stage,
            evaluation_span_id=result.span_id,
            parent=parent if parent.is_valid else None,
            attributes=self._enforcement(scope, stage).attributes(result),
            assigned_to=details.get("assigned_to") or action_assignee(self.action),
            checked_at=verdict.get("checked_at"),
            task_id=details.get("task_id"),
            task_url=details.get("task_url"),
        )

    def _extract_tool_output_data(
        self, result: ToolMessage | Command[Any]
    ) -> dict[str, Any]:
        """Extract tool output data from handler result for POST-stage evaluation."""
        content = _get_tool_message_content(result)
        if content is None:
            return {}
        if isinstance(content, dict):
            return content
        if isinstance(content, str):
            return _parse_str_content(content)
        return {"output": content}

    def _extract_tool_input_data(
        self, request: ToolCallRequest
    ) -> str | dict[str, Any]:
        """Extract tool input data from ToolCallRequest for guardrail evaluation."""
        tool_call = request.tool_call
        args = tool_call.get("args", {})
        if isinstance(args, dict):
            return args
        return str(args)

    async def _check_tool_input(
        self,
        tool_call: Mapping[str, Any],
        input_data: str | dict[str, Any],
        state: Mapping[str, Any] | None,
        *,
        beside_node: bool = False,
    ) -> str | dict[str, Any] | None:
        """Check a tool call's arguments; the arguments the action changed, if any."""
        tool_name = tool_call.get("name", "")
        attachments = self._attachments_for(
            scope=GuardrailScope.TOOL,
            stage=GuardrailExecutionStage.PRE,
            state=state,
            tool_args=input_data,
        )
        with (
            self._guardrail_errors(),
            guardrail_stage(
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                beside_node=beside_node,
                component=tool_name,
                call_id=tool_call.get("id"),
                execution_id=self.guardrail_options.container_execution_id,
            ),
        ):
            result, sent = await asyncio.to_thread(
                self._evaluated_with_files,
                input_data,
                attachments,
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                component=tool_name,
            )
            return self._handle_validation_result(
                result,
                input_data,
                scope=GuardrailScope.TOOL,
                stage=GuardrailExecutionStage.PRE,
                component=tool_name,
                attachments=sent,
            )

    async def _check_tool_output(
        self,
        tool_name: str,
        call_id: str | None,
        output_data: dict[str, Any],
        input_payload: str | None,
        state: Mapping[str, Any] | None,
        *,
        beside_node: bool = False,
        call_args: dict[str, Any] | None = None,
    ) -> str | dict[str, Any] | None:
        """Check a tool's result; the result the action changed, if any.

        ``call_args`` are the tool call's arguments, for rules that read them.
        """
        attachments = self._attachments_for(
            scope=GuardrailScope.TOOL,
            stage=GuardrailExecutionStage.POST,
            state=state,
            tool_result=output_data,
        )
        with (
            self._guardrail_errors(),
            guardrail_stage(
                GuardrailScope.TOOL,
                GuardrailExecutionStage.POST,
                beside_node=beside_node,
                component=tool_name,
                call_id=call_id,
                execution_id=self.guardrail_options.container_execution_id,
            ),
        ):
            result, sent = await asyncio.to_thread(
                self._evaluated_with_files,
                output_data,
                attachments,
                GuardrailScope.TOOL,
                GuardrailExecutionStage.POST,
                call_args,
                component=tool_name,
            )
            return self._handle_validation_result(
                result,
                output_data,
                scope=GuardrailScope.TOOL,
                stage=GuardrailExecutionStage.POST,
                component=tool_name,
                input_payload=input_payload,
                attachments=sent,
            )

    def _checks_tool(self, tool_name: str) -> bool:
        return (
            self._tool_names is not None
            and sanitize_tool_name(tool_name) in self._tool_names
        )

    def _checks_tool_stage(self, stage: GuardrailExecutionStage) -> bool:
        return self._tool_stage in (stage, GuardrailExecutionStage.PRE_AND_POST)

    async def _run_tool_guardrail(
        self, request: ToolCallRequest, handler: Any
    ) -> ToolMessage | Command[Any]:
        """Execute PRE guardrail check, run tool handler, then POST guardrail check.

        For an action that may pause the run, the arguments were already checked
        after the model, and a failed result is held out of the messages for a
        later node, so the tool's task never pauses and the tool runs once.
        """
        tool_call = request.tool_call
        tool_name = tool_call.get("name", "")
        if not self._checks_tool(tool_name):
            return await handler(request)
        token = _tool_checks.set({}) if _tool_checks.get() is None else None
        try:
            return await self._guard_tool_call(request, handler)
        finally:
            if token is not None:
                _tool_checks.reset(token)

    async def _guard_tool_call(
        self, request: ToolCallRequest, handler: Any
    ) -> ToolMessage | Command[Any]:
        tool_call = request.tool_call
        tool_name = tool_call.get("name", "")
        call_id = str(tool_call.get("id"))
        state = getattr(request, "state", None)

        if self._checks_tool_stage(GuardrailExecutionStage.PRE) and not self._pauses:
            modified_input = await self._check_tool_input(
                tool_call, self._extract_tool_input_data(request), state
            )
            if modified_input is not None:
                request = create_modified_tool_request(request, modified_input)
        elif self._checks_tool_stage(GuardrailExecutionStage.PRE):
            await self._check_uncleared_call(request, state)

        tool_result = await handler(request)

        if not self._checks_tool_stage(GuardrailExecutionStage.POST):
            return tool_result
        held = _held_in(tool_result, call_id)
        checked = (
            ToolMessage(content=held["content"], tool_call_id=call_id)
            if held is not None
            else tool_result
        )
        output_data = self._extract_tool_output_data(checked)
        if not output_data:
            return tool_result
        call_args = _tool_input(request.tool_call)
        input_payload = json.dumps(call_args, default=str)
        args = call_args if isinstance(call_args, dict) else None
        if not self._pauses:
            modified_output = await self._check_tool_output(
                tool_name, call_id, output_data, input_payload, state, call_args=args
            )
            return _with_output_edit(
                tool_result, call_id, held, modified_output, self._name
            )
        with _saving_verdicts() as saved:
            await self._check_tool_output(
                tool_name, call_id, output_data, input_payload, state, call_args=args
            )
        return self._held_for_review(
            tool_result, call_id, held, saved, tool_name, input_payload, args
        )

    async def _check_uncleared_call(
        self, request: ToolCallRequest, state: Mapping[str, Any] | None
    ) -> None:
        """Check a call the nodes after the model didn't clear with these arguments.

        A hook after them can add or change a call. It can't be reviewed in the
        tool's task, where a resume would check it again, so a failed check ends
        the run.
        """
        tool_call = request.tool_call
        cleared = ((state or {}).get(_OUTPUT_ACTIONS_KEY) or {}).get(
            _cleared_key(self._tool_input_action_name())
        )
        if _was_cleared(cleared, tool_call):
            return
        with _saving_verdicts() as saved:
            await self._check_tool_input(
                tool_call, self._extract_tool_input_data(request), state
            )
        if not saved:
            return
        tool_name = tool_call.get("name", "")
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
            title="Guardrail violation could not be reviewed",
            detail=(
                f"Guardrail '{self._name}' flagged the arguments of tool "
                f"'{tool_name}', which were added or changed after its review."
            ),
            category=UiPathErrorCategory.USER,
        )

    def _held_for_review(
        self,
        tool_result: ToolMessage | Command[Any],
        call_id: str,
        held: dict[str, Any] | None,
        saved: list[dict[str, Any]],
        tool_name: str,
        input_payload: str,
        call_args: dict[str, Any] | None,
    ) -> ToolMessage | Command[Any]:
        """``tool_result`` held with this guardrail's failed verdict, if any.

        A result passes as it is unless the check failed or a guardrail inside
        this one held it.
        """
        action_name = self._tool_output_action_name()
        checks = _tool_checks.get()
        if held is None and not saved:
            if checks is not None:
                checks.setdefault(call_id, {})[action_name] = 0
            return tool_result
        if held is None:
            held = {
                "content": _get_tool_message_content(tool_result),
                "version": 0,
                "seen": {**((checks or {}).get(call_id) or {})},
                "visited": [],
                "tool_name": tool_name,
                "input_payload": input_payload,
                "call_args": call_args,
            }
        held = {**held, "seen": {**held["seen"], action_name: held["version"]}}
        verdicts = (
            {f"{action_name}:{call_id}": {**saved[0], "tool_name": tool_name}}
            if saved
            else {}
        )
        holding = _hold(tool_result, call_id, held, verdicts)
        if holding is not None or not saved:
            return holding or tool_result
        # Reviewed in this task, a resume would run the tool and its check again,
        # and a check that passed then would skip the reviewer's Reject.
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
            title="Guardrail violation could not be reviewed",
            detail=(
                f"Guardrail '{self._name}' flagged the result of tool '{tool_name}', "
                "which can't be held for review: a Command that routes the run, "
                "whose update isn't a dict, or that has no message for the call."
            ),
            category=UiPathErrorCategory.USER,
        )

    def _create_tool_wrap_hook(self, guardrail_name: str) -> AgentMiddleware:
        """Create a wrap_tool_call hook that delegates to _run_tool_guardrail."""
        guardrails_in_use()
        middleware_instance = self
        self._tool_hook_prefix = guardrail_name

        async def _wrap_tool_call_func(
            request: ToolCallRequest,
            handler: Any,
        ) -> ToolMessage | Command[Any]:
            return await middleware_instance._run_tool_guardrail(request, handler)

        _wrap_tool_call_func.__name__ = f"{guardrail_name}_wrap_tool_call"
        return wrap_tool_call(_wrap_tool_call_func)

    _tool_hook_prefix: str = ""

    def _tool_output_action_name(self) -> str:
        return f"{self._tool_hook_prefix}_tool_output_action"

    def _tool_input_action_name(self) -> str:
        return f"{self._tool_hook_prefix}_tool_input_action"

    def _build_tool_hooks(
        self, guardrail_name: str
    ) -> tuple[list[AgentMiddleware], list[AgentMiddleware]]:
        """The Tool scope hooks: those to list first, and the rest.

        An action that may pause the run gets nodes of its own, listed first:

        - A result is checked in the tool's task. Before the next model call, or
          when the run ends, it is checked again if an earlier guardrail's
          reviewer edited it, then acted on; so before this guardrail's LLM input
          check reads it.
        - The arguments are checked, then acted on, after the model, before the
          tool runs; after_model hooks run in reverse list order, so after this
          guardrail's LLM output review.
        """
        wrap = self._create_tool_wrap_hook(guardrail_name)
        if not self._pauses:
            return [], [wrap]
        first: list[AgentMiddleware] = []
        tool, pre, post = (
            GuardrailScope.TOOL,
            GuardrailExecutionStage.PRE,
            GuardrailExecutionStage.POST,
        )
        if self._checks_tool_stage(post):
            action_name = self._tool_output_action_name()
            check_name = f"{guardrail_name}_tool_output_check"
            act = partial(self._act_on_tool_output, action_name)
            recheck = partial(self._recheck_tool_outputs, action_name)
            for node in (check_name, action_name):
                register_guardrail_node(f"{node}.before_model", tool, post)
                register_guardrail_node(f"{node}.after_agent", tool, post)
            register_guardrail_node(f"{action_name}.before_agent", tool, post)
            first.append(_ToolOutputNode(check_name, recheck, act))
            first.append(
                _ToolOutputActionNode(
                    action_name, act, recheck, self._drop_unfinished_reviews
                )
            )
        if self._checks_tool_stage(pre):
            action_name = self._tool_input_action_name()
            check_name = f"{guardrail_name}_tool_input_check"
            register_guardrail_node(f"{action_name}.after_model", tool, pre)
            register_guardrail_node(f"{check_name}.after_model", tool, pre)
            # after_model hooks run in reverse list order: the check, then the action.
            first.append(
                _AfterModelNode(
                    action_name, partial(self._act_on_tool_input, action_name)
                )
            )
            first.append(
                _AfterModelNode(
                    check_name, partial(self._check_tool_calls, action_name)
                )
            )
        return first, [wrap]

    def _tool_calls_to_check(
        self, state: Mapping[str, Any]
    ) -> tuple[AIMessage | None, list[tuple[str, Mapping[str, Any]]]]:
        """The model's last answer, and its calls this guardrail checks, by key."""
        answer = next(
            (
                m
                for m in reversed(state.get("messages", []))
                if isinstance(m, AIMessage)
            ),
            None,
        )
        if answer is None:
            return None, []
        return answer, [
            (_call_key(call, position), call)
            for position, call in enumerate(answer.tool_calls)
            if self._checks_tool(call.get("name", ""))
        ]

    async def _check_tool_calls(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Check the arguments of the model's tool calls; save the failed verdicts.

        The calls that passed are cleared with their arguments, for the tool.
        """
        answer, calls = self._tool_calls_to_check(state)

        async def check(call: Mapping[str, Any]) -> list[dict[str, Any]]:
            with _saving_verdicts() as saved:
                await self._check_tool_input(
                    call, _tool_input(call), state, beside_node=True
                )
            return saved

        verdicts = await asyncio.gather(*(check(call) for _, call in calls))
        failed = {
            key: saved[0]
            for (key, _), saved in zip(calls, verdicts, strict=True)
            if saved
        }
        cleared = {
            key: _cleared_call(call)
            for (key, call), saved in zip(calls, verdicts, strict=True)
            if not saved
        }
        update = _pending(
            action_name,
            {"message_id": answer.id, "calls": failed}
            if answer is not None and failed
            else None,
        )
        update[_OUTPUT_ACTIONS_KEY][_cleared_key(action_name)] = (
            {"calls": cleared} if calls else None
        )
        return update

    async def _act_on_tool_input(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Act on the failed tool calls, one after another; rewrite their arguments.

        A call the action lets through is cleared with the arguments it runs with.
        """
        pending = _verdict_for_node(state, action_name)
        if not pending:
            return None
        done = _pending(action_name, None)
        answer, calls = self._tool_calls_to_check(state)
        if answer is None or answer.id != pending["message_id"]:
            return done
        reviewed_args: dict[str, dict[str, Any]] = {}
        cleared_key = _cleared_key(action_name)
        record = (state.get(_OUTPUT_ACTIONS_KEY) or {}).get(cleared_key) or {}
        cleared = dict(record.get("calls") or {})
        for key, call in calls:
            verdict = pending["calls"].get(key)
            if verdict is None:
                continue
            with _acting_on(verdict):
                modified = await self._check_tool_input(
                    call, _tool_input(call), state, beside_node=True
                )
            cleared[key] = _cleared_call(call)
            if isinstance(modified, dict) and modified != call.get("args"):
                reviewed_args[key] = modified
                cleared[key] = _cleared_call({**call, "args": modified})
            elif modified is not None and not isinstance(modified, dict):
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
                    title="Reviewed tool arguments are not an object",
                    detail=(
                        f"Guardrail '{self._name}': the reviewer's arguments for tool "
                        f"'{call.get('name', '')}' are not a JSON object."
                    ),
                    category=UiPathErrorCategory.USER,
                )
        done[_OUTPUT_ACTIONS_KEY][cleared_key] = {"calls": cleared}
        if not reviewed_args:
            return done
        return {"messages": [_with_tool_args(answer, reviewed_args)], **done}

    async def _act_on_tool_output(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | Command[Any] | None:
        """Act on this guardrail's failed held results, one after another.

        An edit becomes the held content, so the guardrails after this one check
        it again. A result is released into its message once no review is left.
        """
        actions = dict(state.get(_OUTPUT_ACTIONS_KEY) or {})
        prefix = f"{action_name}:"
        mine = [
            key.removeprefix(prefix)
            for key, verdict in actions.items()
            if key.startswith(prefix) and verdict
        ]
        if not mine:
            return None
        update: dict[str, Any] = {}
        for call_id in self._in_message_order(state, mine):
            key = f"{prefix}{call_id}"
            verdict = actions[key]
            held = actions.get(_held_key(call_id))
            actions[key] = update[key] = None
            if not held:
                continue
            with _acting_on(verdict):
                modified = await self._check_tool_output(
                    held.get("tool_name", ""),
                    call_id,
                    self._extract_tool_output_data(
                        ToolMessage(content=held["content"], tool_call_id=call_id)
                    ),
                    held.get("input_payload"),
                    state,
                    beside_node=True,
                    call_args=held.get("call_args"),
                )
            if modified is not None:
                version = held["version"] + 1
                held = {
                    **held,
                    "content": _content_after(held["content"], modified, call_id),
                    "version": version,
                    "seen": {**held["seen"], action_name: version},
                }
            actions[_held_key(call_id)] = update[_held_key(call_id)] = held
        return _released(state, actions, update)

    async def _recheck_tool_outputs(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | Command[Any] | None:
        """Check again a held result an earlier guardrail's reviewer edited.

        Its own node, before this guardrail's action: the action then acts on a
        verdict about the result as it is now. A guardrail whose turn came before
        the edit doesn't check it again.
        """
        actions = dict(state.get(_OUTPUT_ACTIONS_KEY) or {})
        held_ids = [
            key.removeprefix(_HELD_PREFIX)
            for key, held in actions.items()
            if key.startswith(_HELD_PREFIX) and held
        ]
        if not held_ids:
            return None
        update: dict[str, Any] = {}
        for call_id in self._in_message_order(state, held_ids):
            held = actions[_held_key(call_id)]
            seen = held["seen"].get(action_name)
            if seen is not None and seen < held["version"]:
                with _saving_verdicts() as saved:
                    await self._check_tool_output(
                        held.get("tool_name", ""),
                        call_id,
                        self._extract_tool_output_data(
                            ToolMessage(content=held["content"], tool_call_id=call_id)
                        ),
                        held.get("input_payload"),
                        state,
                        beside_node=True,
                        call_args=held.get("call_args"),
                    )
                key = f"{action_name}:{call_id}"
                actions[key] = update[key] = (
                    {**saved[0], "tool_name": held.get("tool_name", "")}
                    if saved
                    else None
                )
                held = {**held, "seen": {**held["seen"], action_name: held["version"]}}
            held = {**held, "visited": [*held["visited"], action_name]}
            actions[_held_key(call_id)] = update[_held_key(call_id)] = held
        return _released(state, actions, update)

    def _in_message_order(
        self, state: Mapping[str, Any], call_ids: Sequence[str]
    ) -> list[str]:
        """``call_ids`` in the order of their results in the messages."""
        order = {
            m.tool_call_id: i
            for i, m in enumerate(state.get("messages", []))
            if isinstance(m, ToolMessage)
        }
        return sorted(call_ids, key=lambda call_id: order.get(call_id, len(order)))

    def _drop_unfinished_reviews(
        self, state: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """At the start of a run, remove the results an earlier run left held.

        Their review never finished (a Reject, or a run that wasn't resumed), so
        their placeholder becomes a note, and nothing they held is ever released.
        """
        actions = state.get(_OUTPUT_ACTIONS_KEY) or {}
        held_ids = [
            key.removeprefix(_HELD_PREFIX)
            for key, held in actions.items()
            if key.startswith(_HELD_PREFIX) and held
        ]
        if not held_ids:
            return None
        messages = state.get("messages", [])
        update: dict[str, Any] = {
            key: None
            for key in actions
            if any(key.endswith(f":{call_id}") for call_id in held_ids)
        }
        removed = []
        for call_id in held_ids:
            message = _tool_message(messages, call_id)
            if message is not None:
                removed.append(
                    message.model_copy(
                        update={"content": _REVIEW_UNFINISHED, "artifact": None}
                    )
                )
        result: dict[str, Any] = {_OUTPUT_ACTIONS_KEY: update}
        if removed:
            logger.warning(
                "Guardrail '%s': %d tool result(s) left waiting for review by an "
                "earlier run were removed.",
                self._name,
                len(removed),
            )
            result["messages"] = removed
        return result

    def _build_message_hooks(
        self,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        guardrail_name: str,
    ) -> list[AgentMiddleware]:
        """Build stage-gated message hooks for an AGENT or LLM scope.

        AGENT: ``PRE`` registers only ``before_agent``, ``POST`` only
        ``after_agent``, and ``PRE_AND_POST`` both. LLM: one model hook that
        checks the input, the output or both. Shared by the message-based
        middlewares (PII / harmful content / intellectual property).
        """
        include_pre = stage in (
            GuardrailExecutionStage.PRE,
            GuardrailExecutionStage.PRE_AND_POST,
        )
        include_post = stage in (
            GuardrailExecutionStage.POST,
            GuardrailExecutionStage.PRE_AND_POST,
        )
        hooks: list[AgentMiddleware] = []

        if scope == GuardrailScope.AGENT:
            if include_pre:
                hooks.extend(self._agent_input_hooks(guardrail_name))
            if include_post:
                hooks.extend(self._agent_output_hooks(guardrail_name))

        elif scope == GuardrailScope.LLM:
            hooks.append(
                self._create_model_wrap_hook(guardrail_name, include_pre, include_post)
            )
            if self._pauses:
                hooks.extend(
                    self._model_review_hooks(guardrail_name, include_pre, include_post)
                )

        return hooks

    def _agent_input_hooks(self, guardrail_name: str) -> list[AgentMiddleware]:
        """The Agent input check, and its action's node if the action may pause."""
        mw = self
        pauses = self._pauses
        action_name = f"{guardrail_name}_before_agent_action"

        async def _before_agent_func(
            state: AgentState[Any], runtime: Runtime
        ) -> dict[str, Any] | None:
            if not pauses:
                return mw._run_agent_input_check(state)
            with _saving_verdicts() as saved:
                mw._run_agent_input_check(state)
            return _pending(action_name, saved[0] if saved else None)

        _before_agent_func.__name__ = f"{guardrail_name}_before_agent"
        register_guardrail_node(
            f"{_before_agent_func.__name__}.before_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.PRE,
        )
        check = before_agent(_before_agent_func)
        if not pauses:
            return [check]

        def act(state: Mapping[str, Any]) -> dict[str, Any] | None:
            verdict = _verdict_for_node(state, action_name)
            if not verdict:
                return None
            with _acting_on(verdict):
                update = mw._run_agent_input_check(state) or {}
            return {**update, **_pending(action_name, None)}

        register_guardrail_node(
            f"{action_name}.before_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.PRE,
        )
        return [check, _BeforeAgentNode(action_name, act)]

    def _run_agent_input_check(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Check the agent's input; return the messages the action edited."""
        messages = list(state.get("messages", []))
        checked = [message.model_copy() for message in messages]
        self._check_messages(
            checked,
            scope=GuardrailScope.AGENT,
            stage=GuardrailExecutionStage.PRE,
            attachments=self._attachments_for(
                scope=GuardrailScope.AGENT,
                stage=GuardrailExecutionStage.PRE,
                state=state,
            ),
        )
        edited = [
            copy
            for copy, message in zip(checked, messages, strict=True)
            if copy.content != message.content
        ]
        return {"messages": edited} if edited else None

    def _agent_output_hooks(self, guardrail_name: str) -> list[AgentMiddleware]:
        """The Agent output check, and its action's node if the action may pause."""
        mw = self
        pauses = self._pauses
        action_name = f"{guardrail_name}_after_agent_action"

        async def _after_agent_func(
            state: AgentState[Any], runtime: Runtime
        ) -> dict[str, Any] | None:
            if not pauses:
                return mw._check_agent_output(state)
            with _saving_verdicts() as saved:
                mw._check_agent_output(state)
            return _pending(action_name, saved[0] if saved else None)

        _after_agent_func.__name__ = f"{guardrail_name}_after_agent"
        register_guardrail_node(
            f"{_after_agent_func.__name__}.after_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.POST,
        )
        check = after_agent(_after_agent_func)
        if not pauses:
            return [check]

        def act(state: Mapping[str, Any]) -> dict[str, Any] | None:
            verdict = _verdict_for_node(state, action_name)
            if not verdict:
                return None
            with _acting_on(verdict):
                update = mw._check_agent_output(state) or {}
            return {**update, **_pending(action_name, None)}

        register_guardrail_node(
            f"{action_name}.after_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.POST,
        )
        # after_agent hooks run in reverse list order: the check, then the action.
        return [_AfterAgentNode(action_name, act), check]

    def _model_review_hooks(
        self, guardrail_name: str, include_pre: bool, include_post: bool
    ) -> list[AgentMiddleware]:
        """The nodes an LLM check gets when its action may pause the run.

        The input check runs in the model hook's ``before_model`` node, and its
        action in the next one. The output is checked in an ``after_model`` node
        of its own, which runs before the model hook's, where the action runs.
        """
        hook_name = (
            f"{guardrail_name}_{_HOOK_STAGES[(include_pre, include_post)]}"
            "_wrap_model_call"
        )
        hooks: list[AgentMiddleware] = []
        if include_pre:
            action_name = f"{hook_name}_input_action"

            def act_on_input(state: Mapping[str, Any]) -> dict[str, Any] | None:
                verdict = _verdict_for_node(state, action_name)
                if not verdict:
                    return None
                with _acting_on(verdict):
                    update = self._run_input_check(state) or {}
                done = {**(update.get(_OUTPUT_ACTIONS_KEY) or {}), action_name: None}
                return {**update, _OUTPUT_ACTIONS_KEY: done}

            register_guardrail_node(
                f"{action_name}.before_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.PRE,
            )
            hooks.append(_BeforeModelNode(action_name, act_on_input))
        if include_post:
            check_name = f"{hook_name}_output_check"

            def check_output(state: Mapping[str, Any]) -> dict[str, Any]:
                return self._save_output_verdict(state, hook_name)

            register_guardrail_node(
                f"{check_name}.after_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.POST,
            )
            hooks.append(_AfterModelNode(check_name, check_output))
        return hooks

    def _save_input_verdict(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Check the model's input; leave a failed verdict for the action's node.

        The files a passed check sent are recorded here; those of a failed one by
        the action's node, once the action lets them through.
        """
        with _saving_verdicts() as saved:
            update = self._run_input_check(state) or {}
        if saved:
            return _pending(action_name, saved[0])
        return {**update, **_pending(action_name, None)}

    def _save_output_verdict(
        self, state: Mapping[str, Any], hook_name: str
    ) -> dict[str, Any]:
        """Check the model's answer; leave a failed verdict for the action's node."""
        messages = state.get("messages", [])
        position = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if isinstance(messages[i], AIMessage)
            ),
            None,
        )
        if position is None:
            return _pending(hook_name, None)
        answer = messages[position]
        if answer.id is not None:
            _pending_answers.discard(_pending_key(answer.id))
        violation = self._failed_output_check(
            answer,
            self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.POST,
                state=state,
            ),
            beside_node=True,
        )
        if violation is not None:
            violation.update(
                message_id=answer.id,
                input_text=_model_input_text(
                    messages[:position], read_fork_task(state)
                ),
                checked_at=_checked_at(),
            )
        return _pending(hook_name, violation)

    def _create_model_wrap_hook(
        self, guardrail_name: str, include_pre: bool, include_post: bool
    ) -> AgentMiddleware:
        """Create the hook that checks the model's input and output in the model node.

        Only the built-in Log acts there. Any other action may pause the run or
        raise, and inside the model call a retry or fallback middleware could
        catch that: its input check runs in the hook's ``before_model`` node and
        its output action in the ``after_model`` node. An output check that
        cannot run is raised in the ``after_model`` node too, whatever the action.
        """
        guardrails_in_use()
        mw = self
        # The stage keeps same-named PRE and POST guardrails distinct.
        stage = _HOOK_STAGES[(include_pre, include_post)]
        hook_name = f"{guardrail_name}_{stage}_wrap_model_call"
        self._files_sent_key = files_sent_key(hook_name, self._guardrail)
        # Exactly LogAction: a subclass may pause the run.
        outside_model = type(self.action) is not LogAction
        check_before_model = include_pre and outside_model
        act_after_model = include_post and outside_model
        # An action that may pause has its output checked in a node of its own.
        check_in_call = include_post and not self._pauses

        async def _wrap_model_call_func(request: ModelRequest, handler: Any) -> Any:
            recorded: dict[str, Any] = {}
            if include_pre and not check_before_model:
                recorded = mw._check_model_input(request)
            response = await handler(request)
            if include_post and not check_in_call:
                # Checked after the model: outer checks wait for its action.
                _mark_pending(response)
            elif include_post:
                response = mw._check_model_output(
                    request, response, hook_name, act_after_model=act_after_model
                )
            return _with_update(response, recorded) if recorded else response

        before: StateHook | None = None
        after: StateHook | None = None
        if check_before_model:
            register_guardrail_node(
                f"{hook_name}.before_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.PRE,
            )
            before = mw._input_check_hook(hook_name)
        if include_post:
            register_guardrail_node(
                f"{hook_name}.after_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.POST,
            )

            def after(state: Mapping[str, Any]) -> dict[str, Any] | None:
                return mw._run_output_action(state, hook_name)

        hook_class = {
            (False, False): _ModelGuardrailHook,
            (True, False): _WithInputCheck,
            (False, True): _WithOutputAction,
            (True, True): _WithInputCheckAndOutputAction,
        }[(before is not None, after is not None)]
        return hook_class(hook_name, _wrap_model_call_func, before, after)

    def _input_check_hook(self, hook_name: str) -> StateHook:
        """The ``before_model`` hook that checks the model's input."""
        if self._pauses:
            return partial(self._save_input_verdict, f"{hook_name}_input_action")
        return self._run_input_check

    def _check_model_input(self, request: ModelRequest) -> dict[str, Any]:
        """Check the messages the model gets (Log only: no edits, no raise).

        Returns the state update recording the files the check sent.
        """
        sent = self._check_messages(
            cast(list[BaseMessage], request.messages),
            scope=GuardrailScope.LLM,
            stage=GuardrailExecutionStage.PRE,
            attachments=self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.PRE,
                state=request.state,
            ),
            fork_task=read_fork_task(request.state),
        )
        return self._files_sent_update(sent)

    def _run_input_check(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Check the saved messages before the model; return the edited ones and
        the record of the files the check sent.

        A tool result held for review is checked as the model will read it once
        released, with what else the tool returned: a guardrail listed before
        the one reviewing it runs first. An edit of it goes into the held result,
        as a new version its reviewers check again; its placeholder stays.
        """
        viewed = _as_released(state)
        checked = [view.message.model_copy() for view in viewed]
        sent = self._check_messages(
            checked,
            scope=GuardrailScope.LLM,
            stage=GuardrailExecutionStage.PRE,
            attachments=self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.PRE,
                state=state,
            ),
            beside_node=True,
            fork_task=read_fork_task(state),
        )
        changed = [
            (view, copy)
            for copy, view in zip(checked, viewed, strict=True)
            if copy.content != view.message.content
        ]
        update = self._files_sent_update(sent)
        edited = [copy for view, copy in changed if not view.held]
        if edited:
            update["messages"] = edited
        held = _held_after_edits(state, [(v, c) for v, c in changed if v.held])
        if held:
            update[_OUTPUT_ACTIONS_KEY] = held
        return update or None

    def _check_model_output(
        self,
        request: ModelRequest,
        response: Any,
        hook_name: str,
        *,
        act_after_model: bool,
    ) -> Any:
        """Check the answer; leave a failed check's action, or the check itself if an
        inner action is pending, for the hook's node."""
        answer = _last_ai_message(response)
        state: Mapping[str, Any] = request.state or {}
        # A new turn's check replaces an earlier one's action (an answer from the
        # model cache can repeat its message id).
        stale = hook_name in (state.get(_OUTPUT_ACTIONS_KEY) or {})
        if answer is None:
            return _with_output_action(response, hook_name, None) if stale else response
        # The input from the state if an earlier middleware trimmed the request.
        task = read_fork_task(state)
        input_text = _model_input_text(request.messages, task) or _model_input_text(
            state.get("messages", []), task
        )
        attachments = self._attachments_for(
            scope=GuardrailScope.LLM,
            stage=GuardrailExecutionStage.POST,
            # The full history: an earlier middleware may have trimmed the request.
            state={**state, "messages": [*state.get("messages", []), answer]},
        )
        after_inner_action = (
            answer.id is not None and _pending_key(answer.id) in _pending_answers
        )
        violation: dict[str, Any] | None = None
        try:
            if after_inner_action:
                violation = {}  # checked in this hook's node, after the inner action
            elif act_after_model:
                violation = self._failed_output_check(answer, attachments)
            else:
                self._check_messages(
                    [answer],
                    scope=GuardrailScope.LLM,
                    stage=GuardrailExecutionStage.POST,
                    input_text=input_text,
                    attachments=attachments,
                )
        except AgentRuntimeError as error:
            # Raised in the hook's node, as a Block is, so a retry or fallback
            # middleware around the model call can't catch it.
            violation = {"error": _saved_error(error)}
        if violation is None:
            return _with_output_action(response, hook_name, None) if stale else response
        if answer.id is None:
            answer.id = str(uuid4())  # so the action's node finds it
        _pending_answers.add(_pending_key(answer.id))
        violation.update(message_id=answer.id, input_text=input_text)
        return _with_output_action(response, hook_name, violation)

    def _failed_output_check(
        self,
        answer: AIMessage,
        attachments: list[GuardrailAttachment] | None,
        *,
        beside_node: bool = False,
    ) -> dict[str, Any] | None:
        """Check the model's answer; if it fails, what its action's node needs.

        The payload is the answer's text, or with tool calls an object of its
        text and its calls' arguments. ``has_text`` is for an earlier version
        resuming the verdict: it writes an edit back only when the payload is the
        answer's text alone.
        """
        checked = answer_payload(answer)
        if not checked and not attachments:
            return None
        payload = checked or NO_TEXT_PLACEHOLDER
        scope, stage = GuardrailScope.LLM, GuardrailExecutionStage.POST
        with self._guardrail_errors():
            with guardrail_stage(
                scope,
                stage,
                beside_node=beside_node,
                execution_id=self.guardrail_options.container_execution_id,
            ):
                result, sent = self._evaluated_with_files(
                    payload_text(payload),
                    attachments,
                    scope,
                    stage,
                    component=component_label(scope),
                )
                failed = _with_container(
                    {
                        "result": result.model_dump(mode="json"),
                        "payload": payload,
                        "has_text": isinstance(checked, str) and bool(checked),
                    }
                )
                if sent:
                    failed["attachments"] = [a.model_dump(mode="json") for a in sent]
            _require_verdict(result)
            if result.result == GuardrailValidationResultType.VALIDATION_FAILED:
                return failed
        return None

    def _run_output_action(
        self, state: Mapping[str, Any], hook_name: str
    ) -> dict[str, Any] | None:
        """Run the output action left for this node and return the state update.

        Dropped if a later model turn replaced its answer.
        """
        violation = (state.get(_OUTPUT_ACTIONS_KEY) or {}).get(hook_name)
        if not violation:
            return None
        done: dict[str, Any] = {_OUTPUT_ACTIONS_KEY: {hook_name: None}}
        _pending_answers.discard(_pending_key(violation["message_id"]))
        answer = next(
            (
                message
                for message in reversed(state.get("messages", []))
                if isinstance(message, AIMessage)
            ),
            None,
        )
        if answer is None or answer.id != violation["message_id"]:
            return done
        if "error" in violation:
            raise _restored_error(violation["error"])
        if not self._pauses:
            violation = self._violation_now(violation, answer, state)
            if violation is None:
                return done
        scope, stage = GuardrailScope.LLM, GuardrailExecutionStage.POST
        payload = violation["payload"]
        input_text = violation.get("input_text")
        review = _acting_on(violation) if self._pauses else nullcontext()
        with (
            self._guardrail_errors(),
            review,
            guardrail_stage(
                scope,
                stage,
                beside_node=True,
                execution_id=self.guardrail_options.container_execution_id,
            ),
        ):
            modified_text = self._handle_validation_result(
                GuardrailValidationResult.model_validate(violation["result"]),
                payload,
                scope=scope,
                stage=stage,
                component=component_label(scope),
                input_payload=json.dumps(input_text) if input_text else None,
                attachments=_saved_attachments(violation),
            )
        return self._answer_edit_update(state, answer, payload, modified_text, done)

    def _answer_edit_update(
        self,
        state: Mapping[str, Any],
        answer: AIMessage,
        payload: Payload,
        modified_text: str | dict[str, Any] | None,
        done: dict[str, Any],
    ) -> dict[str, Any]:
        """The state update for an action's edit of the model's answer."""
        if modified_text is None or modified_text == payload:
            return done
        reviewed = None
        if payload == (answer_payload(answer) or NO_TEXT_PLACEHOLDER):
            reviewed = apply_answer_edit(answer, modified_text)
        if reviewed is None:
            raise self._unapplied_edit(_MODEL_ANSWER)
        if reviewed is answer:
            return done
        update = _structured_update(state, answer, reviewed)
        if update is None:
            raise self._unapplied_edit(_MODEL_ANSWER)
        messages = [reviewed, *update.pop("messages", [])]
        return {**update, "messages": messages, **done}

    def _violation_now(
        self,
        violation: dict[str, Any],
        answer: AIMessage,
        state: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """The violation for the answer as it is now; re-checks it if it changed."""
        checked = (
            "result" in violation
            and (answer_payload(answer) or NO_TEXT_PLACEHOLDER) == violation["payload"]
        )
        if checked:
            return violation
        rechecked = self._failed_output_check(
            answer,
            self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.POST,
                state=state,
            ),
            beside_node=True,
        )
        if rechecked is None:
            return None
        earlier = {k: v for k, v in violation.items() if k != "attachments"}
        return {**earlier, **rechecked}

    def _check_agent_output(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Check the agent's output at Agent POST; return any state update."""
        # POST validates the agent's OUTPUT — the final AI message —
        # not the whole conversation, so the flagged content maps back
        # to a single message (an escalation's ReviewedOutputs edit can
        # be applied) and the original input is carried separately as
        # input_text. Mirrors the LLM-scope output check.
        messages = state.get("messages", [])
        answer = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if answer is None:
            return None
        reviewed = answer.model_copy()
        self._check_messages(
            [reviewed],
            scope=GuardrailScope.AGENT,
            stage=GuardrailExecutionStage.POST,
            input_text=self._last_input_text(messages),
            attachments=self._attachments_for(
                scope=GuardrailScope.AGENT,
                stage=GuardrailExecutionStage.POST,
                state=state,
            ),
        )
        if reviewed.content == answer.content:
            return None
        return {"messages": [reviewed]}

    def _last_input_text(self, messages: Sequence[BaseMessage]) -> str | None:
        """Return the last HumanMessage text — the input for a POST check.

        Used by output (POST) checks to supply the original input alongside the
        flagged output when escalating an output violation.
        """
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return extract_text_from_messages([msg]) or None
        return None

    @contextmanager
    def _guardrail_errors(self) -> Generator[None]:
        """Turn an action's block into the run's guardrail violation."""
        try:
            yield
        except GuardrailBlockException as exc:
            if self.guardrail_options.block_cause:
                raise convert_block_exception(exc) from exc
            raise convert_block_exception(exc) from None

    def _check_messages(
        self,
        messages: list[BaseMessage],
        scope: GuardrailScope | None = None,
        stage: GuardrailExecutionStage | None = None,
        input_text: Payload | None = None,
        attachments: list[GuardrailAttachment] | None = None,
        *,
        beside_node: bool = False,
        fork_task: ForkTask | None = None,
    ) -> list[GuardrailAttachment] | None:
        """Evaluate guardrail against message text; apply action on violation.

        At LLM scope the input check reads only what is new since the model's last
        answer (tool results included), and the output check reads the answer's
        text and its tool calls' arguments. An action's edit of the input is
        written back line by line; one that can't be ends the run.

        ``input_text`` is the original input for a POST (output) check — the
        message that produced the flagged output — so an escalation can show it
        as ``Inputs`` alongside the flagged ``Outputs``. ``attachments`` are the
        file references sent with the text; with files but no text, the
        placeholder ``NO_TEXT_PLACEHOLDER`` is evaluated instead. Returns the files
        the service read (see :func:`files_read`).
        """
        llm_input = scope == GuardrailScope.LLM and stage == GuardrailExecutionStage.PRE
        llm_output = (
            scope == GuardrailScope.LLM and stage == GuardrailExecutionStage.POST
        )
        text = _checked_text(
            messages, llm_input=llm_input, llm_output=llm_output, task=fork_task
        )
        if not text and not attachments:
            return None
        payload = text or NO_TEXT_PLACEHOLDER

        with self._guardrail_errors():
            with guardrail_stage(
                scope,
                stage,
                beside_node=beside_node,
                execution_id=self.guardrail_options.container_execution_id,
            ):
                result, sent = self._evaluated_with_files(
                    payload_text(payload),
                    attachments,
                    scope,
                    stage,
                    component=component_label(scope),
                )
                modified_text = self._handle_validation_result(
                    result,
                    payload,
                    scope=scope,
                    stage=stage,
                    component=component_label(scope),
                    input_payload=json.dumps(input_text) if input_text else None,
                    attachments=sent,
                )
            read = files_read(result, sent) if sent else None
            if not (llm_input or llm_output):
                if isinstance(text, str) and text:
                    _apply_text_modification(messages, text, modified_text)
                return read
            self._write_llm_edit(
                messages,
                text,
                payload,
                modified_text,
                llm_output=llm_output,
                fork_task=fork_task,
            )
        return read

    def _write_llm_edit(
        self,
        messages: list[BaseMessage],
        text: Payload,
        payload: Payload,
        modified_text: str | dict[str, Any] | None,
        *,
        llm_output: bool,
        fork_task: ForkTask | None = None,
    ) -> None:
        """Write an action's edit of an LLM check's payload back, or end the run."""
        if modified_text is None or modified_text == payload:
            return
        if llm_output:
            raise self._unapplied_edit(_MODEL_ANSWER)
        review = _review.get()
        verdict = review.verdict if review is not None else None
        saved = verdict.get("payload", _UNSAVED) if verdict is not None else payload
        if saved != payload:
            # Only a verdict saved by an earlier version, in its own format, may be
            # approved as it was shown; one that saved no payload showed the
            # messages' text. A verdict for other content always ends the run.
            if saved is _UNSAVED:
                saved = extract_text_from_messages(messages)
            elif not (
                isinstance(saved, str)
                and saved != NO_TEXT_PLACEHOLDER
                and isinstance(payload, dict)
            ):
                raise self._unapplied_edit(_MODEL_INPUT)
            if modified_text == saved:
                return
            raise self._unapplied_edit(_MODEL_INPUT)
        if not text or not apply_input_edit(messages, modified_text, fork_task):
            raise self._unapplied_edit(_MODEL_INPUT)

    def _unapplied_edit(self, what: str) -> AgentRuntimeError:
        """The run's end when an edit can't be written back to what was checked."""
        code = (
            AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR
            if self._pauses
            else AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        return AgentRuntimeError(
            code=code,
            title="The guardrail's edit could not be applied",
            detail=(
                f"Guardrail '{self._name}': the edit of the {what} doesn't map back "
                "onto what was checked, so the run stops rather than go on with "
                "the unedited content."
            ),
            category=UiPathErrorCategory.USER,
        )
