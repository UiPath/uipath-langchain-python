import asyncio
import json
import logging
import re
from functools import wraps
from typing import Any, Callable

from langgraph.types import Command
from uipath.core.guardrails import (
    DeterministicGuardrail,
    DeterministicGuardrailsService,
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform import UiPath
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import (
    BaseGuardrail,
    BuiltInValidatorGuardrail,
    GuardrailAttachment,
    GuardrailScope,
    GuardrailTerminationMode,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.attachments.job_attachments import (
    files_read,
    files_sent_key,
    unsent_attachments,
)
from uipath_langchain.agent.guardrails.agent_scope import AgentScopeIO
from uipath_langchain.agent.guardrails.attachment_refs import (
    resolve_guardrail_attachments,
    resolve_referenced_attachments,
)
from uipath_langchain.agent.guardrails.types import (
    ExecutionStage,
    GuardrailEnforcementContext,
)
from uipath_langchain.agent.guardrails.utils import (
    _extract_tool_output_data,
    _extract_tools_args_from_message,
    current_tool_call_args,
    get_message_content,
    llm_payload,
)
from uipath_langchain.agent.messages.guardrail_payloads import (
    NO_TEXT_PLACEHOLDER,
    payload_text,
)
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState

from ..exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    centralized_guardrail_error,
)
from ..exceptions.guardrail_block import (
    GuardrailBlock,
    get_guardrail_block,
    set_guardrail_block,
)

logger = logging.getLogger(__name__)

_NOTHING_TO_CHECK = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)


def _evaluate_deterministic_guardrail(
    state: AgentGuardrailsGraphState,
    guardrail: DeterministicGuardrail,
    execution_stage: ExecutionStage,
    input_data_extractor: Callable[[AgentGuardrailsGraphState], dict[str, Any]],
    output_data_extractor: Callable[[AgentGuardrailsGraphState], dict[str, Any]] | None,
):
    """Evaluate deterministic guardrail.

    Args:
        state: The current agent graph state.
        guardrail: The deterministic guardrail to evaluate.
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).
        input_data_extractor: Function to extract input data from state.
        output_data_extractor: Function to extract output data from state (optional).

    Returns:
        The guardrail evaluation result.
    """
    service = DeterministicGuardrailsService()
    input_data = input_data_extractor(state)

    if execution_stage == ExecutionStage.PRE_EXECUTION:
        return service.evaluate_pre_deterministic_guardrail(
            input_data=input_data, guardrail=guardrail
        )
    else:  # POST_EXECUTION
        output_data = output_data_extractor(state) if output_data_extractor else {}
        return service.evaluate_post_deterministic_guardrail(
            input_data=input_data,
            output_data=output_data,
            guardrail=guardrail,
        )


async def _evaluate_builtin_guardrail(
    guardrail: BuiltInValidatorGuardrail,
    text: str,
    attachments: list[GuardrailAttachment] | None = None,
    termination_mode: GuardrailTerminationMode | None = None,
    enforcement_context: GuardrailEnforcementContext | None = None,
) -> tuple[GuardrailValidationResult, list[GuardrailAttachment] | None]:
    """Evaluate built-in validator guardrail.

    Args:
        guardrail: The built-in validator guardrail to evaluate.
        text: The payload text to validate.
        attachments: Resolved attachment references the validator may inspect.
        termination_mode: When the service may stop scanning; ``FAIL_FAST`` stops
            at the first violation.
        enforcement_context: What the check guards, when, and what the agent
            does on a violation; the service records it on the evaluation span.

    Returns:
        The guardrail evaluation result and the attachments the verdict was based on
        (``None`` after a text-only retry).
    """
    uipath = UiPath()
    enforcement_kwargs: dict[str, Any] = (
        {
            "scope": enforcement_context.scope,
            "execution_stage": enforcement_context.execution_stage.value,
            "action_type": enforcement_context.action_type,
        }
        if enforcement_context
        else {}
    )
    try:
        result = await asyncio.to_thread(
            uipath.guardrails.evaluate_guardrail,
            text,
            guardrail,
            attachments=attachments,
            termination_mode=termination_mode,
            **enforcement_kwargs,
        )
        return result, attachments
    except EnrichedException as exc:
        if (blocked := centralized_guardrail_error(exc)) is not None:
            raise blocked from exc
        # Any other 400 with attachments means the references were rejected; a file
        # must never fail the run, so evaluate the text alone.
        if not attachments or exc.status_code != 400:
            raise
        if text == NO_TEXT_PLACEHOLDER:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
                title="The guardrail could not check the files",
                detail=f"Guardrail '{guardrail.name}': the service rejected the "
                "files, and there is no text to check without them.",
                category=UiPathErrorCategory.USER,
            ) from exc
        logger.warning(
            "Guardrail '%s' rejected the attachment references (HTTP 400); "
            "re-evaluating without attachments.",
            guardrail.name,
        )
        result = await asyncio.to_thread(
            uipath.guardrails.evaluate_guardrail,
            text,
            guardrail,
            attachments=None,
            termination_mode=termination_mode,
            **enforcement_kwargs,
        )
        return result, None


def _flagged_file_names(
    guardrail_result: GuardrailValidationResult,
    attachments: list[GuardrailAttachment] | None,
) -> list[str] | None:
    """Names of the sent attachments the guardrail service flagged, in the order sent."""
    flagged_ids = {
        attachment_id.lower()
        for attachment_id in guardrail_result.flagged_attachment_ids or []
    }
    names = [
        attachment.file_name
        for attachment in attachments or []
        if attachment.id.lower() in flagged_ids
    ]
    return names or None


def _files_read(
    guardrail_result: GuardrailValidationResult,
    attachments: list[GuardrailAttachment] | None,
    files_check: str | None,
) -> dict[str, list[str]] | None:
    """The record of the files ``files_check`` sent that the service read."""
    if not (files_check and attachments):
        return None
    read = files_read(guardrail_result, attachments)
    return {files_check: [a.id.lower() for a in read]} if read else None


def _failure_details(guardrail_result: GuardrailValidationResult) -> str:
    """The details of a failed verdict.

    A guardrail that could not be evaluated (fail-closed) says so instead of
    reporting the provider error as a violation.
    """
    if guardrail_result.error_type is None:
        return guardrail_result.reason
    return (
        f"Guardrail could not be evaluated "
        f"({guardrail_result.error_type.value}): {guardrail_result.reason}"
    )


def _create_validation_command(
    guardrail_result: GuardrailValidationResult,
    success_node: str,
    failure_node: str,
    attachments: list[GuardrailAttachment] | None = None,
    files_check: str | None = None,
) -> Command[Any]:
    """Create command based on validation result.

    ``guardrail_flagged_file_names``, ``guardrail_attachments`` (the files sent, as
    plain dicts so the checkpoint stays msgpack-safe) and
    ``guardrail_validation_error_type`` are written on every outcome so that a value
    from an earlier guardrail never survives the inner-state merge.

    Args:
        guardrail_result: The guardrail evaluation result.
        success_node: Node to route to on validation pass.
        failure_node: Node to route to on validation fail.
        attachments: Attachment references sent with the evaluation.
        files_check: The LLM input check whose record of sent files gets them: on a
            pass at once, on a failure once an action lets the run continue.

    Returns:
        Command to update state and route to appropriate node.

    Raises:
        AgentRuntimeError: If the result is neither PASSED nor VALIDATION_FAILED.
    """
    span_id = getattr(guardrail_result, "span_id", None)
    flagged_file_names = _flagged_file_names(guardrail_result, attachments)
    sent_attachments = [a.model_dump() for a in attachments] if attachments else None
    files_read = _files_read(guardrail_result, attachments, files_check)

    if guardrail_result.result == GuardrailValidationResultType.PASSED:
        inner_state: dict[str, Any] = {
            "guardrail_validation_result": True,
            "guardrail_validation_details": guardrail_result.reason,
            "guardrail_validation_error_type": None,
            "guardrail_flagged_file_names": flagged_file_names,
            "guardrail_attachments": sent_attachments,
        }
        if files_read:
            inner_state["guardrail_files_sent"] = files_read
        if span_id:
            inner_state["guardrail_span_id"] = span_id
        return Command(
            goto=success_node,
            update={"inner_state": inner_state},
        )

    if guardrail_result.result == GuardrailValidationResultType.VALIDATION_FAILED:
        inner_state = {
            "guardrail_validation_result": False,
            "guardrail_validation_details": _failure_details(guardrail_result),
            "guardrail_validation_error_type": (
                guardrail_result.error_type.value
                if guardrail_result.error_type is not None
                else None
            ),
            "guardrail_flagged_file_names": flagged_file_names,
            "guardrail_attachments": sent_attachments,
        }
        if files_read:
            inner_state["guardrail_files_sent_pending"] = files_read
        if span_id:
            inner_state["guardrail_span_id"] = span_id
        return Command(
            goto=failure_node,
            update={"inner_state": inner_state},
        )

    # For other results (FEATURE_DISABLED, ENTITLEMENTS_MISSING, etc.), interrupt execution
    raise AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        title="Guardrail validation error",
        detail=guardrail_result.reason
        or f"Guardrail validation returned unexpected result: {guardrail_result.result.value}",
        category=UiPathErrorCategory.DEPLOYMENT,
    )


def end_run_on_policy_block(
    node: Callable[[AgentGuardrailsGraphState], Any],
) -> Callable[[AgentGuardrailsGraphState], Any]:
    """End the run as blocked when an AI Trust Layer policy blocks a check's retry
    without files, as when it blocks the first call."""

    @wraps(node)
    async def guarded(state: AgentGuardrailsGraphState) -> Any:
        try:
            return await node(state)
        except EnrichedException as exc:
            if (blocked := centralized_guardrail_error(exc)) is not None:
                raise blocked from exc
            raise

    return guarded


def route_failed_check_to_action(
    node: Callable[[AgentGuardrailsGraphState], Any],
    success_node: str,
    action_node: str,
) -> Callable[[AgentGuardrailsGraphState], Any]:
    """Send a check that raises to the action, like one the service couldn't do.

    An AI Trust Layer policy that blocks the check's own call still ends the run.
    """

    @wraps(node)
    async def guarded(state: AgentGuardrailsGraphState) -> Any:
        try:
            return await node(state)
        except Exception as exc:
            block = get_guardrail_block(exc)
            if block is None or not block.unchecked:
                raise
            return _create_validation_command(
                GuardrailValidationResult(
                    result=GuardrailValidationResultType.VALIDATION_FAILED,
                    reason=str(exc) or type(exc).__name__,
                    error_type=GuardrailValidationErrorType.INTERNAL_ERROR,
                ),
                success_node,
                action_node,
            )

    return guarded


AttachmentSource = Callable[[AgentGuardrailsGraphState], Any]
"""Reads, from the state, the payload whose file mentions a guardrail inspects."""


async def _resolve_attachments(
    state: AgentGuardrailsGraphState,
    guardrail: BuiltInValidatorGuardrail,
    attachment_source: AttachmentSource | None,
    files_check: str | None = None,
) -> list[GuardrailAttachment] | None:
    """Attachment references for one built-in guardrail evaluation.

    Without a source the guardrail judges the conversation so far, so it reads the run's
    whole attachment registry; an LLM input check (``files_check``) only the files it
    has not sent yet (see :func:`unsent_attachments`). With a source it judges a
    single payload, so it reads only the files that payload mentions. ``None`` lets
    the backend fall back to the text; a source that raises gets that too. Never
    raises.
    """
    registry = state.inner_state.job_attachments
    if attachment_source is None:
        if files_check is not None:
            left_out = state.inner_state.left_out_files
            registry = {k: v for k, v in registry.items() if not left_out.get(k)}
            registry = unsent_attachments(
                registry, state.inner_state.guardrail_files_sent, files_check
            )
        return await resolve_guardrail_attachments(registry, guardrail)
    try:
        source = attachment_source(state)
    except Exception:
        logger.warning(
            "Could not read the payload of guardrail '%s' for files; evaluating "
            "without them.",
            guardrail.name,
            exc_info=True,
        )
        return None
    return resolve_referenced_attachments(source, registry, guardrail)


def _create_guardrail_node(
    guardrail: BaseGuardrail,
    scope: GuardrailScope,
    execution_stage: ExecutionStage,
    payload_generator: Callable[[AgentGuardrailsGraphState], str],
    success_node: str,
    failure_node: str,
    input_data_extractor: Callable[[AgentGuardrailsGraphState], dict[str, Any]]
    | None = None,
    output_data_extractor: Callable[[AgentGuardrailsGraphState], dict[str, Any]]
    | None = None,
    tool_name: str | None = None,
    tool_type: str | None = None,
    termination_mode: GuardrailTerminationMode | None = None,
    attachment_source: AttachmentSource | None = None,
    enforcement_context: GuardrailEnforcementContext | None = None,
) -> tuple[str, Callable[[AgentGuardrailsGraphState], Any]]:
    """Private factory for guardrail evaluation nodes.

    Returns a node with observability metadata attached as __metadata__ attribute:
    - goto success_node on validation pass
    - goto failure_node on validation fail

    ``attachment_source`` picks the files a built-in guardrail inspects; see
    :func:`_resolve_attachments`. An LLM input check records the files the service
    read under its node's name and settings, so it sends each held file once; a
    failed check leaves them in ``guardrail_files_sent_pending`` for an action that
    lets the run continue. ``enforcement_context`` is sent with a built-in check for
    the service's evaluation span. A built-in check with neither text nor files
    passes without an evaluation, and one with files but no text evaluates
    ``NO_TEXT_PLACEHOLDER``; whitespace counts as no text.
    """
    raw_node_name = f"{scope.name}_{execution_stage.name}_{guardrail.name}"
    node_name = re.sub(r"\W+", "_", raw_node_name.lower()).strip("_")
    files_check = (
        files_sent_key(node_name, guardrail)
        if scope == GuardrailScope.LLM
        and execution_stage == ExecutionStage.PRE_EXECUTION
        else None
    )

    metadata: dict[str, Any] = {
        "tool_name": tool_name,
        "tool_type": tool_type,
        "guardrail": guardrail,
        "scope": scope,
        "execution_stage": execution_stage,
        "payload": {"input": None, "output": None},
    }

    async def node(
        state: AgentGuardrailsGraphState,
    ):
        try:
            attachments: list[GuardrailAttachment] | None = None
            # Route to appropriate evaluation service based on guardrail type and scope
            if (
                isinstance(guardrail, DeterministicGuardrail)
                and scope == GuardrailScope.TOOL
                and input_data_extractor is not None
            ):
                # Extract and store input/output data for observability
                input_data = input_data_extractor(state)
                metadata["payload"]["input"] = input_data
                if (
                    output_data_extractor
                    and execution_stage == ExecutionStage.POST_EXECUTION
                ):
                    output_data = output_data_extractor(state)
                    metadata["payload"]["output"] = output_data

                result = _evaluate_deterministic_guardrail(
                    state,
                    guardrail,
                    execution_stage,
                    input_data_extractor,
                    output_data_extractor,
                )
            elif isinstance(guardrail, BuiltInValidatorGuardrail):
                # Generate and store payload for observability
                payload = payload_generator(state)
                attachments = await _resolve_attachments(
                    state, guardrail, attachment_source, files_check
                )
                # The guardrails API rejects a blank input (HTTP 400); a blank
                # payload is not a violation, so there is nothing to evaluate.
                if not payload.strip():
                    if not attachments:
                        return _create_validation_command(
                            _NOTHING_TO_CHECK, success_node, failure_node
                        )
                    payload = NO_TEXT_PLACEHOLDER
                if execution_stage == ExecutionStage.PRE_EXECUTION:
                    metadata["payload"]["input"] = payload
                else:
                    metadata["payload"]["output"] = payload

                result, attachments = await _evaluate_builtin_guardrail(
                    guardrail,
                    payload,
                    attachments,
                    termination_mode,
                    enforcement_context,
                )
            else:
                # Provide specific error message for DeterministicGuardrails with wrong scope
                if isinstance(guardrail, DeterministicGuardrail):
                    raise AgentRuntimeError(
                        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
                        title="Invalid guardrail scope",
                        detail=f"DeterministicGuardrail '{guardrail.name}' can only be used with TOOL scope. "
                        f"Current scope: {scope.name}. "
                        f"Please configure this guardrail to use only TOOL scope.",
                        category=UiPathErrorCategory.USER,
                    )
                else:
                    raise AgentRuntimeError(
                        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
                        title="Unsupported guardrail type",
                        detail=f"Guardrail type '{type(guardrail).__name__}' is not supported. "
                        f"Expected DeterministicGuardrail (TOOL scope only) or BuiltInValidatorGuardrail.",
                        category=UiPathErrorCategory.USER,
                    )

            return _create_validation_command(
                result, success_node, failure_node, attachments, files_check
            )

        except Exception as exc:
            set_guardrail_block(
                exc,
                GuardrailBlock(
                    scope=scope,
                    output=execution_stage == ExecutionStage.POST_EXECUTION,
                    component=tool_name,
                    unchecked=True,
                ),
            )
            logger.error(
                "Failed to evaluate guardrail '%s': %s",
                guardrail.name,
                exc,
            )
            raise

    node.__metadata__ = metadata  # type: ignore[attr-defined]

    return node_name, node


def create_llm_guardrail_node(
    guardrail: BaseGuardrail,
    execution_stage: ExecutionStage,
    success_node: str,
    failure_node: str,
    *,
    termination_mode: GuardrailTerminationMode | None = None,
    enforcement_context: GuardrailEnforcementContext | None = None,
) -> tuple[str, Callable[[AgentGuardrailsGraphState], Any]]:
    def _payload_generator(state: AgentGuardrailsGraphState) -> str:
        payload = llm_payload(state.messages, execution_stage)
        return payload_text(payload) if payload else ""

    def _tool_call_args(state: AgentGuardrailsGraphState) -> Any:
        if not state.messages:
            return None
        return _extract_tools_args_from_message(state.messages[-1])

    return _create_guardrail_node(
        guardrail,
        GuardrailScope.LLM,
        execution_stage,
        _payload_generator,
        success_node,
        failure_node,
        termination_mode=termination_mode,
        attachment_source=(
            _tool_call_args
            if execution_stage == ExecutionStage.POST_EXECUTION
            else None
        ),
        enforcement_context=enforcement_context,
    )


def create_agent_init_guardrail_node(
    guardrail: BaseGuardrail,
    execution_stage: ExecutionStage,
    success_node: str,
    failure_node: str,
    *,
    termination_mode: GuardrailTerminationMode | None = None,
    enforcement_context: GuardrailEnforcementContext | None = None,
    io: AgentScopeIO | None = None,
) -> tuple[str, Callable[[AgentGuardrailsGraphState], Any]]:
    """An agent input check: on the last message, or on what ``io`` reads."""

    def _payload_generator(state: AgentGuardrailsGraphState) -> str:
        if not state.messages:
            return ""
        return get_message_content(state.messages[-1])

    return _create_guardrail_node(
        guardrail,
        GuardrailScope.AGENT,
        execution_stage,
        _payload_generator if io is None else io.input_text,
        success_node,
        failure_node,
        termination_mode=termination_mode,
        attachment_source=None if io is None else io.input_files,
        enforcement_context=enforcement_context,
    )


def create_agent_terminate_guardrail_node(
    guardrail: BaseGuardrail,
    execution_stage: ExecutionStage,
    success_node: str,
    failure_node: str,
    *,
    termination_mode: GuardrailTerminationMode | None = None,
    enforcement_context: GuardrailEnforcementContext | None = None,
    io: AgentScopeIO | None = None,
) -> tuple[str, Callable[[AgentGuardrailsGraphState], Any]]:
    """An agent output check: on the agent's result, or on what ``io`` reads."""

    def _payload_generator(state: AgentGuardrailsGraphState) -> str:
        return str(state.inner_state.agent_result)

    def _agent_result(state: AgentGuardrailsGraphState) -> Any:
        return state.inner_state.agent_result

    return _create_guardrail_node(
        guardrail,
        GuardrailScope.AGENT,
        execution_stage,
        _payload_generator if io is None else io.output_text,
        success_node,
        failure_node,
        termination_mode=termination_mode,
        attachment_source=_agent_result if io is None else io.output_files,
        enforcement_context=enforcement_context,
    )


def create_tool_guardrail_node(
    guardrail: BaseGuardrail,
    execution_stage: ExecutionStage,
    success_node: str,
    failure_node: str,
    tool_name: str,
    tool_type: str | None = None,
    termination_mode: GuardrailTerminationMode | None = None,
    enforcement_context: GuardrailEnforcementContext | None = None,
) -> tuple[str, Callable[[AgentGuardrailsGraphState], Any]]:
    """Create a guardrail node for TOOL scope guardrails.

    Args:
        guardrail: The guardrail to evaluate.
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).
        success_node: Node to route to on validation pass.
        failure_node: Node to route to on validation fail.
        tool_name: Name of the tool to extract arguments from.
        tool_type: Optional type of the tool (e.g., "process", "escalation", "mcp").
        termination_mode: When the guardrail service may stop scanning.
        enforcement_context: What a built-in check guards, when, and its action.

    Returns:
        A tuple of (node_name, node_function) for the guardrail evaluation node.
    """

    def _current_call_args(state: AgentGuardrailsGraphState) -> dict[str, Any]:
        return current_tool_call_args(state.messages, tool_name, execution_stage)

    def _payload_generator(state: AgentGuardrailsGraphState) -> str:
        """Extract tool call arguments for the specified tool name.

        Args:
            state: The current agent graph state.

        Returns:
            JSON string of the tool call arguments, or empty string if not found.
        """
        if not state.messages:
            return ""

        if execution_stage == ExecutionStage.PRE_EXECUTION:
            return json.dumps(_current_call_args(state))

        return get_message_content(state.messages[-1])

    # Create closures for input/output data extraction (for deterministic guardrails)
    def _input_data_extractor(state: AgentGuardrailsGraphState) -> dict[str, Any]:
        return _current_call_args(state)

    def _output_data_extractor(state: AgentGuardrailsGraphState) -> dict[str, Any]:
        return _extract_tool_output_data(state)

    def _tool_result(state: AgentGuardrailsGraphState) -> Any:
        # A mention always carries the literal ``ID`` key; skip parsing plain-text
        # results, which the output extractor would otherwise warn about.
        if not state.messages or "ID" not in get_message_content(state.messages[-1]):
            return None
        return _extract_tool_output_data(state)

    return _create_guardrail_node(
        guardrail,
        GuardrailScope.TOOL,
        execution_stage,
        _payload_generator,
        success_node,
        failure_node,
        _input_data_extractor,
        _output_data_extractor,
        tool_name,
        tool_type,
        termination_mode=termination_mode,
        attachment_source=(
            _current_call_args
            if execution_stage == ExecutionStage.PRE_EXECUTION
            else _tool_result
        ),
        enforcement_context=enforcement_context,
    )
