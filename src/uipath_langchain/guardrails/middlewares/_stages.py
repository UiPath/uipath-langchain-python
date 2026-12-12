"""One guardrail's check and action, for a host that is not a LangChain agent.

``create_agent`` runs a guardrail through the hooks ``BuiltInGuardrailMiddlewareMixin``
builds. A host with its own graph, such as the low-code agent, places the check and
the action in its own nodes and calls them through ``GuardrailStages``: the
evaluation, the verdict saved for the action's node, the action's dispatch and
the spans are the ones coded and advanced agents run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from uipath.core.guardrails import GuardrailScope, GuardrailValidationResult
from uipath.platform.guardrails import GuardrailAttachment
from uipath.platform.guardrails.decorators import GuardrailExecutionStage


@dataclass(frozen=True)
class GuardrailOptions:
    """Behaviour a harness asks of the shared guardrail logic.

    Every default is what coded and advanced agents get today.

    Attributes:
        termination_mode: Send ``terminationMode`` with an evaluation: fail fast
            for Block and Log, evaluate all otherwise.
        raw_evaluation_errors: Log and re-raise the guardrail service's or the
            rule engine's own error instead of ``TERMINATION_GUARDRAIL_ERROR``.
        files_rejection_is_user_error: When the service rejects the files of a
            check that has no text, end the run with the user error "The
            guardrail could not check the files".
        rule_span_shows_rules: On a custom rule's evaluation span, write the
            failure text as ``validationResult``, the rule descriptions as
            ``details`` and the checked data as ``payload``.
        action_span_links_rule_check: Give a custom rule's action span the
            ``guardrailSpanId`` of its evaluation span.
        filter_span_reason: Write ``reason`` on a Filter action span.
        formatted_block_error: Write a Block's error on its span and container
            as the formatted runtime error, not "Guardrail violation: ...".
        escalate_span_without_review: Record an Escalate action span when the
            action ends without asking a reviewer.
        container_execution_id: Copy ``execution.id`` onto a stage container.
        block_cause: Chain a Block's runtime error to the action's exception.
    """

    termination_mode: bool = False
    raw_evaluation_errors: bool = False
    files_rejection_is_user_error: bool = False
    rule_span_shows_rules: bool = False
    action_span_links_rule_check: bool = False
    filter_span_reason: bool = True
    formatted_block_error: bool = False
    escalate_span_without_review: bool = True
    container_execution_id: bool = True
    block_cause: bool = True


@dataclass(frozen=True)
class Check:
    """What one evaluation decided.

    Attributes:
        result: The guardrail's result; always a pass or a failure.
        verdict: Set when the check failed: what the action's node needs, as
            checkpointable data (the result, the payload, the files sent, the
            check's time and span container).
        files_read: The files the service read, for the host's record of the
            files an LLM input check has already sent.
    """

    result: GuardrailValidationResult
    verdict: dict[str, Any] | None
    files_read: list[GuardrailAttachment] | None = None

    @property
    def passed(self) -> bool:
        """Whether the checked content may go on unchanged."""
        return self.verdict is None


class GuardrailStages:
    """The check and the action of one guardrail, called from the host's nodes.

    ``guardrail`` is a ``BuiltInGuardrailMiddlewareMixin`` built without its
    LangChain hooks. The host owns what each stage checks and how an edit is
    written back to its state.
    """

    def __init__(self, guardrail: Any) -> None:
        self._guardrail = guardrail

    async def check(
        self,
        payload: str | dict[str, Any],
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        attachments: list[GuardrailAttachment] | None = None,
        tool_args: dict[str, Any] | None = None,
        component: str | None = None,
        call_id: str | None = None,
    ) -> Check:
        """Evaluate ``payload`` in the stage's container; never act.

        Runs off the event loop. A result that is neither a pass nor a failure
        ends the run, as does a check that cannot run.

        Args:
            payload: The text a built-in validator reads, or a custom rule's data.
            scope: Agent, LLM or Tool.
            stage: Before or after the guarded step.
            attachments: The files to send; ``None`` says nothing about files.
            tool_args: A tool call's arguments, for rules checking its output.
            component: The guarded tool's name, for the container and the action.
            call_id: The tool call's id, so the container joins its Tool call span.

        Returns:
            The result, with a verdict to save when the check failed.
        """
        raise NotImplementedError

    def act(
        self,
        verdict: Mapping[str, Any],
        data: str | dict[str, Any],
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        component: str | None = None,
        input_payload: str | None = None,
    ) -> str | dict[str, Any] | None:
        """Run the guardrail's action on a saved ``verdict``; never evaluate.

        The action's span goes in the container the check ran in. An action that
        pauses the run is tracked as a review: the tracker is told when it waits
        and when it is decided. Replaying this call after a resume evaluates
        nothing and creates nothing.

        Args:
            verdict: ``Check.verdict`` as the host saved it.
            data: The flagged content the action receives.
            scope: Agent, LLM or Tool.
            stage: Before or after the guarded step.
            component: The guarded tool's name.
            input_payload: For an output check, the input that produced it.

        Returns:
            The content the action changed, or ``None`` when it changed nothing.
        """
        raise NotImplementedError
