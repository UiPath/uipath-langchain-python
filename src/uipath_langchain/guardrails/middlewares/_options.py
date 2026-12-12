"""Options a harness sets on the shared guardrail logic; the defaults are today's."""

from dataclasses import dataclass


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
        evaluation_logger: The logger name of the lines an evaluation writes;
            the shared module's own when ``None``.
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
    evaluation_logger: str | None = None
