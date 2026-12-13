"""Options a harness sets on the shared guardrail logic; the defaults are today's."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailOptions:
    """Behaviour a harness asks of the shared guardrail logic.

    Every default is what coded and advanced agents get today.

    Attributes:
        termination_mode: Send ``terminationMode`` with an evaluation: fail fast
            for Block and Log, evaluate all otherwise.
        raw_evaluation_errors: Re-raise the guardrail service's or the rule
            engine's own error instead of ``TERMINATION_GUARDRAIL_ERROR``. The
            retry without files then raises the service's own error as well,
            also for a centralized block.
        files_rejection_is_user_error: When the service rejects the files of a
            check that has no text, end the run with the user error "The
            guardrail could not check the files".
        rule_span_shows_rules: On a custom rule's evaluation span, write the
            failure text as ``validationResult``, the rule descriptions as a
            JSON list in ``details`` and the checked data as JSON in ``payload``
            (the input; after the tool, the input and the output).
        rule_span_after_evaluation: Evaluate a custom guardrail's rules first and
            write its evaluation span afterwards, from the evaluation's start
            time, so a rule engine that raises leaves no evaluation span.
        action_span_links_rule_check: Give a custom rule's action span the
            ``guardrailSpanId`` of its evaluation span: the check's result
            carries it as ``span_id``.
        filter_span_reason: Write ``reason`` on a Filter action span. When off,
            the span carries ``excludedFields`` instead.
        formatted_block_error: Write a Block's error on its span as the
            formatted runtime error (``error`` attribute and status), not
            "Guardrail violation: ...". An action that raises, a Block or a
            rejected review, also ends its stage container with that error,
            when this process holds the container open.
        escalate_span_without_review: Record an Escalate action span when the
            action ends without asking a reviewer.
        container_execution_id: Copy ``execution.id`` onto a stage container.
        block_cause: Chain a Block's runtime error to the action's exception.
        evaluation_logger: The logger name of the lines an evaluation writes;
            the shared module's own when ``None``.
        observed: Tell a registered guardrail observer each check and action.
        unevaluated_evidence: Write the evidence of a check that could not
            evaluate as "Guardrail could not be evaluated (<error type>):
            <reason>" instead of the reason alone.
    """

    termination_mode: bool = False
    raw_evaluation_errors: bool = False
    files_rejection_is_user_error: bool = False
    rule_span_shows_rules: bool = False
    rule_span_after_evaluation: bool = False
    action_span_links_rule_check: bool = False
    filter_span_reason: bool = True
    formatted_block_error: bool = False
    escalate_span_without_review: bool = True
    container_execution_id: bool = True
    block_cause: bool = True
    evaluation_logger: str | None = None
    observed: bool = False
    unevaluated_evidence: bool = False
