"""The low-code Escalate action on the guard nodes."""

from uipath.agent.models.agent import AgentGuardrailEscalateAction

from ._actions import LowCodeAction


def escalate_action(
    guardrail_name: str, action: AgentGuardrailEscalateAction
) -> LowCodeAction:
    """The low-code Escalate action of an ``agent.json`` guardrail.

    It creates the Action Center task in one node and waits for the review in
    the next, with the old low-code task content and reviewer-edit rules.

    Args:
        guardrail_name: The guardrail's name.
        action: The ``agent.json`` Escalate action.

    Returns:
        The action the guard nodes run on a violation.

    Raises:
        NotImplementedError: Not built yet.
    """
    raise NotImplementedError(
        "AL-776: the low-code Escalate action on the shared guardrail logic is not "
        "built yet (work package L5)."
    )
