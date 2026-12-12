"""The low-code Filter action on the guard nodes."""

from uipath.agent.models.agent import AgentGuardrailFilterAction

from ._actions import LowCodeAction


def filter_action(
    guardrail_name: str, action: AgentGuardrailFilterAction
) -> LowCodeAction:
    """The low-code Filter action of an ``agent.json`` guardrail.

    It removes the configured fields and writes the edit back with the old
    low-code functions, so later turns see the filtered content.

    Args:
        guardrail_name: The guardrail's name.
        action: The ``agent.json`` Filter action.

    Returns:
        The action the guard nodes run on a violation.

    Raises:
        NotImplementedError: Not built yet.
    """
    raise NotImplementedError(
        "AL-776: the low-code Filter action on the shared guardrail logic is not "
        "built yet (work package L4)."
    )
