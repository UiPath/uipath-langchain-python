"""The note closing an exchange a guardrail ended but that is kept.

Built from fixed words, the tool's name, and the allow-listed detail only.
"""

from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.exceptions.guardrail_block import GuardrailBlock

STOPPED_TOOL_CALL = "Stopped before it finished."
UNCHECKED_RESULT = "Ran, but its result could not be checked."


def closing_note(block: GuardrailBlock | None, unchecked: bool) -> str:
    """The note for ``block``; without one, only that a guardrail ended the run."""
    if block is None or block.policy:
        if unchecked:
            return "Request blocked: a guardrail could not be checked"
        if block is None:
            return "Request blocked by a guardrail"
        return "LLM call blocked by a guardrail"

    if block.scope == GuardrailScope.TOOL:
        subject = block.display_name or "Tool"
        # Some tools have only their sanitized name to show.
        if block.component and subject in (block.component, "Tool"):
            subject = block.component.replace("_", " ")
    elif block.scope == GuardrailScope.LLM:
        subject = "LLM call"
    else:
        subject = "Response" if block.output else "Request"
    guardrail = "an output guardrail" if block.output else "an input guardrail"

    if block.unchecked:
        return f"{subject} blocked: {guardrail} could not be checked"
    note = f"{subject} blocked by {guardrail}"
    return f"{note}: {block.detail}" if block.detail else note


def replaces_last_tool_results(block: GuardrailBlock | None) -> bool:
    """Whether the block may be about what the last tool step returned.

    The model reads those results together, so none can be singled out.
    """
    if block is None:
        return False
    return block.policy or (block.scope == GuardrailScope.LLM and not block.output)
