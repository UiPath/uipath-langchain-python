"""What a chat may say about a guardrail that ended a run."""

from dataclasses import dataclass

from uipath.platform.guardrails import GuardrailScope

_ATTRIBUTE = "guardrail_block"


@dataclass
class GuardrailBlock:
    """Carried on the error that ends the run, apart from its ``detail``.

    Only fixed words and names from allow-lists: a chat shows these.
    """

    scope: GuardrailScope | None = None
    output: bool = False
    component: str | None = None
    """The guarded node, at tool scope."""
    display_name: str | None = None
    detail: str | None = None
    unchecked: bool = False
    """The check could not be done."""
    policy: bool = False
    """The LLM gateway's policy blocked a call; it doesn't say on what."""

    @property
    def from_agent(self) -> bool:
        """Whether the agent, not the user, produced what was blocked: an answer, or
        a tool's input or result."""
        return not self.policy and (self.output or self.scope == GuardrailScope.TOOL)


def set_guardrail_block(error: BaseException, block: GuardrailBlock) -> None:
    """Describe the block on ``error``; what was said first stays."""
    if get_guardrail_block(error) is None:
        setattr(error, _ATTRIBUTE, block)


def get_guardrail_block(error: BaseException) -> GuardrailBlock | None:
    return getattr(error, _ATTRIBUTE, None)
