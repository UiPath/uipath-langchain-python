import pytest
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.exceptions.guardrail_block import GuardrailBlock
from uipath_langchain.runtime._block_note import (
    closing_note,
    replaces_last_tool_results,
)

_TOOL = GuardrailScope.TOOL
_LLM = GuardrailScope.LLM
_AGENT = GuardrailScope.AGENT


@pytest.mark.parametrize(
    ("block", "note"),
    [
        (
            GuardrailBlock(scope=_TOOL, component="Send_Email", detail="PII (email)"),
            "Send Email blocked by an input guardrail: PII (email)",
        ),
        (
            GuardrailBlock(
                scope=_TOOL,
                output=True,
                component="send",
                display_name="Send Email",
            ),
            "Send Email blocked by an output guardrail",
        ),
        (
            GuardrailBlock(
                scope=_TOOL,
                component="Send_Email",
                display_name="Send_Email",
            ),
            "Send Email blocked by an input guardrail",
        ),
        (
            GuardrailBlock(scope=_LLM, detail="PII (email)"),
            "LLM call blocked by an input guardrail: PII (email)",
        ),
        (
            GuardrailBlock(scope=_LLM, output=True),
            "LLM call blocked by an output guardrail",
        ),
        (
            GuardrailBlock(scope=_AGENT, output=True, detail="harmful content"),
            "Response blocked by an output guardrail: harmful content",
        ),
        (
            GuardrailBlock(scope=_AGENT),
            "Request blocked by an input guardrail",
        ),
        (GuardrailBlock(policy=True), "LLM call blocked by a guardrail"),
        (
            GuardrailBlock(scope=_TOOL, component="Send_Email", unchecked=True),
            "Send Email blocked: an input guardrail could not be checked",
        ),
        (
            GuardrailBlock(scope=_LLM, unchecked=True),
            "LLM call blocked: an input guardrail could not be checked",
        ),
        (
            GuardrailBlock(scope=_AGENT, output=True, unchecked=True),
            "Response blocked: an output guardrail could not be checked",
        ),
        (None, "Request blocked by a guardrail"),
    ],
)
def test_closing_note(block: GuardrailBlock | None, note: str) -> None:
    assert closing_note(block, unchecked=False) == note


def test_closing_note_of_an_unchecked_run_nothing_describes() -> None:
    assert (
        closing_note(None, unchecked=True)
        == "Request blocked: a guardrail could not be checked"
    )


@pytest.mark.parametrize(
    ("block", "replaces"),
    [
        (GuardrailBlock(scope=_LLM), True),
        (GuardrailBlock(policy=True), True),
        (GuardrailBlock(scope=_LLM, output=True), False),
        (GuardrailBlock(scope=_AGENT, output=True), False),
        (GuardrailBlock(scope=_TOOL), False),
        (None, False),
    ],
)
def test_replaces_last_tool_results(
    block: GuardrailBlock | None, replaces: bool
) -> None:
    assert replaces_last_tool_results(block) is replaces
