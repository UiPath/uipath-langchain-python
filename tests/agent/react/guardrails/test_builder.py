"""``build_react_agent_guardrails`` converts as ``build_guardrails_with_actions`` does."""

import logging

import pytest
from uipath.platform.guardrails import GuardrailScope
from uipath.platform.guardrails.decorators import LoggingSeverityLevel

from uipath_langchain.agent.advanced.guardrails._filter import FilterAction
from uipath_langchain.agent.exceptions import AgentStartupError
from uipath_langchain.agent.react.guardrails._actions import (
    LowCodeBlockAction,
    LowCodeLogAction,
)
from uipath_langchain.agent.react.guardrails._builder import (
    LOW_CODE_OPTIONS,
    build_react_agent_guardrails,
)
from uipath_langchain.agent.react.guardrails._filter import LowCodeFilterAction
from uipath_langchain.guardrails.middlewares._enforcement import action_type
from uipath_langchain.guardrails.middlewares._stages import HostedGuardrail

from ._fixtures import (
    LOOKUP,
    block,
    custom,
    escalate,
    filter_fields,
    log,
    parsed,
    tools,
    validator,
)


def test_a_block_action_becomes_the_low_code_block() -> None:
    built = build_react_agent_guardrails(
        parsed(validator("PII", ["Agent", "Llm"], block("No PII."))), tools()
    )

    (react,) = built.guardrails
    assert isinstance(react.action, LowCodeBlockAction)
    assert react.action.title == "Guardrail violation"
    assert react.action.configured_reason == "No PII."
    assert react.guardrail.name == "PII"
    hosted = react.stages.guardrail
    assert isinstance(hosted, HostedGuardrail)
    assert hosted.action is react.action
    assert hosted.options == LOW_CODE_OPTIONS
    assert hosted.scopes == [GuardrailScope.AGENT, GuardrailScope.LLM]


def test_a_log_action_becomes_the_low_code_log() -> None:
    built = build_react_agent_guardrails(
        parsed(validator("PII", ["Llm"], log("Error", message="Seen."))), tools()
    )

    (react,) = built.guardrails
    assert isinstance(react.action, LowCodeLogAction)
    assert react.action.severity_level == LoggingSeverityLevel.ERROR
    assert react.action.message == "Seen."


def test_tool_names_are_sanitized_as_the_old_builder_does() -> None:
    built = build_react_agent_guardrails(
        parsed(validator("PII", ["Tool"], log(), tools=["lookup customer!"])),
        tools(),
    )

    (react,) = built.guardrails
    assert react.guardrail.selector is not None
    assert react.guardrail.selector.match_names == ["lookup_customer"]
    assert react.stages.guardrail._tool_names == ["lookup_customer"]


def test_guardrails_keep_their_order() -> None:
    built = build_react_agent_guardrails(
        parsed(
            validator("B", ["Agent"], log()),
            validator("A", ["Agent"], block()),
            validator("C", ["Tool"], log(), tools=[LOOKUP]),
        ),
        tools(),
    )

    assert [g.guardrail.name for g in built.guardrails] == ["B", "A", "C"]


def test_an_unknown_guardrail_or_action_is_skipped_silently(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger="uipath_langchain"):
        built = build_react_agent_guardrails(
            parsed(
                {"$guardrailType": "unknown", "raw": {"name": "Future"}},
                validator("Odd", ["Agent"], {"$actionType": "unknown"}),
            ),
            tools(),
        )

    assert built.guardrails == ()
    assert caplog.records == []


def test_no_guardrails_build_none() -> None:
    assert build_react_agent_guardrails(None).guardrails == ()


@pytest.mark.parametrize(
    ("definition", "missing"),
    [(validator("PII", ["Agent"], escalate()), "Escalate")],
    ids=["escalate"],
)
def test_what_is_not_built_yet_says_so(
    definition: dict[str, object], missing: str
) -> None:
    with pytest.raises(NotImplementedError, match=f"AL-776.*{missing}"):
        build_react_agent_guardrails(parsed(definition), tools())


def test_a_guardrail_disabled_for_evals_is_dropped_only_in_an_eval() -> None:
    definitions = (
        validator("Off", ["Agent"], block(), enabled_for_evals=False),
        validator("On", ["Agent"], block()),
    )

    run = build_react_agent_guardrails(parsed(*definitions), tools())
    evaluation = build_react_agent_guardrails(
        parsed(*definitions), tools(), for_evals=True
    )

    assert [g.guardrail.name for g in run.guardrails] == ["Off", "On"]
    assert [g.guardrail.name for g in evaluation.guardrails] == ["On"]


def test_every_guardrail_is_converted_before_the_eval_filter() -> None:
    disabled_custom = custom("Rules", block(), enabled_for_evals=False)

    with pytest.raises(AgentStartupError):
        build_react_agent_guardrails(parsed(disabled_custom), tools(), for_evals=True)


def test_a_filter_action_becomes_the_low_code_filter() -> None:
    built = build_react_agent_guardrails(
        parsed(validator("PII", ["Tool"], filter_fields(), tools=[LOOKUP])), tools()
    )

    (react,) = built.guardrails
    assert isinstance(react.action, LowCodeFilterAction)
    assert isinstance(react.action, FilterAction)
    assert [(f.path, f.source.value) for f in react.action.fields] == [
        ("note", "input")
    ]
    assert action_type(react.action) == "Filter"
