"""Run one low-code guardrail scenario on both guardrail paths.

``legacy`` builds the guard subgraphs of ``agent/react/guardrails/guardrails_subgraph``;
``middleware`` those of ``agent/react/guardrails/_host``, which run the shared
guardrail logic. A parity test asserts that both paths observe the same run.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import pytest
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import AgentGuardrail

GuardrailPath = Literal["legacy", "middleware"]

_PENDING_ACTIONS = {"filter": "Filter", "escalate": "Escalate"}


def missing_piece(guardrails: Iterable[Mapping[str, Any]]) -> str | None:
    """What the middleware path still lacks to run ``guardrails``, if anything.

    It runs built-in validators with a Block or Log action; an unknown guardrail
    or action is skipped on both paths.
    """
    for guardrail in guardrails:
        if guardrail.get("$guardrailType") == "custom":
            return "custom rules"
        action = guardrail.get("action") or {}
        pending = _PENDING_ACTIONS.get(str(action.get("$actionType", "")).lower())
        if pending is not None:
            return pending
    return None


def middleware_path_pending(missing: str) -> pytest.MarkDecorator:
    """Marks a test that needs ``missing`` on the middleware path, until it exists."""
    return pytest.mark.xfail(
        reason=f"the middleware guardrail path has no {missing} yet",
        raises=NotImplementedError,
        strict=True,
    )


@pytest.fixture(params=["legacy", "middleware"])
def guardrail_path(request: pytest.FixtureRequest) -> GuardrailPath:
    """The guardrail path a test runs on."""
    return request.param


def guardrails_for(
    path: GuardrailPath,
    guardrails: Sequence[AgentGuardrail],
    tools: Sequence[BaseTool],
    *,
    for_evals: bool = False,
) -> Any:
    """What ``create_agent(guardrails=...)`` takes to run ``guardrails`` on ``path``."""
    if path == "legacy":
        from uipath_langchain.agent.guardrails import build_guardrails_with_actions

        built = build_guardrails_with_actions(guardrails, list(tools))
        return [
            (guardrail, action)
            for guardrail, action in built
            if not for_evals or guardrail.enabled_for_evals
        ]
    from uipath_langchain.agent.react.guardrails._builder import (
        build_react_agent_guardrails,
    )

    return build_react_agent_guardrails(guardrails, tools, for_evals=for_evals)
