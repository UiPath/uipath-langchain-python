"""Run one low-code guardrail scenario on both guardrail paths.

``legacy`` builds the guard subgraphs of ``agent/react/guardrails/guardrails_subgraph``;
``middleware`` those of ``agent/react/guardrails/_host``, which run the shared
guardrail logic. A parity test asserts that both paths observe the same run.
"""

from collections.abc import Sequence
from typing import Any, Literal

import pytest
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import AgentGuardrail

GuardrailPath = Literal["legacy", "middleware"]

MIDDLEWARE_PATH_READY = False
"""Set to True once ``build_react_agent_guardrails`` and the ``_host`` guards exist."""

middleware_path_pending = pytest.mark.xfail(
    not MIDDLEWARE_PATH_READY,
    reason="the middleware guardrail path is not built yet",
    raises=NotImplementedError,
    strict=True,
)
"""Marks a test that runs the middleware path, until that path exists."""


@pytest.fixture(params=["legacy", "middleware"])
def guardrail_path(request: pytest.FixtureRequest) -> GuardrailPath:
    """The guardrail path a test runs on."""
    if request.param == "middleware":
        request.applymarker(middleware_path_pending)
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
