"""Hold the low-code guard subgraphs to the runs the removed legacy path observed.

The goldens under ``goldens/`` were recorded on the legacy guard subgraphs, before
their removal, by running each scenario of this package on them. A test runs its
scenario on the guard subgraphs of ``agent/react/guardrails/_host`` and asserts
that it observes the recorded run.

A golden holds the observation as JSON (``json.dumps(asdict(...), default=str)``):
tuples become lists and objects JSON cannot hold become their ``str()``, so a
golden cannot tell a tuple from a list, nor two objects with the same text.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import AgentGuardrail

from uipath_langchain.agent.react.guardrails._builder import (
    build_react_agent_guardrails,
)

GOLDENS = Path(__file__).parent / "goldens"


def guardrails_for(
    guardrails: Sequence[AgentGuardrail],
    tools: Sequence[BaseTool],
    *,
    for_evals: bool = False,
) -> Any:
    """What ``create_agent(guardrails=...)`` takes to run ``guardrails``."""
    return build_react_agent_guardrails(guardrails, tools, for_evals=for_evals)


def load_goldens(module: str) -> dict[str, Any]:
    """The legacy observations recorded for the tests of ``module``, by test."""
    return json.loads((GOLDENS / f"{module}.json").read_text())


@pytest.fixture
def golden(request: pytest.FixtureRequest) -> Callable[[Any], None]:
    """Assert that an observation is the legacy one recorded for the running test."""
    from ._harness import golden_diff, golden_view

    module = request.module.__name__.rsplit(".", 1)[-1]
    key = request.node.name

    def check(observation: Any) -> None:
        observed = golden_view(observation)
        expected = load_goldens(module)[key]
        assert observed == expected, golden_diff(expected, observed)

    return check
