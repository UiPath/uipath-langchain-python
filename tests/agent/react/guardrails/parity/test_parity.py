"""Every scenario observes the same run on the legacy and the middleware path."""

import pytest

from ._harness import Scenario, observation_diff, run_scenario
from ._scenarios import SCENARIOS
from .conftest import GuardrailPath, middleware_path_pending, missing_piece


def _on_both_paths(scenario: Scenario) -> object:
    missing = missing_piece(scenario.guardrails)
    marks = [] if missing is None else [middleware_path_pending(missing)]
    return pytest.param(scenario, id=str(scenario), marks=marks)


@pytest.mark.parametrize("scenario", [_on_both_paths(s) for s in SCENARIOS])
async def test_both_paths_observe_the_same_run(scenario: Scenario) -> None:
    legacy = await run_scenario("legacy", scenario)
    middleware = await run_scenario("middleware", scenario)

    assert legacy == middleware, observation_diff(legacy, middleware)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=str)
async def test_two_legacy_runs_observe_the_same_run(scenario: Scenario) -> None:
    """The observation holds nothing that differs between runs of one path."""
    first = await run_scenario("legacy", scenario)
    second = await run_scenario("legacy", scenario)

    assert first == second, observation_diff(first, second)


async def test_each_path_runs_a_guarded_agent(guardrail_path: GuardrailPath) -> None:
    observation = await run_scenario(guardrail_path, SCENARIOS[0])

    assert observation.error is None
    assert observation.output == {"answer": "Done."}
