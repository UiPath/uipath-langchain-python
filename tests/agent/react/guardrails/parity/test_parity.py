"""Every scenario observes the run the legacy path observed."""

from collections.abc import Callable
from typing import Any

import pytest

from ._harness import Scenario, observation_diff, run_scenario
from ._scenarios import SCENARIOS


@pytest.mark.parametrize("scenario", SCENARIOS, ids=str)
async def test_the_run_is_the_legacy_one(
    scenario: Scenario, golden: Callable[[Any], None]
) -> None:
    golden(await run_scenario(scenario))


@pytest.mark.parametrize("scenario", SCENARIOS, ids=str)
async def test_two_runs_observe_the_same_run(scenario: Scenario) -> None:
    """The observation holds nothing that differs between runs."""
    first = await run_scenario(scenario)
    second = await run_scenario(scenario)

    assert first == second, observation_diff(first, second)


async def test_a_guarded_agent_runs() -> None:
    observation = await run_scenario(SCENARIOS[0])

    assert observation.error is None
    assert observation.output == {"answer": "Done."}
