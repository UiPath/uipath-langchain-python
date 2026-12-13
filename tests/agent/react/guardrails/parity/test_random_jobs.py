"""Random low-code guardrail jobs keep the behaviour the legacy path had, and stay safe.

Each seed draws a job (see ``_generate``): its tools, the model's turns, the
guardrails and their names, the service's verdicts, the reviewers' decisions and
the faults around it. ``_properties`` checks it: P1 the single-process run the
legacy path observed, P2 the same with a new process per step (and P3, a review
that is not an approval never lets the guarded step run, an approved edit lands
once on the reviewed call), P4 replay after a kill, P5 determinism. A problem
that is a known defect (``_known``) marks the seed xfail; anything else fails.

The seeds are ``GUARDRAIL_FUZZ_SEEDS`` for P1 (``0:200`` by default),
``GUARDRAIL_FUZZ_HEAVY_SEEDS`` for P1 on heavy jobs (``0:40``: more turns,
guardrails, violations and waiting tools) and ``GUARDRAIL_FUZZ_JOB_SEEDS`` for P2,
P4 and P5 (``0:30``): ``start:stop`` ranges and single seeds, comma separated.
The legacy observations P1 and P2 compare with were recorded for those default
ranges only; other seeds check the rest of each property. Reproduce one seed::

    GUARDRAIL_FUZZ_SEEDS=1509 GUARDRAIL_FUZZ_JOB_SEEDS=1509 uv run --no-sync \\
        pytest tests/agent/react/guardrails/parity/test_random_jobs.py

or print its plan and every problem with
``python -m tests.agent.react.guardrails.parity.fuzz --show 1509``. A deep run, in
parallel, with failing seeds shrunk::

    uv run --no-sync python -m tests.agent.react.guardrails.parity.fuzz \\
        --seeds 0:5000 --shrink
"""

import os
from collections.abc import Awaitable, Callable

import pytest

from ._generate import Plan, describe, plan
from ._known import known_defects
from ._properties import (
    _goldens,
    p1_parity,
    p2_suspends,
    p4_replay,
    p5_determinism,
)
from .fuzz import parse_seeds

SEEDS = parse_seeds(os.environ.get("GUARDRAIL_FUZZ_SEEDS", "0:200"))
HEAVY_SEEDS = parse_seeds(os.environ.get("GUARDRAIL_FUZZ_HEAVY_SEEDS", "0:40"))
JOB_SEEDS = parse_seeds(os.environ.get("GUARDRAIL_FUZZ_JOB_SEEDS", "0:30"))


async def _check(
    seed: int, prop: Callable[[Plan], Awaitable[list[str]]], heavy: bool = False
) -> None:
    current = plan(seed, heavy)
    found = await prop(current)
    unknown = [p for p in found if not known_defects(current, p)]
    if found and not unknown:
        labels = sorted({k for p in found for k in known_defects(current, p)})
        pytest.xfail(f"known defects: {', '.join(labels)}")
    assert not unknown, f"{describe(current)}\n" + "\n".join(unknown)


@pytest.mark.parametrize("seed", SEEDS)
async def test_p1_a_run_observes_what_the_legacy_path_did(seed: int) -> None:
    await _check(seed, p1_parity)


@pytest.mark.parametrize("seed", HEAVY_SEEDS)
async def test_p1_heavy_jobs(seed: int) -> None:
    await _check(seed, p1_parity, heavy=True)


@pytest.mark.parametrize("seed", JOB_SEEDS)
async def test_p2_a_job_rebuilt_every_step_is_the_legacy_one_and_fails_closed(
    seed: int,
) -> None:
    await _check(seed, p2_suspends)


@pytest.mark.parametrize("seed", JOB_SEEDS)
async def test_p4_a_killed_process_restarts_to_the_same_end(seed: int) -> None:
    await _check(seed, p4_replay)


@pytest.mark.parametrize("seed", JOB_SEEDS[:5])
async def test_p5_a_seed_observes_the_same_run_twice(seed: int) -> None:
    await _check(seed, p5_determinism)


def test_the_legacy_goldens_hold_the_default_seeds() -> None:
    for name, count in (("random_p1", 200), ("random_p1_heavy", 40), ("random_p2", 30)):
        assert sorted(map(int, _goldens(name))) == list(range(count)), name


def test_a_seed_draws_the_same_job_every_time() -> None:
    first, again, other = describe(plan(7)), describe(plan(7)), describe(plan(8))

    assert first == again
    assert first != other
