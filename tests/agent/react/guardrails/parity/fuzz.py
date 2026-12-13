"""Run many random low-code guardrail jobs on both paths and report what fails.

Usage, from the repository root::

    uv run --no-sync python -m tests.agent.react.guardrails.parity.fuzz \\
        --seeds 0:3000 [--properties p1,p5] [--heavy] [--jobs 8] [--shrink] \\
        [--show 17]

``--seeds`` takes ``start:stop`` ranges and single seeds, comma separated.
``--properties`` picks among p1 (parity), p2 (parity across suspends, with the
fail-closed checks of P3 on every reviewed step), p3 (a review resumed on the
other path), p4 (replay after a kill) and p5 (determinism); all by default.
``--heavy`` draws heavy jobs: more turns, guardrails, violations and waiting tools.
``--shrink`` shrinks every failing seed to the smallest plan that still fails.
``--show`` prints the plan of one seed and every problem it shows.
"""

import argparse
import asyncio
import logging
import multiprocessing
import ssl
import time
import traceback
import warnings
from collections import Counter
from collections.abc import Callable, Coroutine
from typing import Any

from uipath.platform.common import _http_config

from ._generate import Plan, describe, plan, shrink
from ._known import known_defects
from ._properties import (
    p1_parity,
    p2_suspends,
    p3_cross_path,
    p4_replay,
    p5_determinism,
)

PROPERTIES: dict[str, Callable[[Plan], Coroutine[Any, Any, list[str]]]] = {
    "p1": p1_parity,
    "p2": p2_suspends,
    "p3": p3_cross_path,
    "p4": p4_replay,
    "p5": p5_determinism,
}


def parse_seeds(text: str) -> list[int]:
    """Seeds from ``start:stop`` ranges and single seeds, comma separated."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            start, stop = part.split(":", 1)
            seeds.extend(range(int(start), int(stop)))
        else:
            seeds.append(int(part))
    return seeds


_SSL_CONTEXT: ssl.SSLContext | None = None


def _quiet() -> None:
    global _SSL_CONTEXT
    logging.getLogger().addHandler(logging.NullHandler())
    warnings.filterwarnings("ignore")
    if _SSL_CONTEXT is None:
        _SSL_CONTEXT = ssl.create_default_context()
        context = _SSL_CONTEXT
        _http_config.create_ssl_context = lambda cafile: context


def problems_of(name: str, current: Plan) -> list[str]:
    """What property ``name`` finds wrong with ``current``, known defects aside."""
    found = asyncio.run(PROPERTIES[name](current))
    return [p for p in found if not known_defects(current, p)]


def _run(arguments: tuple[int, list[str], bool, bool]) -> dict[str, Any]:
    seed, names, do_shrink, heavy = arguments
    _quiet()
    started = time.monotonic()
    outcome: dict[str, Any] = {"seed": seed, "failed": {}, "known": Counter()}
    current = plan(seed, heavy)
    for name in names:
        try:
            found = asyncio.run(PROPERTIES[name](current))
        except Exception:
            outcome["failed"][name] = {"crash": traceback.format_exc()}
            continue
        kept = []
        for problem in found:
            labels = known_defects(current, problem)
            if labels:
                outcome["known"].update(labels)
            else:
                kept.append(problem)
        if not kept:
            continue
        failure: dict[str, Any] = {"plan": describe(current), "problems": kept}
        if do_shrink:

            def fails(candidate: Plan, _name: str = name) -> bool:
                try:
                    return bool(problems_of(_name, candidate))
                except Exception:
                    return False

            small = shrink(current, fails)
            failure["small"] = describe(small)
            failure["small_problems"] = problems_of(name, small)
        outcome["failed"][name] = failure
    outcome["seconds"] = time.monotonic() - started
    return outcome


def _first_line(problem: str) -> str:
    return problem.splitlines()[0][:120]


def main() -> None:
    """Run the seeds and print a summary, then every failing seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0:100")
    parser.add_argument("--properties", default=",".join(PROPERTIES))
    parser.add_argument(
        "--jobs", type=int, default=max(1, multiprocessing.cpu_count() - 2)
    )
    parser.add_argument("--shrink", action="store_true")
    parser.add_argument("--heavy", action="store_true")
    parser.add_argument("--show", type=int)
    arguments = parser.parse_args()
    names = [n.strip() for n in arguments.properties.split(",") if n.strip()]
    if arguments.show is not None:
        outcome = _run((arguments.show, names, False, arguments.heavy))
        print(describe(plan(arguments.show, arguments.heavy)))
        print("known:", dict(outcome["known"]))
        for name, failure in outcome["failed"].items():
            print(f"### {name}")
            print(failure.get("crash") or "\n".join(failure["problems"]))
        return
    seeds = parse_seeds(arguments.seeds)
    started = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(arguments.jobs) as pool:
        outcomes = pool.map(
            _run, [(s, names, arguments.shrink, arguments.heavy) for s in seeds], 1
        )
    elapsed = time.monotonic() - started
    print(
        f"{len(seeds)} {'heavy ' if arguments.heavy else ''}seeds, {names}, "
        f"{elapsed:.0f} s on {arguments.jobs} workers"
    )
    known: Counter[str] = Counter()
    for o in outcomes:
        known.update(o["known"])
    print("known defects seen:", dict(known))
    for name in names:
        failing = [o for o in outcomes if name in o["failed"]]
        print(
            f"{name}: {len(failing)} of {len(seeds)} failing "
            f"({100 * len(failing) / max(1, len(seeds)):.2f} %)"
        )
        groups: Counter[str] = Counter()
        for o in failing:
            failure = o["failed"][name]
            first = (
                "crash" if "crash" in failure else _first_line(failure["problems"][0])
            )
            groups[first] += 1
        for first, count in groups.most_common(12):
            print(f"   {count:5d}  {first}")
    for o in outcomes:
        for name, failure in o["failed"].items():
            print(f"\n######## seed {o['seed']} {name}")
            if "crash" in failure:
                print(failure["crash"])
                continue
            print(failure["plan"])
            print("\n".join(failure["problems"])[:6000])
            if "small" in failure:
                print(f"--- shrunk\n{failure['small']}")
                print("\n".join(failure["small_problems"])[:6000])


if __name__ == "__main__":
    main()
