"""Known defects that random jobs run into, by the problem they cause.

A problem matches a known defect only by what it says and the plan it came from;
the comparison itself is never loosened.
"""

import json
import re
from collections.abc import Callable
from typing import Any

from ._generate import Plan

_FIELD = re.compile(r"^--- (\w+)$", re.MULTILINE)
_SIDE = re.compile(r"^(left|right):\s+(.*)$", re.MULTILINE)


def _filtered_inputs(current: Plan) -> set[str]:
    return {
        f["path"]
        for g in current.guardrails
        if g["action"]["$actionType"] == "filter"
        for f in g["action"]["fields"]
        if f["source"] == "input"
    }


def _only_filtered_args_differ(left: Any, right: Any, filtered: set[str]) -> bool:
    if not isinstance(left, list) or not isinstance(right, list):
        return False
    if len(left) != len(right):
        return False
    for one, other in zip(left, right, strict=True):
        if one == other:
            continue
        if one.get("type") != "ai" or other.get("type") != "ai":
            return False
        if {k: v for k, v in one.items() if k != "tool_calls"} != {
            k: v for k, v in other.items() if k != "tool_calls"
        }:
            return False
        calls, others = one.get("tool_calls", []), other.get("tool_calls", [])
        if len(calls) != len(others):
            return False
        for call, again in zip(calls, others, strict=True):
            if {**call, "args": None} != {**again, "args": None}:
                return False
            small, big = sorted((call["args"], again["args"]), key=len)
            dropped = set(big) - set(small)
            if {k: big[k] for k in small} != small or not dropped <= filtered:
                return False
    return True


def filtered_args_race(current: Plan, problem: str) -> bool:
    """Whether ``problem`` is only the stale or filtered arguments of a failed job.

    The input Filter (``filter_action._filter_tool_input_fields``, shared by both
    paths) writes the filtered arguments into the tool call dict of the model's
    message in place: the very object the parent graph's state holds. When the
    guarded tool then fails, the job ends with the parent's last checkpoint, and
    whether that checkpoint holds the filtered or the original arguments depends
    on whether LangGraph serialised it before or after the mutation (an
    asynchronous write in one process; always the original after a restart).
    """
    filtered = _filtered_inputs(current)
    if not filtered or not problem.startswith(("P2 ", "P4 ")):
        return False
    if set(_FIELD.findall(problem)) != {"messages"}:
        return False
    sides = [json.loads(text) for _, text in _SIDE.findall(problem)]
    return len(sides) % 2 == 0 and all(
        _only_filtered_args_differ(sides[i], sides[i + 1], filtered)
        for i in range(0, len(sides), 2)
    )


def agent_input_edit_not_text(current: Plan, problem: str) -> bool:
    """Whether ``problem`` is a restart failing on a user message that is not text.

    An approved review of an Agent input check writes the reviewer's JSON into the
    user message's content as it parses (``escalate_action.
    _process_agent_escalation_response``, shared by both paths): a number, or an
    object such as the files listing with a key added, is set on the message
    without validation. The run goes on in its process; a process that restarts
    from the checkpoint (after a kill) fails with a ``ValidationError`` for
    ``HumanMessage`` when the message is validated again.
    """
    return problem.startswith(("P2 ", "P4 ")) and (
        "validation errors for HumanMessage" in problem
    )


KNOWN: dict[str, Callable[[Plan, str], bool]] = {
    "filtered_args_race": filtered_args_race,
    "agent_input_edit_not_text": agent_input_edit_not_text,
}
"""Per label: whether a problem of a plan is this defect (see each function)."""


def known_defects(current: Plan, problem: str) -> list[str]:
    """The labels of the known defects ``problem`` is."""
    return [label for label, match in KNOWN.items() if match(current, problem)]
