"""A fork's task message is marked with where the parent's description starts."""

from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from uipath_langchain.agent.advanced import fork_task_middleware
from uipath_langchain.agent.advanced.agent import _fork_task_marker
from uipath_langchain.agent.advanced.fork_task_middleware import ForkTaskMiddleware
from uipath_langchain.agent.messages.guardrail_payloads import FORK_TASK_START

_RUNTIME = cast(Any, None)
_FORK_TASK_PREAMBLE = cast(str, fork_task_middleware.FORK_TASK_PREAMBLE)


def test_deepagents_still_has_the_preamble_it_reads() -> None:
    """A deepagents upgrade that renames it turns the marking off: fix it here."""
    assert isinstance(fork_task_middleware.FORK_TASK_PREAMBLE, str)


def _state(task: str) -> Any:
    return {
        "messages": [HumanMessage("hi"), HumanMessage(task, id="task")],
    }


def test_marks_the_description_after_the_preamble_and_instructions() -> None:
    prefix = f"{_FORK_TASK_PREAMBLE}Act as a reviewer.\n\n"

    update = ForkTaskMiddleware("Act as a reviewer.").before_agent(
        _state(prefix + "check it"), _RUNTIME
    )

    assert update is not None
    [marked] = update["messages"]
    assert marked.id == "task"
    assert marked.content[marked.additional_kwargs[FORK_TASK_START] :] == "check it"


def test_marks_a_fork_without_instructions_after_the_preamble() -> None:
    update = ForkTaskMiddleware(None).before_agent(
        _state(_FORK_TASK_PREAMBLE + "check it"), _RUNTIME
    )

    assert update is not None
    [marked] = update["messages"]
    assert marked.content[marked.additional_kwargs[FORK_TASK_START] :] == "check it"


def test_only_a_fork_gets_the_marker() -> None:
    spec: Any = {"name": "r", "description": "r", "system_prompt": "Review."}

    assert _fork_task_marker(spec) == []
    [marker] = _fork_task_marker(cast(Any, {**spec, "mode": "fork"}))
    assert isinstance(marker, ForkTaskMiddleware)


def test_leaves_a_task_message_it_does_not_recognise() -> None:
    state = _state("someone else's task")

    assert (
        ForkTaskMiddleware("Act as a reviewer.").before_agent(state, _RUNTIME) is None
    )


def test_leaves_a_fork_resumed_after_its_first_answer() -> None:
    state = _state(_FORK_TASK_PREAMBLE + "check it")
    state["messages"].append(AIMessage("done"))

    assert ForkTaskMiddleware(None).before_agent(state, _RUNTIME) is None


def test_marks_nothing_without_deepagents_preamble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state(_FORK_TASK_PREAMBLE + "check it")
    monkeypatch.setattr(fork_task_middleware, "FORK_TASK_PREAMBLE", None)

    assert ForkTaskMiddleware(None).before_agent(state, _RUNTIME) is None
