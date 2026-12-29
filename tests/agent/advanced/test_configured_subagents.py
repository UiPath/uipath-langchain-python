"""Configured subagents as deepagents builds them: which subagents exist and what they run with."""

import sys
from collections.abc import Iterator
from typing import Any, cast

import deepagents.middleware.subagents as deepagents_subagents
import pytest
from deepagents.profiles.harness.harness_profiles import _harness_profile_for_model
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from uipath_langchain.agent.advanced import create_advanced_agent
from uipath_langchain.agent.advanced.agent import (
    _harness_profile_key,
    create_advanced_agent_graph,
    create_conversational_advanced_agent_graph,
)
from uipath_langchain.agent.advanced.code_interpreter import (
    subagent_dispatch_is_replay_safe,
)
from uipath_langchain.agent.exceptions import AgentStartupError

_BUDGET_MIDDLEWARE = {"_MaxIterationsMiddleware", "_SubagentIterationsMiddleware"}


class _KeyedModel(GenericFakeChatModel):
    """A fake whose ``model_name`` gives deepagents a harness-profile key."""

    model_name: str = "fake:configured-subagents"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_KeyedModel":
        return self


class _BareNameModel(GenericFakeChatModel):
    """A bare ``model_name``, as UiPath models have; the key needs the provider."""

    model_name: str = "bare-configured-subagents"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_BareNameModel":
        return self


class _UnkeyedModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> "_UnkeyedModel":
        return self


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return query


@pytest.fixture
def built_subagents(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, list[str]]]:
    """Subagent name -> middleware class names, as deepagents builds each one."""
    built: dict[str, list[str]] = {}

    def spy(model: Any, **kwargs: Any) -> Any:
        built[str(kwargs["name"])] = [
            type(m).__name__ for m in kwargs.get("middleware", [])
        ]
        return create_agent(model, **kwargs)

    monkeypatch.setattr(deepagents_subagents, "create_agent", spy)
    yield built


@pytest.fixture
def built_middleware(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[dict[str, list[AgentMiddleware[Any, Any]]]]:
    """Subagent name -> the middleware instances deepagents builds it with."""
    built: dict[str, list[AgentMiddleware[Any, Any]]] = {}

    def spy(model: Any, **kwargs: Any) -> Any:
        built[str(kwargs["name"])] = list(kwargs.get("middleware", []))
        return create_agent(model, **kwargs)

    monkeypatch.setattr(deepagents_subagents, "create_agent", spy)
    yield built


class _Interpreter(AgentMiddleware[Any, Any]):
    """Stands in for the code interpreter: one instance per agent that runs it."""


def _model(cls: type[GenericFakeChatModel] = _KeyedModel) -> GenericFakeChatModel:
    return cls(messages=iter([AIMessage(content="done")]))


def _build(
    subagents: list[dict[str, Any]] | None,
    model: GenericFakeChatModel | None = None,
    tools: list[BaseTool] | None = None,
    middleware: list[AgentMiddleware[Any, Any]] | None = None,
    subagent_middleware: list[AgentMiddleware[Any, Any]] | None = None,
    isolated_subagent_middleware: list[AgentMiddleware[Any, Any]] | None = None,
) -> None:
    create_advanced_agent(
        model or _model(),
        system_prompt="p",
        tools=tools or [lookup],
        subagents=cast(Any, subagents),
        max_iterations=5,
        middleware=middleware or [],
        subagent_middleware=subagent_middleware or [],
        isolated_subagent_middleware=isolated_subagent_middleware or [],
    )


def test_a_configured_list_is_exactly_the_subagents_built(
    built_subagents: dict[str, list[str]],
) -> None:
    _build([{"name": "worker", "description": "works"}])

    assert set(built_subagents) == {"worker"}


def test_no_configured_list_keeps_general_purpose(
    built_subagents: dict[str, list[str]],
) -> None:
    _build(None)

    assert set(built_subagents) == {"general-purpose"}
    assert "_SubagentIterationsMiddleware" in built_subagents["general-purpose"]


def test_a_list_built_earlier_does_not_remove_general_purpose_from_a_later_agent(
    built_subagents: dict[str, list[str]],
) -> None:
    _build([{"name": "worker", "description": "works"}])
    built_subagents.clear()

    _build(None)

    assert set(built_subagents) == {"general-purpose"}


def test_a_bare_model_name_keeps_deepagents_general_purpose_out(
    built_subagents: dict[str, list[str]],
) -> None:
    model = _model(_BareNameModel)

    _build([{"name": "worker", "description": "works"}], model=model)

    assert set(built_subagents) == {"worker"}
    profile = _harness_profile_for_model(cast(Any, model), None)
    assert profile.general_purpose_subagent is not None
    assert profile.general_purpose_subagent.enabled is False


def test_a_list_on_a_model_without_a_profile_key_fails_startup() -> None:
    with pytest.raises(AgentStartupError):
        _build(
            [{"name": "worker", "description": "works"}],
            model=_model(_UnkeyedModel),
        )


def test_a_moved_deepagents_model_helper_means_no_key_not_an_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "deepagents._models", None)

    assert _harness_profile_key(_model()) is None


def test_a_fork_runs_one_iteration_budget(
    built_subagents: dict[str, list[str]],
) -> None:
    _build([{"name": "forked", "description": "forks", "mode": "fork"}])

    budgets = [m for m in built_subagents["forked"] if m in _BUDGET_MIDDLEWARE]
    assert budgets == ["_SubagentIterationsMiddleware"]


@pytest.mark.parametrize(
    ("subagents", "name"),
    [
        ([{"name": "worker", "description": "works"}], "worker"),
        (None, "general-purpose"),
    ],
    ids=["configured", "implicit-general-purpose"],
)
def test_an_isolated_subagent_runs_the_isolated_subagent_middleware(
    built_middleware: dict[str, list[AgentMiddleware[Any, Any]]],
    subagents: list[dict[str, Any]] | None,
    name: str,
) -> None:
    main, sub = _Interpreter(), _Interpreter()

    _build(subagents, middleware=[main], isolated_subagent_middleware=[sub])

    assert sub in built_middleware[name]
    assert main not in built_middleware[name]


def test_a_fork_keeps_the_main_agents_middleware_instead(
    built_middleware: dict[str, list[AgentMiddleware[Any, Any]]],
) -> None:
    main, sub = _Interpreter(), _Interpreter()

    _build(
        [{"name": "forked", "description": "forks", "mode": "fork"}],
        middleware=[main],
        isolated_subagent_middleware=[sub],
    )

    assert main in built_middleware["forked"]
    assert sub not in built_middleware["forked"]


@pytest.mark.parametrize("mode", ["isolated", "fork"])
def test_every_subagent_runs_the_subagent_middleware_forks_included(
    built_middleware: dict[str, list[AgentMiddleware[Any, Any]]],
    mode: str,
) -> None:
    guardrail = _Interpreter()

    _build(
        [{"name": "worker", "description": "works", "mode": mode}],
        subagent_middleware=[guardrail],
    )

    assert guardrail in built_middleware["worker"]


class _Input(BaseModel):
    task: str


class _Output(BaseModel):
    answer: str


@pytest.mark.parametrize(
    "conversational", [False, True], ids=["autonomous", "conversational"]
)
def test_both_graphs_hand_the_isolated_subagent_middleware_on(
    built_middleware: dict[str, list[AgentMiddleware[Any, Any]]],
    conversational: bool,
) -> None:
    sub = _Interpreter()

    if conversational:
        create_conversational_advanced_agent_graph(
            model=_model(),
            tools=[lookup],
            system_prompt="p",
            backend=None,
            isolated_subagent_middleware=[sub],
        )
    else:
        create_advanced_agent_graph(
            model=_model(),
            tools=[lookup],
            system_prompt="p",
            backend=None,
            response_format=None,
            input_schema=_Input,
            output_schema=_Output,
            build_user_message=lambda args: args["task"],
            isolated_subagent_middleware=[sub],
        )

    assert sub in built_middleware["general-purpose"]


def test_eval_offers_no_task_when_no_subagents_are_configured() -> None:
    assert subagent_dispatch_is_replay_safe([], [lookup]) is False


def test_eval_offers_task_for_the_implicit_general_purpose() -> None:
    assert subagent_dispatch_is_replay_safe(None, [lookup]) is True


@pytest.mark.parametrize(("subagents", "has_task"), [(None, True), ([], False)])
def test_the_task_tool_exists_only_when_there_is_a_subagent(
    subagents: list[dict[str, Any]] | None, has_task: bool
) -> None:
    graph = create_advanced_agent(
        _model(),
        system_prompt="p",
        tools=[lookup],
        subagents=cast(Any, subagents),
    )

    tool_node = graph.nodes["tools"].bound
    assert isinstance(tool_node, ToolNode)
    assert ("task" in tool_node.tools_by_name) is has_task
