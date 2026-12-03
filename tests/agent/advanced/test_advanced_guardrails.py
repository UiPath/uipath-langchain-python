"""``agent.json`` guardrails on an advanced agent, main agent and subagent.

The guardrail service is replaced by a fake that fails any text containing
``FLAG``; everything else runs through a real deep agent graph.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import TypeAdapter
from uipath.agent.models.agent import (
    AgentBuiltInValidatorGuardrail,
    AgentCustomGuardrail,
    AgentGuardrail,
)
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)

from uipath_langchain._utils.durable_interrupt.decorator import SUSPENDS_RUN
from uipath_langchain.agent.advanced import (
    build_advanced_agent_guardrails,
    build_code_interpreter_middleware,
    create_advanced_agent,
)
from uipath_langchain.agent.advanced.guardrails._builder import _convert_action
from uipath_langchain.agent.advanced.guardrails._filter import FilterAction
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
)
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)

_FLAG = "FLAG"


class _Model(GenericFakeChatModel):
    model_name: str = "test-model"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self


def _guardrail(
    name: str,
    scopes: list[str],
    action: dict[str, Any],
    *,
    match_names: list[str] | None = None,
    guardrail_type: str = "builtInValidator",
    validator_type: str = "pii_detection",
    rules: list[dict[str, Any]] | None = None,
) -> AgentGuardrail:
    selector: dict[str, Any] = {"scopes": scopes}
    if match_names is not None:
        selector["matchNames"] = match_names
    # AgentGuardrail is an Annotated union, which mypy rejects as a type here.
    adapter: TypeAdapter[Any] = TypeAdapter(AgentGuardrail)  # type: ignore[arg-type]
    return adapter.validate_python(
        {
            "$guardrailType": guardrail_type,
            "id": f"id-{name}",
            "name": name,
            "description": name,
            "enabledForEvals": True,
            "selector": selector,
            "action": action,
            "validatorType": validator_type,
            "validatorParameters": [
                {"$parameterType": "enum-list", "id": "entities", "value": ["Email"]},
                {
                    "$parameterType": "map-enum",
                    "id": "entityThresholds",
                    "value": {"Email": 0.5},
                },
            ],
            "rules": rules or [],
        }
    )


_BLOCK = {"$actionType": "block", "reason": "PII found"}
_LOG = {"$actionType": "log", "severityLevel": "Warning"}


@pytest.fixture
def evaluated(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, str]]]:
    """Fake guardrail service; records (scope, text) for every evaluation."""
    seen: list[tuple[str, str]] = []

    def fake(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        text = str(input_data)
        scope = enforcement.scope.value if enforcement and enforcement.scope else "?"
        seen.append((scope, text))
        failed = _FLAG in text
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", fake)
    yield seen


def _lookup_tool(calls: list[str]) -> BaseTool:
    def lookup(query: str) -> str:
        calls.append(query)
        return f"result for {query}"

    return StructuredTool.from_function(
        func=lookup, name="lookup", description="Look something up."
    )


def _task(description: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "args": {
                    "description": description,
                    "subagent_type": "general-purpose",
                },
                "id": "t1",
            }
        ],
    )


def _lookup(query: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": query}, "id": "l1"}],
    )


def _run(
    guardrails: list[AgentGuardrail],
    script: list[AIMessage],
    tool: BaseTool,
    user: str = "hi",
) -> dict[str, Any]:
    converted = build_advanced_agent_guardrails(guardrails, [tool])
    model = _Model(messages=iter([*script, *[AIMessage(content="done")] * 10]))
    graph = create_advanced_agent(
        model=model,
        tools=[tool],
        middleware=converted.main,
        subagent_middleware=converted.subagents,
    )
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": user}]}))


# --- Conversion ---


def test_subagents_get_llm_and_tool_scope_only() -> None:
    converted = build_advanced_agent_guardrails(
        [
            _guardrail("agent only", ["Agent"], _LOG),
            _guardrail("llm", ["Llm"], _LOG),
            _guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"]),
        ]
    )

    main = sorted(m.name for m in converted.main)
    subagents = sorted(m.name for m in converted.subagents)
    assert len(main) == 4  # before_agent, after_agent, model hook, tool hook
    assert all(not n.startswith("agent_only") for n in subagents)
    assert len(subagents) == 2


def test_duplicate_names_get_distinct_hooks() -> None:
    converted = build_advanced_agent_guardrails(
        [_guardrail("same", ["Llm"], _LOG), _guardrail("same", ["Llm"], _BLOCK)]
    )

    names = [m.name for m in converted.main]
    assert len(names) == len(set(names)) == 2


def _filter(*fields: tuple[str, str]) -> dict[str, Any]:
    return {
        "$actionType": "filter",
        "fields": [{"path": path, "source": source} for path, source in fields],
    }


def test_filter_converts_to_the_filter_action() -> None:
    guardrail = _guardrail(
        "filter", ["Tool"], _filter(("note", "input")), match_names=["notes"]
    )
    assert isinstance(guardrail, AgentBuiltInValidatorGuardrail)

    action = _convert_action(guardrail)

    assert isinstance(action, FilterAction)
    assert [(f.path, f.source.value) for f in action.fields] == [("note", "input")]


def _notes_tool(received: list[dict[str, Any]], result: str = "saved") -> BaseTool:
    def notes(query: str, note: str = "") -> str:
        received.append({"query": query, "note": note})
        return result

    return StructuredTool.from_function(
        func=notes, name="notes", description="Save a note."
    )


def _notes(query: str, note: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "notes", "args": {"query": query, "note": note}, "id": "n1"}
        ],
    )


def test_filter_removes_input_fields_before_the_tool_runs(
    evaluated: list[tuple[str, str]],
) -> None:
    received: list[dict[str, Any]] = []
    _run(
        [
            _guardrail(
                "filter", ["Tool"], _filter(("note", "input")), match_names=["notes"]
            )
        ],
        [_notes("weather", f"mail {_FLAG}")],
        _notes_tool(received),
    )

    assert received == [{"query": "weather", "note": ""}]


def test_filter_removes_output_fields_after_the_tool_runs(
    evaluated: list[tuple[str, str]],
) -> None:
    received: list[dict[str, Any]] = []
    result = _run(
        [
            _guardrail(
                "filter",
                ["Tool"],
                _filter(("note", "input"), ("secret", "output")),
                match_names=["notes"],
            )
        ],
        [_notes("weather", "clean")],
        _notes_tool(received, result=json.dumps({"answer": "sunny", "secret": _FLAG})),
    )

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert json.loads(str(tool_message.content)) == {"answer": "sunny"}
    # Before the tool ran, only the input fields applied, and nothing was flagged.
    assert received == [{"query": "weather", "note": "clean"}]


def test_filter_on_a_scope_other_than_tool_ends_the_run(
    evaluated: list[tuple[str, str]],
) -> None:
    with pytest.raises(AgentRuntimeError) as raised:
        _run(
            [_guardrail("filter", ["Llm"], _filter(("note", "input")))],
            [],
            _lookup_tool([]),
            user=f"mail {_FLAG}",
        )

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )


def test_evals_drop_guardrails_disabled_for_evals() -> None:
    guardrail = _guardrail("llm", ["Llm"], _LOG)
    assert isinstance(guardrail, AgentBuiltInValidatorGuardrail)
    guardrail.enabled_for_evals = False

    assert build_advanced_agent_guardrails([guardrail], for_evals=True).main == []
    assert build_advanced_agent_guardrails([guardrail]).main != []


# --- Enforcement ---


def test_clean_run_checks_main_and_subagent(evaluated: list[tuple[str, str]]) -> None:
    calls: list[str] = []
    result = _run(
        [
            _guardrail("agent", ["Agent"], _BLOCK),
            _guardrail("llm", ["Llm"], _LOG),
            _guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"]),
        ],
        [_task("brief for the subagent"), _lookup("weather")],
        _lookup_tool(calls),
    )

    assert result["messages"][-1].content == "done"
    assert calls == ["weather"]
    scopes = {scope for scope, _ in evaluated}
    assert scopes == {"Agent", "Llm", "Tool"}
    # The subagent's own model call sees the brief as its input.
    assert any(s == "Llm" and "brief for the subagent" in t for s, t in evaluated)


def test_agent_pre_block_stops_before_the_model(
    evaluated: list[tuple[str, str]],
) -> None:
    with pytest.raises(AgentRuntimeError) as exc:
        _run(
            [_guardrail("agent", ["Agent"], _BLOCK)],
            [],
            _lookup_tool([]),
            user=f"my email is {_FLAG}",
        )

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert [s for s, _ in evaluated] == ["Agent"]


def test_tool_block_inside_subagent_ends_the_run(
    evaluated: list[tuple[str, str]],
) -> None:
    calls: list[str] = []
    with pytest.raises(AgentRuntimeError) as exc:
        _run(
            [_guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"])],
            [_task("look it up"), _lookup(f"mail {_FLAG}")],
            _lookup_tool(calls),
        )

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert calls == []


# --- Other guardrail types ---


def _word_rule(source: str, path: str, value: str) -> dict[str, Any]:
    return {
        "$ruleType": "word",
        "fieldSelector": {
            "$selectorType": "specific",
            "fields": [{"path": path, "source": source}],
        },
        "operator": "contains",
        "value": value,
    }


@pytest.mark.parametrize(
    ("validator_type", "stage"),
    [
        ("prompt_injection", "pre"),
        ("user_prompt_attacks", "pre"),
        ("intellectual_property", "post"),
        ("harmful_content", "pre_and_post"),
        ("llm_as_judge", "pre_and_post"),
    ],
)
def test_validator_runs_at_the_standard_stages(validator_type: str, stage: str) -> None:
    converted = build_advanced_agent_guardrails(
        [_guardrail("g", ["Llm"], _LOG, validator_type=validator_type)]
    )

    assert [m.name for m in converted.main] == [f"g_0_{stage}_wrap_model_call"]
    assert [m.name for m in converted.subagents] == [f"g_0_{stage}_wrap_model_call"]


def test_intellectual_property_checks_only_the_agent_output() -> None:
    converted = build_advanced_agent_guardrails(
        [_guardrail("ip", ["Agent"], _LOG, validator_type="intellectual_property")]
    )

    assert [m.name for m in converted.main] == ["ip_0_after_agent"]


def test_custom_guardrail_runs_on_tools_only() -> None:
    converted = build_advanced_agent_guardrails(
        [
            _guardrail(
                "rule",
                ["Tool"],
                _BLOCK,
                match_names=["lookup"],
                guardrail_type="custom",
                rules=[_word_rule("input", "query", _FLAG)],
            )
        ],
        [_lookup_tool([])],
    )

    assert [m.name for m in converted.main] == ["rule_0_wrap_tool_call"]
    assert [m.name for m in converted.subagents] == ["rule_0_wrap_tool_call"]


@pytest.mark.parametrize("scope", ["Llm", "Agent"])
def test_custom_guardrail_with_another_scope_fails_startup(scope: str) -> None:
    """As on the standard path: custom rules are Tool scope only."""
    with pytest.raises(AgentStartupError) as raised:
        build_advanced_agent_guardrails(
            [
                _guardrail(
                    "rule",
                    ["Tool", scope],
                    _BLOCK,
                    match_names=["lookup"],
                    guardrail_type="custom",
                    rules=[_word_rule("input", "query", _FLAG)],
                )
            ],
            [_lookup_tool([])],
        )
    assert raised.value.error_info.code.endswith("INVALID_GUARDRAIL_CONFIG")


def test_an_invalid_guardrail_left_out_of_evals_does_not_fail_an_evaluation() -> None:
    guardrail = _guardrail(
        "rule",
        ["Tool", "Llm"],
        _BLOCK,
        match_names=["lookup"],
        guardrail_type="custom",
        rules=[_word_rule("input", "query", _FLAG)],
    )
    assert isinstance(guardrail, AgentCustomGuardrail)
    guardrail.enabled_for_evals = False

    converted = build_advanced_agent_guardrails(
        [guardrail], [_lookup_tool([])], for_evals=True
    )

    assert converted.main == []


def test_custom_input_rule_blocks_the_subagent_tool_call() -> None:
    calls: list[str] = []
    with pytest.raises(AgentRuntimeError) as exc:
        _run(
            [
                _guardrail(
                    "rule",
                    ["Tool"],
                    _BLOCK,
                    match_names=["lookup"],
                    guardrail_type="custom",
                    rules=[_word_rule("input", "query", _FLAG)],
                )
            ],
            [_task("look it up"), _lookup(f"x {_FLAG}")],
            _lookup_tool(calls),
        )

    assert exc.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert calls == []


def test_custom_output_rule_blocks_after_the_tool_ran() -> None:
    calls: list[str] = []
    with pytest.raises(AgentRuntimeError):
        _run(
            [
                _guardrail(
                    "rule",
                    ["Tool"],
                    _BLOCK,
                    match_names=["lookup"],
                    guardrail_type="custom",
                    rules=[_word_rule("output", "output", "result for")],
                )
            ],
            [_task("look it up"), _lookup("weather")],
            _lookup_tool(calls),
        )

    assert calls == ["weather"]


def test_custom_rule_that_does_not_match_lets_the_run_finish() -> None:
    calls: list[str] = []
    result = _run(
        [
            _guardrail(
                "rule",
                ["Tool"],
                _BLOCK,
                match_names=["lookup"],
                guardrail_type="custom",
                rules=[_word_rule("input", "query", _FLAG)],
            )
        ],
        [_task("look it up"), _lookup("weather")],
        _lookup_tool(calls),
    )

    assert calls == ["weather"]
    assert result["messages"][-1].content == "done"


# --- Prompt injection: untrusted input only ---


def _pi(action: dict[str, Any] = _BLOCK) -> AgentGuardrail:
    return _guardrail("pi", ["Llm"], action, validator_type="prompt_injection")


def test_prompt_injection_checks_the_user_message_once(
    evaluated: list[tuple[str, str]],
) -> None:
    _run([_pi()], [_lookup("a"), _lookup("b")], _lookup_tool([]), user="hello")

    assert [t for _, t in evaluated].count("hello") == 1


# --- Payloads ---


# --- Code sandbox (eval) ---


def _eval(code: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": "eval", "args": {"code": code}, "id": "e1"}]
    )


def _run_eval(
    guardrails: list[AgentGuardrail],
    script: list[AIMessage],
    tools: list[BaseTool],
    tmp_path: Path,
) -> dict[str, Any]:
    """Build as uipath-agents does: guarded tools out of eval, task() withheld
    when subagents carry guardrails."""
    converted = build_advanced_agent_guardrails(guardrails, tools)
    sandbox = build_code_interpreter_middleware(
        tools,
        exclude_from_ptc=converted.guarded_tools,
        allow_subagent_dispatch=not converted.subagents,
    )
    model = _Model(messages=iter([*script, *[AIMessage(content="done")] * 10]))
    graph = create_advanced_agent(
        model=model,
        tools=tools,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        middleware=[*converted.main, *sandbox],
        subagent_middleware=converted.subagents,
    )
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))


def _eval_output(result: dict[str, Any]) -> str:
    return " ".join(
        str(m.content) for m in result["messages"] if getattr(m, "name", "") == "eval"
    )


def test_converter_reports_guarded_tools() -> None:
    converted = build_advanced_agent_guardrails(
        [_guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"])],
        [_lookup_tool([])],
    )

    assert converted.guarded_tools == frozenset({"lookup"})


def test_guarded_tool_cannot_be_called_from_eval(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    result = _run_eval(
        [_guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"])],
        [_eval(f'await tools.lookup({{ query: "mail {_FLAG}" }})')],
        [_lookup_tool(calls)],
        tmp_path,
    )

    assert calls == []  # it never ran without its guardrail
    assert "not a function" in _eval_output(result)  # not bridged into the sandbox


def test_unguarded_tool_still_works_from_eval(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    result = _run_eval(
        [_guardrail("llm", ["Llm"], _LOG)],
        [_eval('await tools.lookup({ query: "weather" })')],
        [_lookup_tool(calls)],
        tmp_path,
    )

    assert calls == ["weather"]
    assert "result for weather" in _eval_output(result)


def test_task_is_withheld_from_eval_when_subagents_carry_guardrails(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    """A subagent's Block would come back to the model as an eval error, and an
    escalation would replay the eval: no task() in the sandbox."""
    result = _run_eval(
        [_guardrail("tool", ["Tool"], _BLOCK, match_names=["lookup"])],
        [_eval("typeof task")],
        [_lookup_tool([])],
        tmp_path,
    )

    assert "undefined" in _eval_output(result)


def test_task_stays_in_eval_without_subagent_guardrails(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    result = _run_eval(
        [_guardrail("agent", ["Agent"], _LOG)],  # main agent only
        [_eval("typeof task")],
        [_lookup_tool([])],
        tmp_path,
    )

    assert "function" in _eval_output(result)


def test_a_guarded_tool_that_suspends_still_withholds_task_from_eval(
    tmp_path: Path,
) -> None:
    """Leaving a guarded tool out of the sandbox must not hide that subagents
    inherit it: one that suspends the run makes task() unsafe in eval."""
    approve = StructuredTool.from_function(
        func=lambda query: "ok", name="approve", description="Needs approval."
    )
    approve.metadata = {SUSPENDS_RUN: True}
    sandbox = build_code_interpreter_middleware(
        [approve, _lookup_tool([])], exclude_from_ptc={"approve"}
    )
    model = _Model(messages=iter([_eval("typeof task"), AIMessage(content="done")]))
    graph = create_advanced_agent(
        model=model,
        tools=[approve, _lookup_tool([])],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        middleware=sandbox,
    )

    result = asyncio.run(
        graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})
    )

    assert "undefined" in _eval_output(result)
