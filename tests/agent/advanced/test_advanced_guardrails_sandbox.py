"""Tool-scope guardrails on tools called from the code interpreter's ``eval``.

The guardrail service is replaced by a fake that fails any text containing
``FLAG``; the agent, the sandbox and its tool bridge are real.
"""

import asyncio
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest
from deepagents.backends import FilesystemBackend
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, TypeAdapter
from uipath.agent.models.agent import (
    AgentGuardrail,
    AgentToolStaticArgumentProperties,
)
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)

from uipath_langchain.agent.advanced import (
    StaticArgsMiddleware,
    build_advanced_agent_guardrails,
    build_code_interpreter_middleware,
    build_static_args_middleware,
    create_advanced_agent,
)
from uipath_langchain.agent.advanced.guardrails._sandbox import (
    _SCOPE_KEY,
    _chain,
    _EvalScope,
    _GuardedSandboxTool,
    _LatchedSandboxTool,
    _tool_hooks,
    guarded_sandbox_tool,
    latched_sandbox_tool,
)
from uipath_langchain.agent.advanced.job_attachments_middleware import (
    JOB_ATTACHMENTS_STATE_KEY,
)
from uipath_langchain.agent.advanced.static_args import check_static_args_order
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
)
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)

from ..attachments.fake_orchestrator import patch_orchestrator
from .test_advanced_guardrails import (
    _CV_ID,
    _HELD_CV,
    _guardrail,
    _record_files_sent,
)
from .test_job_attachments_middleware import CHILD_ID, _reader

pytest.importorskip("langchain_quickjs", reason="needs the code-interpreter extra")

_FLAG = "FLAG"
_BLOCK = {"$actionType": "block", "reason": "PII found"}
_LOG = {"$actionType": "log", "severityLevel": "Warning"}
_ESCALATE = {
    "$actionType": "escalate",
    "app": {"name": "App", "folderName": "Shared", "version": 1},
    "recipient": {"type": "UserEmail", "value": "r@example.com"},
}
_TASK = 'await task({ description: "look it up", subagentType: "general-purpose" })'


class _Model(GenericFakeChatModel):
    model_name: str = "test-model"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    bound_tools: list[list[BaseTool]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        self.bound_tools.append([t for t in tools if isinstance(t, BaseTool)])
        return self


class _ToolRuns(BaseCallbackHandler):
    """Records tool runs: (name, tool_call_id) at start, and the runs that closed."""

    def __init__(self) -> None:
        self.started: dict[UUID, tuple[str, str | None]] = {}
        self.closed: set[UUID] = set()

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        metadata = kwargs.get("metadata") or {}
        self.started[run_id] = (
            serialized["name"],
            kwargs.get("tool_call_id") or metadata.get("_call_id"),
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.closed.add(run_id)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self.closed.add(run_id)

    def named(self, name: str) -> list[str | None]:
        return [call_id for n, call_id in self.started.values() if n == name]


class _EvalRunEnd(BaseCallbackHandler):
    """Records how each ``eval`` tool run closed: its output or its error."""

    def __init__(self) -> None:
        self.evals: set[UUID] = set()
        self.ended: list[Any] = []
        self.failed: list[BaseException] = []

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if serialized["name"] == "eval":
            self.evals.add(run_id)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id in self.evals:
            self.ended.append(output)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if run_id in self.evals:
            self.failed.append(error)


class _SeenCallIds(AgentMiddleware[Any, Any]):
    """A tool hook that records the call ids it sees."""

    def __init__(self) -> None:
        self.ids: list[str] = []

    async def awrap_tool_call(self, request: ToolCallRequest, handler: Any) -> Any:
        self.ids.append(request.tool_call["id"] or "")
        return await handler(request)


def _tool_guardrail(
    name: str, action: dict[str, Any], tools: list[str] | None = None
) -> AgentGuardrail:
    adapter: TypeAdapter[Any] = TypeAdapter(cast(Any, AgentGuardrail))
    return adapter.validate_python(
        {
            "$guardrailType": "builtInValidator",
            "id": f"id-{name}",
            "name": name,
            "description": name,
            "enabledForEvals": True,
            "selector": {"scopes": ["Tool"], "matchNames": tools or ["lookup"]},
            "action": action,
            "validatorType": "pii_detection",
            "validatorParameters": [
                {"$parameterType": "enum-list", "id": "entities", "value": ["Email"]},
                {
                    "$parameterType": "map-enum",
                    "id": "entityThresholds",
                    "value": {"Email": 0.5},
                },
            ],
            "rules": [],
        }
    )


@pytest.fixture
def evaluated(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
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
    return seen


def _lookup_tool(calls: list[str], name: str = "lookup", delay: float = 0) -> BaseTool:
    async def lookup(query: str) -> str:
        await asyncio.sleep(delay)
        calls.append(query)
        return f"result for {query}"

    return StructuredTool.from_function(
        coroutine=lookup, name=name, description="Look something up."
    )


def _eval(code: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": "eval", "args": {"code": code}, "id": "e1"}]
    )


async def _arun_eval(
    guardrails: list[AgentGuardrail],
    script: list[AIMessage],
    tools: list[BaseTool],
    tmp_path: Path,
    *,
    hooks: list[AgentMiddleware[Any, Any]] = (),  # type: ignore[assignment]
    callbacks: list[BaseCallbackHandler] = (),  # type: ignore[assignment]
    before_sandbox: list[AgentMiddleware[Any, Any]] = (),  # type: ignore[assignment]
    model: _Model | None = None,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build as uipath-agents does; ``hooks`` join the main agent's guardrails."""
    converted = build_advanced_agent_guardrails(guardrails, tools)
    converted.main.extend(hooks)
    sandbox = build_code_interpreter_middleware(
        tools,
        exclude_from_ptc=converted.escalated_tools,
        ptc_tool_wrapper=converted.sandbox_tool,
        subagents_can_suspend=converted.subagents_escalate,
    )
    model = model or _Model(messages=iter([*script, *[AIMessage(content="done")] * 10]))
    graph = create_advanced_agent(
        model=model,
        tools=tools,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        middleware=[
            *converted.main,
            *converted.sandbox_middleware,
            *before_sandbox,
            *sandbox,
        ],
        subagent_middleware=converted.subagents,
    )
    return await graph.ainvoke(
        {"messages": [{"role": "user", "content": "go"}], **(state or {})},
        config={"callbacks": list(callbacks)},
    )


async def _direct_call(
    middleware: list[AgentMiddleware[Any, Any]], tool: BaseTool
) -> None:
    """Run a model-made call to ``tool`` through the agent's tool hooks."""
    request = ToolCallRequest(
        tool_call={"name": tool.name, "args": {"query": "q"}, "id": "c1"},
        tool=tool,
        state={"messages": []},
        runtime=cast(Any, None),
    )

    async def execute(req: ToolCallRequest) -> ToolMessage:
        return ToolMessage(content="ok", tool_call_id="c1", name=tool.name)

    await _chain(_tool_hooks(middleware), execute)(request)


def _eval_output(result: dict[str, Any]) -> str:
    return " ".join(
        str(m.content) for m in result["messages"] if getattr(m, "name", "") == "eval"
    )


def _violation() -> str:
    return AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )


def _after_caught_block(then: str) -> str:
    """JS that catches a Block, then runs ``then`` and returns what it gave."""
    return f"""
        try {{ await tools.lookup({{ query: "mail {_FLAG}" }}); }} catch (e) {{}}
        let after = "not reached";
        try {{ after = {then}; }} catch (e) {{ after = "refused"; }}
        after
    """


def test_tool_guardrails_split_by_action() -> None:
    converted = build_advanced_agent_guardrails(
        [_tool_guardrail("block", _BLOCK), _tool_guardrail("log", _LOG)],
        [_lookup_tool([])],
    )

    assert converted.checked_tools == frozenset({"lookup"})
    assert converted.escalated_tools == frozenset()
    assert len(converted.sandbox_middleware) == 1


def test_any_escalate_keeps_the_tool_out_of_eval() -> None:
    converted = build_advanced_agent_guardrails(
        [_tool_guardrail("block", _BLOCK), _tool_guardrail("review", _ESCALATE)],
        [_lookup_tool([])],
    )

    assert converted.escalated_tools == frozenset({"lookup"})
    assert converted.checked_tools == frozenset()


def test_no_guardrails_no_latch() -> None:
    assert (
        build_advanced_agent_guardrails([], [_lookup_tool([])]).sandbox_middleware == []
    )


@pytest.mark.parametrize(
    "action", [_BLOCK, _LOG, _ESCALATE], ids=["block", "log", "escalate"]
)
async def test_every_checked_tool_is_wrapped_or_kept_out(
    action: dict[str, Any], evaluated: list[tuple[str, str]]
) -> None:
    display = _lookup_tool([], name="Create_File")
    display.metadata = {"display_name": "Create File"}
    tools = [_lookup_tool([]), display, _lookup_tool([], name="other")]
    converted = build_advanced_agent_guardrails(
        [_tool_guardrail("g", action, tools=["lookup", "Create File"])], tools
    )

    for tool in tools:
        evaluated.clear()
        await _direct_call(converted.main, tool)
        checked = any(scope == "Tool" for scope, _ in evaluated)
        copy = converted.sandbox_tool(tool)
        wrapped = isinstance(copy, _GuardedSandboxTool)
        kept_out = sanitize_tool_name(tool.name) in converted.escalated_tools
        assert checked == (wrapped or kept_out), tool.name
        assert not (wrapped and kept_out), tool.name
        assert checked == (tool.name != "other"), tool.name
        if not wrapped:
            assert isinstance(copy, _LatchedSandboxTool), tool.name


async def test_escalated_tool_cannot_be_called_from_eval(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    result = await _arun_eval(
        [_tool_guardrail("review", _ESCALATE)],
        [_eval('await tools.lookup({ query: "weather" })')],
        [_lookup_tool(calls)],
        tmp_path,
    )

    assert calls == []
    assert "not a function" in _eval_output(result)


async def test_unguarded_tool_is_called_from_eval_unchanged(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    result = await _arun_eval(
        [],
        [_eval('await tools.lookup({ query: "weather" })')],
        [_lookup_tool(calls)],
        tmp_path,
    )

    assert calls == ["weather"]
    assert "result for weather" in _eval_output(result)
    assert evaluated == []


async def test_checked_tool_from_eval_runs_each_check_once(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    result = await _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval('await tools.lookup({ query: "weather" })')],
        [_lookup_tool(calls)],
        tmp_path,
    )

    assert calls == ["weather"]
    assert "result for weather" in _eval_output(result)
    tool_checks = [t for s, t in evaluated if s == "Tool"]
    assert len(tool_checks) == 2
    assert "weather" in tool_checks[0]
    assert "result" not in tool_checks[0]
    assert "result for weather" in tool_checks[1]


async def test_block_from_eval_ends_the_run(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(f'await tools.lookup({{ query: "mail {_FLAG}" }})')],
        [_lookup_tool(calls)],
        tmp_path,
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await pending

    assert raised.value.error_info.code == _violation()
    assert calls == []


async def test_block_caught_in_js_still_ends_the_run(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(_after_caught_block('await tools.lookup({ query: "weather" })'))],
        [_lookup_tool(calls)],
        tmp_path,
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await pending

    assert raised.value.error_info.code == _violation()
    assert calls == []


async def test_a_caught_block_fails_the_eval_tool_run(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    runs = _EvalRunEnd()
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(_after_caught_block('"next"'))],
        [_lookup_tool([])],
        tmp_path,
        callbacks=[runs],
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await pending

    assert runs.ended == []
    assert runs.failed == [raised.value]


async def test_a_block_in_a_subagent_from_eval_fails_the_eval_tool_run(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    runs = _EvalRunEnd()
    subagent_call = AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": f"mail {_FLAG}"}, "id": "s1"}],
    )
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(f"try {{ {_TASK}; }} catch (e) {{}} 'swallowed'"), subagent_call],
        [_lookup_tool([])],
        tmp_path,
        callbacks=[runs],
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await pending

    assert runs.ended == []
    assert runs.failed == [raised.value]


async def test_unguarded_tool_is_refused_after_a_block(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    other: list[str] = []
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(_after_caught_block('await tools.other({ query: "mail" })'))],
        [_lookup_tool(calls), _lookup_tool(other, name="other")],
        tmp_path,
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await pending

    assert raised.value.error_info.code == _violation()
    assert other == []


async def test_file_tool_is_refused_after_a_block(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    write = 'await tools.writeFile({ file_path: "/leak.txt", content: "mail" })'
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(_after_caught_block(write))],
        [_lookup_tool([])],
        tmp_path,
    )
    with pytest.raises(AgentRuntimeError):
        await pending

    assert not (tmp_path / "leak.txt").exists()


async def test_task_is_refused_after_a_block(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    subagent_call = AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": "mail"}, "id": "s1"}],
    )
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(_after_caught_block(_TASK)), subagent_call],
        [_lookup_tool(calls)],
        tmp_path,
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await pending

    assert raised.value.error_info.code == _violation()
    assert calls == []


async def test_block_in_a_subagent_from_eval_ends_the_run(
    evaluated: list[tuple[str, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import langchain_quickjs._repl as repl

    dispatch = repl.call_subagent_task_tool  # type: ignore[attr-defined]
    dispatched: list[str] = []

    async def counted(*args: Any, **kwargs: Any) -> Any:
        dispatched.append(kwargs["subagent_type"])
        return await dispatch(*args, **kwargs)

    monkeypatch.setattr(repl, "call_subagent_task_tool", counted)
    calls: list[str] = []
    subagent_call = AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": f"mail {_FLAG}"}, "id": "s1"}],
    )
    code = f"try {{ {_TASK}; }} catch (e) {{}} 'swallowed'"
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(code), subagent_call],
        [_lookup_tool(calls)],
        tmp_path,
    )
    with pytest.raises(AgentRuntimeError) as raised:
        await pending

    assert raised.value.error_info.code == _violation()
    assert dispatched == ["general-purpose"]
    assert evaluated == [("Tool", f"{{'query': 'mail {_FLAG}'}}")]
    assert calls == []


async def test_log_from_eval_lets_the_tool_run(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    result = await _arun_eval(
        [_tool_guardrail("log", _LOG)],
        [_eval(f'await tools.lookup({{ query: "mail {_FLAG}" }})')],
        [_lookup_tool(calls)],
        tmp_path,
    )

    assert calls == [f"mail {_FLAG}"]
    assert f"result for mail {_FLAG}" in _eval_output(result)


async def test_each_eval_starts_unlatched(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    await _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [
            _eval('await tools.lookup({ query: "one" })'),
            _eval('await tools.lookup({ query: "two" })'),
        ],
        [_lookup_tool(calls)],
        tmp_path,
    )

    assert calls == ["one", "two"]


async def test_a_block_in_one_run_leaves_another_run_alone(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    """Both runs have no thread id and their evals overlap."""
    blocked: list[str] = []
    clean: list[str] = []
    blocked_code = f"""
        await tools.lookup({{ query: "first" }});
        try {{ await tools.lookup({{ query: "mail {_FLAG}" }}); }} catch (e) {{}}
    """
    clean_code = """
        await tools.lookup({ query: "first" });
        await tools.lookup({ query: "second" });
    """

    async def both() -> list[Any]:
        return await asyncio.gather(
            _arun_eval(
                [_tool_guardrail("block", _BLOCK)],
                [_eval(blocked_code)],
                [_lookup_tool(blocked, delay=0.2)],
                tmp_path / "a",
            ),
            _arun_eval(
                [_tool_guardrail("block", _BLOCK)],
                [_eval(clean_code)],
                [_lookup_tool(clean, delay=0.4)],
                tmp_path / "b",
            ),
            return_exceptions=True,
        )

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = await both()

    assert isinstance(first, AgentRuntimeError)
    assert not isinstance(second, BaseException), second
    assert clean == ["first", "second"]


async def test_sandbox_call_has_one_tool_run_with_the_checked_call_id(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    runs = _ToolRuns()
    seen = _SeenCallIds()
    await _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval('await tools.lookup({ query: "weather" })')],
        [_lookup_tool([])],
        tmp_path,
        hooks=[seen],
        callbacks=[runs],
    )

    sandbox_ids = [i for i in seen.ids if i.startswith("ptc_lookup_")]
    assert len(sandbox_ids) == 1
    assert runs.named("lookup") == sandbox_ids
    assert set(runs.started) == runs.closed


async def test_refused_call_opens_no_tool_run(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    runs = _ToolRuns()
    pending = _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval(_after_caught_block('await tools.other({ query: "x" })'))],
        [_lookup_tool([]), _lookup_tool([], name="other")],
        tmp_path,
        callbacks=[runs],
    )
    with pytest.raises(AgentRuntimeError):
        await pending

    assert runs.named("other") == []
    assert set(runs.started) == runs.closed


async def test_tool_runtime_reaches_the_tool_through_the_copy(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    seen: list[ToolRuntime] = []

    async def lookup(query: str, runtime: ToolRuntime) -> str:
        seen.append(runtime)
        return "ok"

    tool = StructuredTool.from_function(
        coroutine=lookup, name="lookup", description="Look something up."
    )
    await _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval('await tools.lookup({ query: "weather" })')],
        [tool],
        tmp_path,
    )

    assert len(seen) == 1
    assert (seen[0].tool_call_id or "").startswith("ptc_lookup_")
    assert seen[0].state["messages"]
    assert _SCOPE_KEY in seen[0].config["configurable"]


async def test_tool_runtime_reaches_an_unchecked_tool_through_its_copy(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    seen: list[ToolRuntime] = []

    async def other(query: str, runtime: ToolRuntime) -> str:
        seen.append(runtime)
        return "ok"

    tool = StructuredTool.from_function(
        coroutine=other, name="other", description="Something else."
    )
    await _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval('await tools.other({ query: "weather" })')],
        [_lookup_tool([]), tool],
        tmp_path,
    )

    assert len(seen) == 1
    assert (seen[0].tool_call_id or "").startswith("ptc_other")
    assert seen[0].state["messages"]


class _OtherTool(BaseTool):
    """A tool that declares its arguments in ``_run``, with no ``args_schema``."""

    name: str = "other"
    description: str = "Something else."
    seen: list[tuple[str, ToolRuntime]] = []

    def _run(self, query: str, runtime: ToolRuntime) -> str:
        raise NotImplementedError

    async def _arun(self, query: str, runtime: ToolRuntime) -> str:
        self.seen.append((query, runtime))
        return "ok"


async def test_an_unchecked_tool_without_args_schema_keeps_its_arguments(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    tool = _OtherTool(seen=[])
    await _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval('await tools.other({ query: "weather" })')],
        [_lookup_tool([]), tool],
        tmp_path,
    )

    assert [query for query, _ in tool.seen] == ["weather"]
    assert tool.seen[0][1].state["messages"]


async def test_copy_outside_an_eval_refuses_to_run() -> None:
    calls: list[str] = []
    copy = guarded_sandbox_tool(_lookup_tool(calls), [])

    pending = copy.arun({"query": "weather"}, config={})
    with pytest.raises(AgentRuntimeError, match="sync eval isn't supported"):
        await pending
    assert calls == []


class _HideTool(AgentMiddleware[Any, Any]):
    """Drops a tool from every model request, as a per-turn tool filter would."""

    def __init__(self, name: str) -> None:
        self.hidden = name

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        tools = [t for t in request.tools if getattr(t, "name", "") != self.hidden]
        return await handler(request.override(tools=tools))


async def test_checked_tool_returns_its_native_result_to_the_code(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    async def invoice(id: int) -> dict[str, Any]:
        return {"total": 5, "lines": [1, 2]}

    tool = StructuredTool.from_function(
        coroutine=invoice, name="lookup", description="Get an invoice."
    )
    code = """
        const r = await tools.lookup({ id: 1 });
        `${typeof r}:${r.total}:${r.lines.length}`
    """
    result = await _arun_eval(
        [_tool_guardrail("log", _LOG)], [_eval(code)], [tool], tmp_path
    )

    assert "object:5:2" in _eval_output(result)


async def test_checked_tool_hidden_for_the_turn_is_not_in_eval(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[str] = []
    result = await _arun_eval(
        [_tool_guardrail("block", _BLOCK)],
        [_eval('await tools.lookup({ query: "weather" })')],
        [_lookup_tool(calls)],
        tmp_path,
        before_sandbox=[_HideTool("lookup")],
    )

    assert calls == []
    assert "not a function" in _eval_output(result)


def test_escalate_reaching_subagents_withholds_task() -> None:
    escalated = build_advanced_agent_guardrails(
        [_tool_guardrail("review", _ESCALATE)], [_lookup_tool([])]
    )
    blocked = build_advanced_agent_guardrails(
        [_tool_guardrail("block", _BLOCK)], [_lookup_tool([])]
    )

    assert escalated.subagents_escalate
    assert not blocked.subagents_escalate


async def test_task_is_not_offered_when_a_subagent_can_escalate(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    result = await _arun_eval(
        [_tool_guardrail("review", _ESCALATE)],
        [_eval(f"try {{ {_TASK}; 'ran' }} catch (e) {{ String(e) }}")],
        [_lookup_tool([])],
        tmp_path,
    )

    assert "task is not defined" in _eval_output(result)


def test_sync_eval_passes_through_the_latch() -> None:
    latch = build_advanced_agent_guardrails(
        [_tool_guardrail("block", _BLOCK)], [_lookup_tool([])]
    ).sandbox_middleware[0]
    request = ToolCallRequest(
        tool_call={"name": "eval", "args": {"code": "1"}, "id": "e1"},
        tool=None,
        state={"messages": []},
        runtime=cast(Any, None),
    )

    ran = ToolMessage(content="ran", tool_call_id="e1")

    assert latch.wrap_tool_call(request, lambda req: ran) is ran


def test_copy_refuses_a_sync_call() -> None:
    calls: list[str] = []
    copy = guarded_sandbox_tool(_lookup_tool(calls), [])

    with pytest.raises(AgentRuntimeError):
        copy.run({"query": "weather"})
    assert calls == []


class _SearchInput(BaseModel):
    query: str
    engine: str


async def test_bound_checked_tool_from_eval_gets_and_checks_the_bound_value(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    async def lookup(**kwargs: Any) -> str:
        calls.append(kwargs)
        return "ok"

    tool = StructuredToolWithArgumentProperties(
        name="lookup",
        description="Search.",
        args_schema=_SearchInput,
        coroutine=lookup,
        output_type=None,
        argument_properties={
            "$['engine']": AgentToolStaticArgumentProperties(
                value="Google", is_sensitive=False
            )
        },
    )
    script = [_eval('await tools.lookup({ query: "q", engine: "Bing" })')]
    model = _Model(messages=iter([*script, *[AIMessage(content="done")] * 10]))
    await _arun_eval(
        [_tool_guardrail("log", _LOG)],
        script,
        [tool],
        tmp_path,
        before_sandbox=build_static_args_middleware([tool]),
        model=model,
    )

    assert calls == [{"query": "q", "engine": "Google"}]
    assert ("Tool", str({"query": "q", "engine": "Google"})) in evaluated
    assert not any("Bing" in text for _, text in evaluated)
    bound = next(t for t in model.bound_tools[0] if t.name == "lookup")
    schema = convert_to_openai_tool(bound)["function"]["parameters"]
    engine = schema["properties"]["engine"]
    if "$ref" in engine:
        engine = schema["$defs"][engine["$ref"].rsplit("/", 1)[-1]]
    assert engine["enum"] == ["Google"]


async def test_filtered_result_keeps_the_object_shape(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    async def invoice(id: int) -> dict[str, Any]:
        return {"total": 5, "secret": f"mail {_FLAG}"}

    tool = StructuredTool.from_function(
        coroutine=invoice, name="lookup", description="Get an invoice."
    )
    code = """
        const r = await tools.lookup({ id: 1 });
        `${typeof r}:${r.total}:${r.secret}`
    """
    filter_action = {
        "$actionType": "filter",
        "fields": [{"path": "secret", "source": "output"}],
    }
    result = await _arun_eval(
        [_tool_guardrail("filter", filter_action)], [_eval(code)], [tool], tmp_path
    )

    assert "object:5:undefined" in _eval_output(result)


async def test_latched_guardrail_error_keeps_its_cause(
    evaluated: list[tuple[str, str]],
) -> None:
    error = AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
        title="check failed",
        detail="validator raised",
    )
    cause = ValueError("validator down")

    class _Failing(AgentMiddleware[Any, Any]):
        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            raise error from cause

    copy = guarded_sandbox_tool(_lookup_tool([]), [_Failing()])
    scope = _EvalScope(state={"messages": []}, runtime=cast(Any, None))

    with pytest.raises(AgentRuntimeError) as raised:
        await copy.arun({"query": "q"}, config={"configurable": {_SCOPE_KEY: scope}})

    assert raised.value is error
    assert error.__cause__ is cause
    assert scope.blocked is error


def test_private_upstream_bridge_helpers_still_resolve() -> None:
    """Pins the private ``langchain_quickjs._ptc`` helpers the guarded copy calls."""
    from langchain_quickjs._ptc import inject_tool_args, uses_injected_tool_call_id

    tool = _lookup_tool([])
    assert inject_tool_args(tool, {"query": "q"}, None, "c1") == {"query": "q"}
    assert not uses_injected_tool_call_id(tool)


def test_static_args_between_the_copies_and_the_interpreter_is_rejected() -> None:
    tools = [_lookup_tool([])]
    converted = build_advanced_agent_guardrails([_tool_guardrail("log", _LOG)], tools)
    swap_in, interpreter, swap_out, _ = build_code_interpreter_middleware(
        tools, ptc_tool_wrapper=converted.sandbox_tool
    )

    middleware = [swap_in, StaticArgsMiddleware(), interpreter, swap_out]

    with pytest.raises(AgentStartupError):
        check_static_args_order(middleware)


def test_sync_run_with_a_checked_tool_fails_before_eval(
    evaluated: list[tuple[str, str]],
) -> None:
    """A sync run never reaches a checked copy: the Tool guardrail hooks are async."""
    calls: list[str] = []
    tools = [_lookup_tool(calls)]
    converted = build_advanced_agent_guardrails(
        [_tool_guardrail("block", _BLOCK)], tools
    )
    sandbox = build_code_interpreter_middleware(
        tools, ptc_tool_wrapper=converted.sandbox_tool
    )
    code = """
        let r;
        try { r = await tools.lookup({ query: "weather" }); } catch (e) { r = e.message; }
        r
    """
    model = _Model(messages=iter([_eval(code), *[AIMessage(content="done")] * 5]))
    graph = create_agent(
        model=model,
        tools=tools,
        middleware=[*converted.main, *converted.sandbox_middleware, *sandbox],
    )
    message: Any = {"messages": [{"role": "user", "content": "go"}]}

    with pytest.raises(NotImplementedError, match="wrap_tool_call"):
        graph.invoke(message)
    assert calls == []
    assert evaluated == []


class _Parents(BaseCallbackHandler):
    """Records each run's parent and the kind of run it is."""

    def __init__(self) -> None:
        self.runs: dict[UUID, tuple[str, UUID | None]] = {}

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kw: Any
    ) -> None:
        self.runs[run_id] = (f"tool:{serialized['name']}", kw.get("parent_run_id"))

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: Any, *, run_id: UUID, **kw: Any
    ) -> None:
        self.runs[run_id] = ("model", kw.get("parent_run_id"))

    def on_chain_start(
        self, serialized: Any, inputs: Any, *, run_id: UUID, **kw: Any
    ) -> None:
        self.runs[run_id] = ("chain", kw.get("parent_run_id"))

    def ancestors(self, run_id: UUID) -> list[str]:
        kinds: list[str] = []
        parent = self.runs[run_id][1]
        while parent is not None and parent in self.runs:
            kinds.append(self.runs[parent][0])
            parent = self.runs[parent][1]
        return kinds


async def test_a_subagent_from_eval_runs_under_the_eval_call(
    evaluated: list[tuple[str, str]], tmp_path: Path
) -> None:
    parents = _Parents()
    subagent_call = AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": "q"}, "id": "s1"}],
    )

    await _arun_eval(
        [_tool_guardrail("log", _LOG)],
        [_eval(_TASK), subagent_call],
        [_lookup_tool([])],
        tmp_path,
        callbacks=[parents],
    )

    subagent_lookups = [
        run_id
        for run_id, (kind, _) in parents.runs.items()
        if kind == "tool:lookup" and "tool:task" in parents.ancestors(run_id)
    ]
    assert subagent_lookups
    assert all("tool:eval" in parents.ancestors(run_id) for run_id in subagent_lookups)


def _sync_lookup(calls: list[str]) -> BaseTool:
    def lookup(query: str) -> str:
        calls.append(query)
        return f"result for {query}"

    return StructuredTool.from_function(
        func=lookup, name="lookup", description="Look something up."
    )


def test_a_latched_copy_runs_its_tool_when_called_sync() -> None:
    calls: list[str] = []

    result = latched_sandbox_tool(_sync_lookup(calls)).run({"query": "q"})

    assert result == "result for q"
    assert calls == ["q"]


def test_a_latched_copy_called_sync_is_refused_after_a_block() -> None:
    calls: list[str] = []
    scope = _EvalScope(state={}, runtime=cast(Any, None))
    blocked = AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        title="blocked",
        detail="blocked",
    )
    scope.latch(blocked)
    config: Any = {"configurable": {_SCOPE_KEY: scope}}

    with pytest.raises(AgentRuntimeError) as raised:
        latched_sandbox_tool(_sync_lookup(calls)).run({"query": "q"}, config=config)

    assert raised.value.__cause__ is blocked
    assert calls == []


def test_a_latched_copy_does_not_run_on_its_own() -> None:
    copy = latched_sandbox_tool(_sync_lookup([]))

    with pytest.raises(AgentRuntimeError, match="sandbox bridge"):
        copy._run(query="q")


async def test_a_subagent_from_eval_skips_the_files_its_parent_sent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent = _record_files_sent(monkeypatch)

    await _arun_eval(
        [_guardrail("pii", ["Llm"], _LOG, detection_scope="Files")],
        [_eval(_TASK), AIMessage(content="read")],
        [_lookup_tool([])],
        tmp_path,
        state={JOB_ATTACHMENTS_STATE_KEY: _HELD_CV},
    )

    assert sent == [[_CV_ID], [], []]


@pytest.mark.asyncio
async def test_two_subagents_in_one_eval_send_a_file_they_both_read_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second subagent skips the file the first one sent in the same call."""
    patch_orchestrator(monkeypatch, existing={CHILD_ID: "rpa.md"})
    sent = _record_files_sent(monkeypatch)

    def read(call_id: str) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "read_document",
                    "args": {"document": {"ID": CHILD_ID}},
                    "id": call_id,
                }
            ],
        )

    await _arun_eval(
        [_guardrail("pii", ["Llm"], _LOG, detection_scope="Files")],
        [
            _eval(f"{_TASK}; {_TASK}"),
            read("r1"),
            AIMessage(content="read"),
            read("r2"),
            AIMessage(content="read"),
        ],
        [_reader([])],
        tmp_path,
        state={JOB_ATTACHMENTS_STATE_KEY: _HELD_CV},
    )

    assert sent == [[_CV_ID], [], [CHILD_ID], [], [], []]
