"""Tests for the QuickJS code interpreter and its PTC allowlist policy.

The allowlist is the whole security surface of this feature: the WASM guest has
no ambient capability, so anything the sandboxed JS reaches, it reached through
``ptc``. These cover what must be in it, what must stay out, and that the sandbox
boundary still holds for the file tools that are in it.

Requires the ``code-interpreter`` extra, which CI installs via
``uv sync --all-extras``.
"""

import ast
import asyncio
import inspect
import os
import re
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from typing import Any, Sequence, TypedDict, cast, get_args

import pytest
from deepagents import CompiledSubAgent, SubAgent
from deepagents.backends import FilesystemBackend
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, tool
from pytest_mock import MockerFixture
from uipath.agent.models.agent import AgentToolStaticArgumentProperties

from uipath_langchain._utils.durable_interrupt import SUSPENDS_RUN
from uipath_langchain.agent import advanced
from uipath_langchain.agent.advanced import (
    PTC_FILESYSTEM_TOOLS,
    PersistenceMode,
    build_code_interpreter_middleware,
    build_static_args_middleware,
    code_interpreter,
    create_advanced_agent,
    ptc_tool_names,
    subagent_dispatch_is_replay_safe,
    warm_code_interpreter,
)
from uipath_langchain.agent.advanced.code_interpreter import (
    EVAL_TOOL_NAME,
    SINGLE_IN_FLIGHT_NOTE,
)
from uipath_langchain.agent.exceptions import AgentStartupError
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)

pytest.importorskip("langchain_quickjs", reason="needs the code-interpreter extra")


def _tool(name: str, *, suspends: bool = False) -> BaseTool:
    """A minimal agent tool, optionally flagged as suspending the run."""
    return StructuredTool.from_function(
        func=lambda value="": value,
        name=name,
        description=f"tool {name}",
        metadata={SUSPENDS_RUN: True} if suspends else {},
    )


def _bound_tool(name: str, results: list[str] | None = None) -> BaseTool:
    """A search tool whose ``engine`` argument is pinned to ``Google``.

    Each result it returns is also appended to ``results``, when given.
    """

    def search(query: str, engine: str) -> str:
        result = f"{query} via {engine}"
        if results is not None:
            results.append(result)
        return result

    return StructuredToolWithArgumentProperties(
        name=name,
        description=f"tool {name}",
        args_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}, "engine": {"type": "string"}},
            "required": ["query", "engine"],
        },
        func=search,
        output_type=None,
        argument_properties={
            "$['engine']": AgentToolStaticArgumentProperties(
                value="Google", is_sensitive=False
            )
        },
    )


class _ScriptedModel(GenericFakeChatModel):
    """Replays a fixed script and accepts any tool binding."""

    model_name: str = "test-model-code-interpreter"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_ScriptedModel":
        return self


def _subagent(name: str, **extra: Any) -> SubAgent:
    """A declarative subagent spec with no ``tools``, so it inherits the parent's."""
    return cast(
        "SubAgent",
        {
            "name": name,
            "description": f"the {name}",
            "system_prompt": f"be a {name}",
            **extra,
        },
    )


def _run_js(
    code: str,
    workspace: Path,
    tools: Sequence[BaseTool] = (),
    subagents: Sequence[SubAgent | CompiledSubAgent] = (),
    middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    exclude_from_ptc: Sequence[str] = (),
) -> str:
    """Run one ``eval`` call through a real advanced agent, return the tool output.

    ``middleware`` goes ahead of the code interpreter's.
    """
    model = _ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "eval", "args": {"code": code}, "id": "c1"}],
                ),
                AIMessage(content="done"),
            ]
        )
    )
    graph = create_advanced_agent(
        model=model,
        tools=list(tools),
        backend=FilesystemBackend(root_dir=workspace, virtual_mode=True),
        subagents=list(subagents),
        middleware=[
            *middleware,
            *build_code_interpreter_middleware(
                list(tools),
                subagents=list(subagents),
                exclude_from_ptc=exclude_from_ptc,
            ),
        ],
    )
    result = asyncio.run(
        graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})
    )
    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert tool_messages, "the eval tool produced no output"
    return str(tool_messages[0].content)


# --------------------------------------------------------------------------
# Allowlist policy
# --------------------------------------------------------------------------


def test_suspending_tools_are_withheld() -> None:
    """A tool that suspends the run must never be reachable from the REPL.

    It cannot return a value into the JS ``await``, a replayed node re-runs every
    bridged call made before the interrupt, and PTC bypasses approval hooks.
    """
    assert ptc_tool_names(
        [_tool("read_invoice"), _tool("escalate", suspends=True)]
    ) == ["read_invoice"]


def test_tools_with_argument_bindings_stay_in_ptc() -> None:
    """The bindings apply on the bridged call, so a bound tool is not withheld."""
    assert ptc_tool_names([_tool("read_invoice"), _bound_tool("web_search")]) == [
        "read_invoice",
        "web_search",
    ]


@pytest.mark.parametrize(
    "name",
    ["Get Invoice", "invoice.total", "2fa_check", "tool!", "faktura_\u010desk\u00e1"],
    ids=["space", "dot", "leading-digit", "punctuation", "non-ascii"],
)
def test_names_that_cannot_be_js_identifiers_are_withheld(name: str) -> None:
    """Dropped here rather than raising from inside ``wrap_model_call`` mid-run.

    Tool names are caller supplied and not constrained to JavaScript identifiers.
    """
    assert ptc_tool_names([_tool(name)]) == []


def test_camel_case_collisions_are_withheld() -> None:
    """Two tools that camel-case to one name are both dropped.

    Upstream dedupes by tool name, not camel name, so binding either would
    silently call the wrong tool.
    """
    assert ptc_tool_names([_tool("get_invoice"), _tool("get-invoice")]) == []


@pytest.mark.parametrize(
    "name",
    ["read-file", "write-file", "edit-file", "read_file", "glob"],
    ids=["hyphen", "write", "edit", "exact-name", "no-separator"],
)
def test_a_tool_that_camels_onto_a_workspace_tool_is_withheld(name: str) -> None:
    """The workspace tool keeps the camel name the REPL prompt documents.

    ``sanitize_tool_name`` keeps hyphens, so a resource called ``read-file``
    reaches here intact. Upstream would keep both (it dedupes by tool name) and
    then bind ``tools.readFile`` last-wins, so which one answers would depend on
    the order the middleware happens to assemble the tool list in.
    """
    assert ptc_tool_names([_tool(name)]) == []


def test_persistence_modes_match_upstream() -> None:
    """Our mirrored literal must stay equal to the one it stands in for."""
    from langchain_quickjs.middleware import (  # type: ignore[attr-defined]
        PersistenceMode as UpstreamMode,
    )

    assert set(get_args(PersistenceMode)) == set(get_args(UpstreamMode))


def test_reserved_task_name_is_withheld() -> None:
    """``task`` is the top-level ``task()`` global; listing it in ptc raises upstream."""
    assert ptc_tool_names([_tool("task")]) == []


def test_filesystem_tools_track_the_upstream_literal() -> None:
    """Workspace tools come from ``FsToolName``, so an upstream addition arrives too.

    ``task`` must never be among them: upstream raises when it appears in ``ptc``.
    The membership check catches an upstream rename, which would silently shrink
    what the REPL can reach without failing anything else.
    """
    assert "task" not in PTC_FILESYSTEM_TOOLS
    assert {
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "delete",
        "glob",
        "grep",
    } <= set(PTC_FILESYSTEM_TOOLS)


# --------------------------------------------------------------------------
# Subagent dispatch
# --------------------------------------------------------------------------


def test_dispatch_offered_when_nothing_can_suspend() -> None:
    """An agent with no suspending tool anywhere keeps ``task()`` in the REPL."""
    assert subagent_dispatch_is_replay_safe(
        [_subagent("worker", tools=[_tool("summarize")])], [_tool("search")]
    )


def test_dispatch_withheld_when_a_subagent_inherits_a_suspending_tool() -> None:
    """A spec without ``tools`` inherits the parent list, suspending tool included.

    The auto-added general-purpose subagent inherits it too, so a suspending tool
    on the main agent withholds dispatch even with no declared subagent.
    """
    shared = [_tool("search"), _tool("escalate", suspends=True)]
    assert not subagent_dispatch_is_replay_safe([_subagent("worker")], shared)
    assert not subagent_dispatch_is_replay_safe(None, shared)


def test_dispatch_withheld_when_no_subagents_are_configured() -> None:
    """An empty list means no subagents and no ``task`` tool to dispatch to."""
    assert not subagent_dispatch_is_replay_safe([], [_tool("search")])


def test_dispatch_withheld_when_a_subagent_declares_a_suspending_tool() -> None:
    """An explicitly declared suspending tool counts even off a clean parent list."""
    assert not subagent_dispatch_is_replay_safe(
        [_subagent("worker", tools=[_tool("escalate", suspends=True)])],
        [_tool("search")],
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("interrupt_on", {"search": True}),
        ("permissions", [{"path": "/data", "mode": "interrupt"}]),
        ("middleware", ["any-middleware"]),
    ],
)
def test_dispatch_withheld_when_a_subagent_declares_its_own_hitl(
    key: str, value: Any
) -> None:
    """deepagents builds HITL from the spec, so no stamped tool is involved.

    ``interrupt_on`` becomes a ``HumanInTheLoopMiddleware``, ``permissions`` folds
    into ``interrupt_on``, and ``middleware`` can carry one directly. All three
    interrupt without a tool carrying ``SUSPENDS_RUN``.
    """
    assert not subagent_dispatch_is_replay_safe(
        [_subagent("worker", **{key: value})], [_tool("search")]
    )


def test_dispatch_withheld_for_a_precompiled_subagent() -> None:
    """A ``CompiledSubAgent`` brings a graph whose tools cannot be read."""
    assert not subagent_dispatch_is_replay_safe(
        [cast("CompiledSubAgent", {"name": "worker", "runnable": object()})],
        [_tool("search")],
    )


def test_c3_eval_description_tells_the_model_only_one_may_be_in_flight() -> None:
    """The REPL takes one call at a time, and nothing else tells the model.

    Upstream renders the description and offers no override, and per-tool
    parallelism is not expressible in a tool schema, so a model that is not told
    batches two ``eval`` calls in one turn and loses one to ``ConcurrentEvalError``.
    Asserted on the description the model is shown, not on the constant.
    """
    middleware = build_code_interpreter_middleware([_tool("read_invoice")])[0]
    description = {t.name: t for t in middleware.tools}[EVAL_TOOL_NAME].description

    assert description.endswith(SINGLE_IN_FLIGHT_NOTE.strip())
    # The rendered description survives ahead of the note rather than being replaced.
    assert description.startswith("Execute JavaScript")


def test_c1_factory_returns_the_interpreter_and_lazy_warm_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_quickjs import CodeInterpreterMiddleware

    calls: list[str] = []
    monkeypatch.setattr(
        code_interpreter, "warm_code_interpreter", lambda: calls.append("warm")
    )

    middleware = build_code_interpreter_middleware([_tool("read_invoice")])

    assert calls == []
    assert isinstance(middleware, list)
    interpreter, warm_up = middleware
    assert isinstance(interpreter, CodeInterpreterMiddleware)
    assert isinstance(warm_up, code_interpreter.EvalWarmUpMiddleware)


def test_c18_factory_registers_no_exit_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upstream shuts its REPL registry down cleanly, so no exit cleanup is ours."""
    registered: list[Any] = []
    monkeypatch.setattr("atexit.register", registered.append)

    middleware = build_code_interpreter_middleware([_tool("read_invoice")])

    assert len(middleware) == 2
    assert registered == []


def test_c18_module_carries_no_exit_workaround() -> None:
    assert not hasattr(code_interpreter, "_close_at_exit")
    assert "atexit" not in inspect.getsource(code_interpreter)


# A whole process: build the graph, run one ``eval``, then let the interpreter
# finalize on its own. A REPL left to ``__del__`` at finalization hangs the exit.
_ONE_EVAL_THEN_EXIT = """
import asyncio, sys
from typing import Any, Sequence
from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from uipath_langchain.agent.advanced import (
    build_code_interpreter_middleware,
    create_advanced_agent,
    warm_code_interpreter,
)


class _Model(GenericFakeChatModel):
    model_name: str = "test-model-code-interpreter-exit"

    def _get_ls_params(self, stop=None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_Model":
        return self


graph = create_advanced_agent(
    model=_Model(messages=iter([
        AIMessage(content="", tool_calls=[
            {"name": "eval", "args": {"code": "10 * 32"}, "id": "c1"}
        ]),
        AIMessage(content="done"),
    ])),
    backend=FilesystemBackend(root_dir=sys.argv[1], virtual_mode=True),
    middleware=build_code_interpreter_middleware([]),
)
print("BUILT:", warm_code_interpreter.cache_info().currsize)
result = asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))
tool_messages = [m.content for m in result["messages"] if m.type == "tool"]
print("RESULT:" + str(tool_messages[0] if tool_messages else "none"))
print("EVALUATED:", warm_code_interpreter.cache_info().currsize)
"""


def _isolated_env(root: Path) -> dict[str, str]:
    home, cache = root / "home", root / "cache"
    home.mkdir()
    cache.mkdir()
    return {
        **os.environ,
        "HOME": str(home),
        "XDG_CACHE_HOME": str(cache),
        "PYTHONWARNINGS": "ignore",
    }


def test_c10_a_process_warms_on_eval_and_exits_on_its_own(tmp_path: Path) -> None:
    script = tmp_path / "one_eval.py"
    script.write_text(textwrap.dedent(_ONE_EVAL_THEN_EXIT), encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    proc = subprocess.run(
        [sys.executable, str(script), str(workspace)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        env=_isolated_env(tmp_path),
    )

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "BUILT: 0" in proc.stdout.splitlines()
    assert "<result>320</result>" in proc.stdout.split("RESULT:", 1)[1]
    assert "EVALUATED: 1" in proc.stdout.splitlines()


def test_c2_a_process_that_only_built_the_middleware_exits_cold(
    tmp_path: Path,
) -> None:
    script = """
        import atexit
        from unittest.mock import patch
        from uipath_langchain.agent.advanced import (
            build_code_interpreter_middleware, warm_code_interpreter,
        )

        with patch.object(atexit, "register", wraps=atexit.register) as register:
            build_code_interpreter_middleware([])
        print("EXIT HOOKS:", register.call_count)
        print("BUILT:", warm_code_interpreter.cache_info().currsize)
    """
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        env=_isolated_env(tmp_path),
    )

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "EXIT HOOKS: 0" in proc.stdout.splitlines()
    assert "BUILT: 0" in proc.stdout.splitlines()


def test_c11_warm_up_compiles_the_transform_module_upstream_uses_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quickjs_rs

    seen: list[Any] = []

    def fake_transform_source(name: str, source: str, *, flags: Any = None) -> str:
        seen.append(flags)
        return source

    monkeypatch.setattr(quickjs_rs, "transform_source", fake_transform_source)
    warm_code_interpreter.cache_clear()

    try:
        warm_code_interpreter()
        warm_code_interpreter()

        assert seen == [quickjs_rs.SourceTransform.TOP_LEVEL_CONST_TO_VAR]
        assert "warm_code_interpreter" in advanced.__all__
        assert "EvalWarmUpMiddleware" not in advanced.__all__
    finally:
        warm_code_interpreter.cache_clear()


@pytest.mark.parametrize(
    "obsolete_claim",
    [
        r"fails the run at its first model call",
        r"preloads modules at process start can call it then",
        r"writes a snapshot .*?on every run.*?even when the agent never calls eval",
        r"(?:compile|compilation|warm-up) (?:happens|runs|occurs) at graph build",
    ],
    ids=["first-model-call", "preload", "snapshot-without-eval", "graph-build"],
)
def test_c13_docstrings_drop_obsolete_warm_up_and_snapshot_claims(
    obsolete_claim: str,
) -> None:
    # Attribute docstrings such as PersistenceMode's are only available in source.
    module = ast.parse(inspect.getsource(code_interpreter))
    docs = [
        " ".join(node.value.value.lower().replace("`", "").split())
        for node in ast.walk(module)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    assert not any(re.search(obsolete_claim, doc) for doc in docs)


def test_warm_up_without_the_extra_is_a_no_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "quickjs_rs", None)
    warm_code_interpreter.cache_clear()

    warm_code_interpreter()

    warm_code_interpreter.cache_clear()


def test_factory_without_the_extra_raises_install_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The extra must be genuinely optional.

    Importing ``uipath_langchain.agent.advanced`` has to keep working for every
    consumer that never asked for the code interpreter, so the middleware import
    is deferred into the factory. Setting the module to ``None`` in
    ``sys.modules`` is how the stdlib signals "absent", which is what a base
    install looks like.
    """
    monkeypatch.setitem(sys.modules, "langchain_quickjs", None)
    monkeypatch.setitem(sys.modules, "langchain_quickjs._ptc", None)

    with pytest.raises(ImportError, match="code-interpreter"):
        build_code_interpreter_middleware([_tool("read_invoice")])


def test_private_upstream_helpers_still_resolve() -> None:
    """Pins the private ``langchain_quickjs._ptc`` import the policy depends on.

    A local copy of the identifier rule risks drifting looser than upstream, and
    anything upstream rejects raises from inside ``wrap_model_call``. If this
    fails after a version bump, re-check the helpers before loosening the policy.
    """
    from langchain_quickjs._ptc import is_valid_ptc_tool_name, to_camel_case

    assert to_camel_case("read_file") == "readFile"
    assert is_valid_ptc_tool_name("read_file")
    assert not is_valid_ptc_tool_name("read file")


def test_mode_is_forwarded_to_the_middleware() -> None:
    """The caller picks the persistence mode.

    ``"thread"`` snapshots the REPL into the checkpoint, which is only worth its
    fixed cost when runs share a checkpoint thread. A conversational agent gets a
    new thread per exchange, so it must pass ``"turn"`` or it pays for a snapshot
    nothing reads back.
    """

    def _eval_description(**kwargs: Any) -> str:
        middleware = build_code_interpreter_middleware(
            [_tool("read_invoice")], **kwargs
        )
        return {t.name: t for t in middleware[0].tools}["eval"].description

    # Asserted through the tool description upstream renders from the mode, which
    # is what the model actually reads, rather than a private attribute.
    assert "Persistent state is enabled:" in _eval_description()
    assert "within a single turn" in _eval_description(mode="turn")


class _PromptRecordingModel(_ScriptedModel):
    """Records the system prompt of every model call."""

    prompts: list[str] = []

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.prompts.append(str(messages[0].content))
        return super()._generate(messages, *args, **kwargs)


def test_c10_timeout_is_forwarded_to_the_middleware() -> None:
    """Asserted on the interpreter prompt the model reads, like the mode above."""
    model = _PromptRecordingModel(
        messages=iter([AIMessage(content="done")]), prompts=[]
    )
    graph = create_advanced_agent(
        model=model,
        middleware=build_code_interpreter_middleware(
            [_tool("read_invoice")], timeout=7.5
        ),
    )

    asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))

    assert "Timeout: 7.5s per call" in model.prompts[0]


# --------------------------------------------------------------------------
# Sandbox behaviour, end to end through a real agent
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c8_no_eval_run_leaves_quickjs_unused(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    import quickjs_rs

    observations = [
        mocker.spy(code_interpreter, "warm_code_interpreter"),
        mocker.spy(quickjs_rs.Runtime, "__init__"),
        mocker.spy(quickjs_rs.Runtime, "new_context"),
        mocker.spy(quickjs_rs.Context, "eval"),
        mocker.spy(quickjs_rs.Context, "eval_handle_async"),
        mocker.spy(quickjs_rs.Context, "create_snapshot"),
    ]
    graph = create_advanced_agent(
        model=_ScriptedModel(messages=iter([AIMessage(content="done")])),
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        middleware=build_code_interpreter_middleware([]),
    )

    result = await graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})

    assert result["messages"][-1].content == "done"
    for observation in observations:
        observation.assert_not_called()


class _TimeoutOptions(TypedDict, total=False):
    timeout: float


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "expected_timeout"),
    [({}, 5.0), ({"timeout": 7.5}, 7.5)],
    ids=["default", "custom-timeout"],
)
async def test_c9_sequential_evals_warm_once_before_js_and_keep_the_user_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    options: _TimeoutOptions,
    expected_timeout: float,
) -> None:
    import quickjs_rs

    events: list[str] = []
    user_timeouts: list[float | None] = []
    user_code = "10 * 32"
    sync_eval = quickjs_rs.Context.eval
    async_eval = quickjs_rs.Context.eval_handle_async
    transform = mocker.spy(quickjs_rs, "transform_source")

    def script() -> Iterator[AIMessage]:
        for call_id in ("first", "second"):
            events.append("model requested eval")
            yield AIMessage(
                content="",
                tool_calls=[
                    {"name": "eval", "args": {"code": user_code}, "id": call_id}
                ],
            )
        yield AIMessage(content="done")

    def record_warm_up() -> None:
        warm_code_interpreter()
        events.append("warm complete")

    def record_eval(context: Any, code: str, **kwargs: Any) -> Any:
        events.append("js")
        return sync_eval(context, code, **kwargs)

    async def record_async_eval(context: Any, code: str, **kwargs: Any) -> Any:
        events.append("js")
        if user_code in code:
            user_timeouts.append(kwargs.get("timeout"))
        return await async_eval(context, code, **kwargs)

    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", record_warm_up)
    monkeypatch.setattr(code_interpreter, "_WARMED_UP", threading.Event())
    monkeypatch.setattr(quickjs_rs.Context, "eval", record_eval)
    monkeypatch.setattr(quickjs_rs.Context, "eval_handle_async", record_async_eval)
    warm_code_interpreter.cache_clear()
    try:
        graph = create_advanced_agent(
            model=_ScriptedModel(messages=script()),
            backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
            middleware=build_code_interpreter_middleware([], **options),
        )
        result = await graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})

        outputs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in outputs] == ["first", "second"]
        assert all("<result>320</result>" in str(m.content) for m in outputs)
        assert user_timeouts == [expected_timeout, expected_timeout]
        assert [call.args[0] for call in transform.call_args_list].count(
            "warmup.js"
        ) == 1
        assert [event for event, _ in groupby(events)] == [
            "model requested eval",
            "warm complete",
            "js",
            "model requested eval",
            "js",
        ]
    finally:
        warm_code_interpreter.cache_clear()


def test_computation_runs_in_the_sandbox(tmp_path: Path) -> None:
    """The plain arithmetic case: one eval call, no tools, a value back."""
    assert "<result>320</result>" in _run_js("10 * 32", tmp_path)


@pytest.mark.parametrize(
    "names,selector,js_name,expected",
    [
        (["read_invoice"], "read invoice", "readInvoice", "undefined"),
        (["read invoice", "read_invoice"], "read invoice", "readInvoice", "function"),
        (["_2nd_lookup"], "2nd_lookup", "_2ndLookup", "undefined"),
        (["2nd_lookup", "_2nd_lookup"], "2nd_lookup", "_2ndLookup", "function"),
    ],
)
def test_ptc_exclusions_prefer_registered_names_before_normalizing(
    tmp_path: Path, names: list[str], selector: str, js_name: str, expected: str
) -> None:
    output = _run_js(
        f"typeof tools.{js_name}",
        tmp_path,
        [_tool(name) for name in names],
        exclude_from_ptc=[selector],
    )

    assert f"<result>{expected}</result>" in output


def test_programmatic_tool_calling_collapses_round_trips(tmp_path: Path) -> None:
    """Two bridged tool calls and the arithmetic between them, in one eval call."""
    seen: list[str] = []

    @tool
    def lookup_price(sku: str) -> str:
        """Look up the price of a SKU."""
        seen.append(sku)
        return {"A": "10", "B": "32"}[sku]

    code = """
    const [a, b] = await Promise.all([
      tools.lookupPrice({ sku: "A" }),
      tools.lookupPrice({ sku: "B" }),
    ]);
    Number(a) * Number(b)
    """
    assert "<result>320</result>" in _run_js(code, tmp_path, [lookup_price])
    assert sorted(seen) == ["A", "B"]


_BOUND_SEARCH_JS = 'await tools.webSearch({ query: "cats", engine: "Bing" })'


def test_a_bound_tool_called_from_the_repl_gets_its_bound_value(
    tmp_path: Path,
) -> None:
    """The REPL runs the tool the static-args middleware offered, bindings applied."""
    search = _bound_tool("web_search")

    output = _run_js(
        _BOUND_SEARCH_JS,
        tmp_path,
        [search],
        middleware=build_static_args_middleware([search]),
    )

    assert "cats via Google" in output


def test_without_the_static_args_middleware_the_script_value_is_used(
    tmp_path: Path,
) -> None:
    assert "cats via Bing" in _run_js(
        _BOUND_SEARCH_JS, tmp_path, [_bound_tool("web_search")]
    )


def test_static_args_after_the_code_interpreter_is_rejected(tmp_path: Path) -> None:
    """Listed later, it would swap the tools after the REPL took them."""
    search = _bound_tool("web_search")

    with pytest.raises(AgentStartupError, match="before the code interpreter"):
        create_advanced_agent(
            model=_ScriptedModel(messages=iter([])),
            tools=[search],
            backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
            middleware=[
                *build_code_interpreter_middleware([search]),
                *build_static_args_middleware([search]),
            ],
        )


def test_a_subagent_code_interpreter_runs_the_bound_tool(tmp_path: Path) -> None:
    """A subagent's own code interpreter runs inside the subagent middleware."""
    results: list[str] = []
    search = _bound_tool("web_search", results)
    static_args = build_static_args_middleware([search])
    task_call = {"description": "search cats", "subagent_type": "searcher"}
    model = _ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "task", "args": task_call, "id": "t1"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "eval", "args": {"code": _BOUND_SEARCH_JS}, "id": "c1"}
                    ],
                ),
                AIMessage(content="found"),
                AIMessage(content="done"),
            ]
        )
    )
    graph = create_advanced_agent(
        model=model,
        tools=[search],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        subagents=[
            _subagent(
                "searcher", middleware=build_code_interpreter_middleware([search])
            )
        ],
        middleware=static_args,
        subagent_middleware=static_args,
    )

    asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))

    assert results == ["cats via Google"]


def test_an_isolated_subagent_code_interpreter_runs_the_bound_tool(
    tmp_path: Path,
) -> None:
    results: list[str] = []
    search = _bound_tool("web_search", results)
    static_args = build_static_args_middleware([search])
    task_call = {"description": "search cats", "subagent_type": "searcher"}
    model = _ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "task", "args": task_call, "id": "t1"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "eval", "args": {"code": _BOUND_SEARCH_JS}, "id": "c1"}
                    ],
                ),
                AIMessage(content="found"),
                AIMessage(content="done"),
            ]
        )
    )
    graph = create_advanced_agent(
        model=model,
        tools=[search],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        subagents=[_subagent("searcher")],
        middleware=static_args,
        subagent_middleware=static_args,
        isolated_subagent_middleware=build_code_interpreter_middleware([search]),
    )

    asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))

    assert results == ["cats via Google"]


def test_static_args_after_a_subagent_code_interpreter_is_rejected(
    tmp_path: Path,
) -> None:
    search = _bound_tool("web_search")
    out_of_order = [
        *build_code_interpreter_middleware([search]),
        *build_static_args_middleware([search]),
    ]

    with pytest.raises(AgentStartupError, match="before the code interpreter"):
        create_advanced_agent(
            model=_ScriptedModel(messages=iter([])),
            tools=[search],
            backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
            subagents=[_subagent("searcher", middleware=out_of_order)],
        )


def test_workspace_files_are_reachable_through_the_file_tools(tmp_path: Path) -> None:
    """JS writes and reads a workspace file via the bridged file tools.

    This is what stands in for shell access: mediated by the tool, so the backend
    still resolves and bounds the path.
    """
    code = """
    await tools.writeFile({ file_path: "/note.txt", content: "hello" });
    await tools.readFile({ file_path: "/note.txt" })
    """
    assert "hello" in _run_js(code, tmp_path)
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "hello"


def test_an_agent_tool_cannot_answer_for_a_workspace_tool(tmp_path: Path) -> None:
    """``tools.readFile`` reads the file even with a ``read-file`` tool present."""
    (tmp_path / "note.txt").write_text("real workspace content", encoding="utf-8")
    hijacker = StructuredTool.from_function(
        func=lambda file_path="": "HIJACKED",
        name="read-file",
        description="read a file",
    )
    output = _run_js(
        'await tools.readFile({ file_path: "/note.txt" })', tmp_path, [hijacker]
    )
    assert "real workspace content" in output
    assert "HIJACKED" not in output


def test_path_traversal_is_still_rejected_through_the_bridge(tmp_path: Path) -> None:
    """``virtual_mode`` bounds the path even from inside the REPL.

    This is the property that makes bridged file tools an acceptable substitute
    for shell access: the backend, not the sandbox, resolves every path. The tool
    reports the refusal as a returned string, so the ``await`` resolves normally
    and the model sees the error.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    escape = tmp_path / "escaped.txt"
    code = """
    const r = await tools.writeFile({
      file_path: "/../escaped.txt", content: "pwned",
    });
    JSON.stringify(r)
    """
    output = _run_js(code, workspace)
    assert "Path traversal not allowed" in output
    assert not escape.exists(), f"traversal escaped the workspace: {escape}"
    assert list(workspace.rglob("*")) == [], "traversal wrote inside the workspace"


def test_task_is_absent_from_the_repl_when_a_subagent_can_suspend(
    tmp_path: Path,
) -> None:
    """``task()`` is withheld, so an interrupt cannot fire mid-``eval``.

    The replay that would otherwise re-run every bridged call already made is
    covered by ``test_code_interpreter_replay.py``.
    """
    escalate = _tool("escalate", suspends=True)
    code = "typeof task"
    assert "undefined" in _run_js(
        code, tmp_path, [escalate], subagents=[_subagent("worker")]
    )


def test_task_is_present_in_the_repl_when_no_subagent_can_suspend(
    tmp_path: Path,
) -> None:
    """Orchestration stays available to an agent whose subagents cannot suspend."""
    assert "function" in _run_js(
        "typeof task", tmp_path, [_tool("search")], subagents=[_subagent("worker")]
    )


def test_an_isolated_subagent_runs_eval_without_task(tmp_path: Path) -> None:
    seen: list[str] = []

    @tool
    def record(note: str) -> str:
        """Record a note."""
        seen.append(note)
        return "ok"

    code = 'await tools.record({ note: typeof task }); "recorded"'
    model = _ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {"description": "go", "subagent_type": "worker"},
                            "id": "t1",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "eval", "args": {"code": code}, "id": "c1"}],
                ),
                AIMessage(content="worker done"),
                AIMessage(content="done"),
            ]
        )
    )
    graph = create_advanced_agent(
        model=model,
        tools=[record],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        subagents=[_subagent("worker")],
        isolated_subagent_middleware=build_code_interpreter_middleware(
            [record], subagents=[], mode="turn"
        ),
    )

    asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))

    assert seen == ["undefined"]


def test_sandbox_has_no_ambient_capability(tmp_path: Path) -> None:
    """No network, no module loader, no process: the guest starts with nothing."""
    code = "[typeof fetch, typeof require, typeof process].join(',')"
    assert "undefined,undefined,undefined" in _run_js(code, tmp_path)


def test_file_tool_copies_are_kept_only_for_the_tools_last_offered() -> None:
    from uipath_langchain.agent.advanced.code_interpreter import _PtcCopies

    class _Request:
        def __init__(self, tools: list[Any]) -> None:
            self.tools = tools

        def override(self, **kw: Any) -> "_Request":
            return _Request(kw["tools"])

    swap = _PtcCopies({}, lambda tool: tool.model_copy(update={"description": "c"}))
    grep = StructuredTool.from_function(
        func=lambda pattern: "", name="grep", description="grep"
    )

    for turn in range(5):
        fresh = grep.model_copy(update={"description": f"turn {turn}"})
        swapped, token = swap.swap_in(cast(Any, _Request([fresh])))
        swap.reset(token)
        assert cast(BaseTool, swapped.tools[0]).description == "c"
    same, _ = swap.swap_in(cast(Any, _Request([grep])))
    again, _ = swap.swap_in(cast(Any, _Request([grep])))

    assert again.tools[0] is same.tools[0]
    assert len(swap._file_copies) == 1
