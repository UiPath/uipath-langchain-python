"""The QuickJS code interpreter for advanced agents, and what it may call.

``CodeInterpreterMiddleware`` adds one ``eval`` tool: a persistent JavaScript REPL
in a WASM guest (QuickJS-ng under wasmtime). It serves three purposes in a single
tool call -- computation, programmatic tool calling (PTC), and subagent
orchestration through the top-level ``task()`` global.

The guest has no ambient capability: no network, no filesystem, no ``fetch``, no
``require``, no timers. Everything it can reach arrives through the ``ptc``
allowlist, which makes that allowlist the entire security surface of the feature.
It is derived here rather than configured, because the rule that governs it is a
property of our tools (see :data:`SUSPENDS_RUN`) and not of any one consumer.

Requires the ``code-interpreter`` extra::

    uv add "uipath-langchain[code-interpreter]"
"""

import asyncio
import functools
import logging
import threading
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextvars import ContextVar, Token
from typing import Any, Literal, get_args

from deepagents import CompiledSubAgent, FsToolName, SubAgent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from uipath_langchain._utils.durable_interrupt import suspends_run
from uipath_langchain.agent.tools.static_args import ToolWithBoundArguments
from uipath_langchain.agent.tools.utils import sanitize_tool_name

logger = logging.getLogger(__name__)

_MISSING_EXTRA = (
    "The code interpreter needs the 'code-interpreter' extra. Install it with "
    '`uv add "uipath-langchain[code-interpreter]"` (or `pip install '
    '"uipath-langchain[code-interpreter]"`).'
)

# ``FilesystemMiddleware`` adds these after we are handed the tool list, so their
# names have to be supplied rather than read off ``tools``. Upstream matches a
# ``ptc`` name against the live tool list and ignores one that is absent, so
# listing the whole literal exposes exactly the tools the backend supports:
# ``execute`` only for a ``SandboxBackendProtocol`` backend, which ours is not.
PTC_FILESYSTEM_TOOLS: tuple[str, ...] = get_args(FsToolName)

_RESERVED_TOOL_NAMES = frozenset({"task"})

# Upstream's default ``tool_name``; the factory does not override it.
EVAL_TOOL_NAME = "eval"

_WARM_UP_LOCK = threading.Lock()
_WARMED_UP = threading.Event()

# Subagent spec keys that make deepagents interrupt without a stamped tool.
_SUBAGENT_INTERRUPT_KEYS = ("interrupt_on", "permissions", "middleware")

PersistenceMode = Literal["thread", "turn", "call"]
"""How long the REPL keeps state. Mirrors ``langchain_quickjs.PersistenceMode``
rather than importing ``langchain_quickjs.middleware.PersistenceMode``, so this
module imports without the optional extra.

``"thread"`` writes a snapshot of the interpreter's memory into the checkpoint at
the end of every run that called ``eval``, measured at ~1.25 MB. The other two
write nothing.
"""

# Per-eval wall clock. The REPL is for orchestration and arithmetic, not long
# computation, and a bridged tool call does not consume it.
DEFAULT_EVAL_TIMEOUT_SECONDS = 5.0

SINGLE_IN_FLIGHT_NOTE = (
    " Only one eval may run at a time: they share one interpreter and its state, "
    "so a second call issued in the same turn fails instead of queueing. Put the "
    "work in one call and use `await Promise.all([...])` to parallelise inside it."
)
"""Appended to the ``eval`` tool description by the factory.

Upstream renders that description from the persistence mode and offers no
override, and the single-in-flight rule is not in it. It is also not expressible
as a tool schema field: ``parallel_tool_calls`` is a request-level switch in both
the OpenAI and Anthropic APIs, so a model that is not told batches two ``eval``
calls and loses a turn to ``ConcurrentEvalError``.
"""


def ptc_tool_names(tools: Sequence[BaseTool]) -> list[str]:
    """Names of the agent tools that may be called from inside the REPL.

    Three exclusions, each for a different reason:

    - **Tools that suspend the run.** One raising ``GraphInterrupt`` never returns
      a value into the JS ``await``. Worse, the node is replayed from its
      checkpoint on resume, so the ``eval`` re-runs from the top and every bridged
      call made before the interrupt fires a second time. Upstream also documents
      that PTC bridges bypass ``interrupt_on`` approval hooks, so an escalation
      reached this way would skip its own approval.
    - **Names that cannot be JavaScript identifiers.** A tool name is caller
      supplied and may hold spaces, dots or non-ASCII characters. Upstream raises
      ``ValueError`` for those from inside ``wrap_model_call``, faulting the run
      mid-turn, so they are dropped here instead.
    - **camelCase collisions.** ``get_invoice`` and ``get-invoice`` both become
      ``getInvoice``, and upstream dedupes by tool name rather than camel name
      while binding by camel name last-wins, so one of the two silently answers
      for both and which one depends on tool order. Every member of a colliding
      group is dropped, including a group formed against
      :data:`PTC_FILESYSTEM_TOOLS`: a tool named ``read-file`` would otherwise
      take over the ``tools.readFile`` the REPL prompt documents as the
      workspace reader.

    An excluded tool stays fully available as an ordinary tool call, so exclusion
    costs a model round trip, never a capability.

    A tool with configured argument bindings is not excluded: the REPL runs the
    tools of the model request it receives, and
    :class:`~uipath_langchain.agent.advanced.static_args.StaticArgsMiddleware`
    listed ahead of the code interpreter swaps in tools that apply the bindings.
    """
    is_valid, to_camel = _name_validators()

    eligible: list[BaseTool] = []
    for tool in tools:
        if tool.name in _RESERVED_TOOL_NAMES:
            continue
        if suspends_run(tool):
            logger.debug("Tool %r withheld from PTC: it suspends the run", tool.name)
            continue
        if not is_valid(tool.name):
            logger.info(
                "Tool %r withheld from PTC: %r is not a valid JavaScript identifier",
                tool.name,
                to_camel(tool.name),
            )
            continue
        eligible.append(tool)

    return [
        t.name
        for t in _without_camel_collisions(
            eligible, to_camel, reserved={to_camel(n) for n in PTC_FILESYSTEM_TOOLS}
        )
    ]


def subagent_dispatch_is_replay_safe(
    subagents: Sequence[SubAgent | CompiledSubAgent] | None,
    shared_tools: Sequence[BaseTool],
) -> bool:
    """Whether ``task()`` can be offered inside the REPL.

    An interrupt raised while an ``eval`` is still running replays the whole
    ``eval`` on resume, re-running every bridged call it already made. Excluding
    suspending tools from ``ptc`` closes the direct route, but ``task()`` reaches a
    subagent's tools through a path that allowlist does not cover, so a subagent
    that can suspend reopens it.

    Withholding ``task()`` costs single-turn orchestration, not subagent dispatch:
    ``task`` stays an ordinary tool, where the interrupt checkpoints correctly.

    ``None`` means no subagents were configured, so the implicit
    ``general-purpose`` one is dispatched to. An empty list means the agent has
    no subagents and no ``task`` tool, so there is nothing to dispatch to.

    A subagent inherits ``shared_tools`` unless its spec declares ``tools``, and
    the implicit general-purpose subagent inherits them too, so a suspending tool
    on the main agent withholds dispatch on its own. A
    ``CompiledSubAgent`` brings a graph whose tools cannot be read, so it counts
    against dispatch rather than being assumed safe.

    :data:`SUSPENDS_RUN` only marks our own tools, so it does not see the HITL
    deepagents builds from a spec: ``interrupt_on`` becomes a
    ``HumanInTheLoopMiddleware``, ``permissions`` folds into ``interrupt_on``, and
    ``middleware`` can carry one directly. Each of those interrupts with no
    stamped tool involved, so declaring any of them withholds dispatch too.
    """
    if subagents is not None and not subagents:
        logger.info("task() withheld from the REPL: no subagents are configured")
        return False
    if any(suspends_run(tool) for tool in shared_tools):
        return False
    for spec in subagents or ():
        name = spec.get("name", "<unnamed>")
        if "runnable" in spec:
            logger.info(
                "task() withheld from the REPL: subagent %r is precompiled, so its "
                "tools cannot be checked for run suspension",
                name,
            )
            return False
        if any(spec.get(key) for key in _SUBAGENT_INTERRUPT_KEYS):
            logger.info(
                "task() withheld from the REPL: subagent %r declares its own "
                "human-in-the-loop configuration",
                name,
            )
            return False
        if any(suspends_run(tool) for tool in spec.get("tools", ())):
            logger.info(
                "task() withheld from the REPL: subagent %r holds a tool that "
                "suspends the run",
                name,
            )
            return False
    return True


def build_code_interpreter_middleware(
    tools: Sequence[BaseTool],
    *,
    subagents: Sequence[SubAgent | CompiledSubAgent] | None = None,
    mode: PersistenceMode = "thread",
    timeout: float = DEFAULT_EVAL_TIMEOUT_SECONDS,
    exclude_from_ptc: Collection[str] = (),
    ptc_tool_wrapper: Callable[[BaseTool], BaseTool] | None = None,
    subagents_can_suspend: bool = False,
) -> list[AgentMiddleware[Any, Any]]:
    """The code-interpreter middleware for ``tools``, ready to pass as ``middleware``.

    Returned as a list so a caller can splice it into a middleware sequence
    without branching. It ends with :class:`EvalWarmUpMiddleware`, which compiles
    the sandbox on the first ``eval`` call rather than here.

    Args:
        tools: The agent's tools. Eligible ones become callable from the REPL.
        mode: How long the REPL keeps state; see :data:`PersistenceMode`. A
            caller whose runs do not share a checkpoint thread should pass
            ``"turn"``, since ``"thread"`` would pay the snapshot cost per run
            and never read it back.
        subagents: The agent's subagent specs, or ``None`` for the implicit
            ``general-purpose`` one. Whether ``task()`` is offered inside the
            REPL is derived from them; see
            :func:`subagent_dispatch_is_replay_safe`.
        timeout: Per-eval wall clock in seconds.
        exclude_from_ptc: Tool names to withhold from the REPL. Exact registered
            names take precedence over normalized matches.
        ptc_tool_wrapper: Maps each exposed tool, the file tools included, to the
            object the REPL calls, on each turn the tool is offered; a tool
            returned unchanged is called as it is.
        subagents_can_suspend: Whether something other than a tool, such as
            subagent middleware, can suspend a subagent; withholds ``task()``.

    A :class:`~uipath_langchain.agent.advanced.static_args.StaticArgsMiddleware`
    must come before the returned middleware, so that bound tools called from the
    REPL get their bound values; the graph builders reject the reverse order.

    Raises:
        ImportError: If the ``code-interpreter`` extra is not installed.
    """
    middleware_cls = _code_interpreter_middleware_cls()
    by_name = {tool.name: tool for tool in tools}
    aliases = {
        sanitize_tool_name(name) for name in exclude_from_ptc if name not in by_name
    }
    exposed = [
        name
        for name in ptc_tool_names(tools)
        if name not in exclude_from_ptc and sanitize_tool_name(name) not in aliases
    ]
    copies: dict[str, BaseTool] = {}
    if ptc_tool_wrapper is not None:
        for name in exposed:
            wrapped = ptc_tool_wrapper(by_name[name])
            if wrapped is not by_name[name]:
                copies[name] = wrapped
    dispatch = not subagents_can_suspend and subagent_dispatch_is_replay_safe(
        subagents, tools
    )
    logger.info(
        "Code interpreter enabled: %d of %d agent tools exposed for PTC, "
        "task() %s in the REPL",
        len(exposed),
        len(tools),
        "offered" if dispatch else "withheld",
    )
    middleware = middleware_cls(
        ptc=[*exposed, *PTC_FILESYSTEM_TOOLS],
        mode=mode,
        subagents=dispatch,
        timeout=timeout,
    )
    _append_single_in_flight_note(middleware)
    if ptc_tool_wrapper is None:
        return [middleware, EvalWarmUpMiddleware()]
    swap = _PtcCopies(copies, ptc_tool_wrapper)
    return [_SwapIn(swap), middleware, _SwapOut(swap), EvalWarmUpMiddleware()]


class _PtcCopies:
    """The copies the REPL calls in place of the offered tools, and what they replaced.

    A tool with argument bindings is offered as a wrapper that applies them; the
    copy goes inside it, so the copy sees the bound values the tool receives. The
    file tools, which the agent adds on its own, are wrapped when offered; only the
    copies of the ones last offered are kept.
    """

    def __init__(
        self,
        copies: Mapping[str, BaseTool],
        wrapper: Callable[[BaseTool], BaseTool],
    ) -> None:
        self._copies = dict(copies)
        self._wrapper = wrapper
        self._file_copies: dict[int, tuple[BaseTool, BaseTool]] = {}
        self._replaced: ContextVar[dict[int, tuple[BaseTool, Any]] | None] = ContextVar(
            f"uipath_ptc_replaced_{id(self)}", default=None
        )

    def _file_copy_of(
        self, tool: Any, kept: dict[int, tuple[BaseTool, BaseTool]]
    ) -> Any:
        if not isinstance(tool, BaseTool) or tool.name not in PTC_FILESYSTEM_TOOLS:
            return tool
        cached = self._file_copies.get(id(tool))
        if cached is None or cached[0] is not tool:
            cached = (tool, self._wrapper(tool))
        kept[id(tool)] = cached
        return cached[1]

    def _copy_of(self, tool: Any, kept: dict[int, tuple[BaseTool, BaseTool]]) -> Any:
        copy = self._copies.get(getattr(tool, "name", ""))
        if copy is None:
            return self._file_copy_of(tool, kept)
        if isinstance(tool, ToolWithBoundArguments):
            return tool.with_original(copy)
        return copy

    def swap_in(
        self, request: ModelRequest[Any]
    ) -> tuple[ModelRequest[Any], Token[Any]]:
        replaced: dict[int, tuple[BaseTool, Any]] = {}
        kept: dict[int, tuple[BaseTool, BaseTool]] = {}
        tools = []
        for tool in request.tools:
            copy = self._copy_of(tool, kept)
            if copy is not tool:
                replaced[id(copy)] = (copy, tool)
            tools.append(copy)
        self._file_copies = kept
        return request.override(tools=tools), self._replaced.set(replaced)

    def reset(self, token: Token[Any]) -> None:
        self._replaced.reset(token)

    def swap_out(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        replaced = self._replaced.get() or {}
        return request.override(
            tools=[_restored(tool, replaced) for tool in request.tools]
        )


def _restored(tool: Any, replaced: Mapping[int, tuple[BaseTool, Any]]) -> Any:
    """The tool ``tool`` replaced, or ``tool`` when it replaced none."""
    entry = replaced.get(id(tool))
    return entry[1] if entry is not None and entry[0] is tool else tool


class _SwapIn(AgentMiddleware[Any, Any]):
    """Hands the code interpreter the copies of the tools offered on this turn."""

    def __init__(self, swap: _PtcCopies) -> None:
        self._swap = swap

    @property
    def name(self) -> str:
        """The middleware's name."""
        return "uipath_ptc_copies_in"

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Call the model with the copies swapped in."""
        swapped, token = self._swap.swap_in(request)
        try:
            return handler(swapped)
        finally:
            self._swap.reset(token)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Call the model with the copies swapped in."""
        swapped, token = self._swap.swap_in(request)
        try:
            return await handler(swapped)
        finally:
            self._swap.reset(token)


class _SwapOut(AgentMiddleware[Any, Any]):
    """Gives the model back exactly the tools the copies replaced."""

    def __init__(self, swap: _PtcCopies) -> None:
        self._swap = swap

    @property
    def name(self) -> str:
        """The middleware's name."""
        return "uipath_ptc_copies_out"

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Call the model with the replaced tools restored."""
        return handler(self._swap.swap_out(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Call the model with the replaced tools restored."""
        return await handler(self._swap.swap_out(request))


class EvalWarmUpMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Compile the sandbox right before an ``eval`` call, outside its deadline.

    Every JavaScript evaluation of the interpreter runs inside the ``eval`` tool,
    so an agent that never calls it never pays the compile. Overlapping first
    calls share one compile, and later calls skip the warm-up. Other tools pass
    straight through.
    """

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        if _needs_warm_up(request):
            _warm_up_once()
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        if _needs_warm_up(request):
            await asyncio.to_thread(_warm_up_once)
        return await handler(request)


def _needs_warm_up(request: ToolCallRequest) -> bool:
    return request.tool_call["name"] == EVAL_TOOL_NAME and not _WARMED_UP.is_set()


def _warm_up_once() -> None:
    with _WARM_UP_LOCK:
        warm_code_interpreter()
    _WARMED_UP.set()


@functools.cache
def warm_code_interpreter() -> None:
    """Compile the interpreter's WebAssembly modules before any eval deadline is armed.

    quickjs_rs compiles its source-transform module lazily, inside the first JS
    evaluation of the process, and that evaluation runs under the same per-call
    deadline as user code. On a CPU-starved instance the compile alone can outlast
    the deadline and fail the ``eval``. The compiled modules are cached for the life
    of the process, so one call serves every REPL built afterwards.
    :class:`EvalWarmUpMiddleware` calls it before ``eval`` calls until one warm-up
    succeeds. Without the ``code-interpreter`` extra it does nothing.
    """
    try:
        from quickjs_rs import Runtime, SourceTransform, transform_source
    except ImportError:
        return
    transform_source(
        "warmup.js", "const x = 1;", flags=SourceTransform.TOP_LEVEL_CONST_TO_VAR
    )
    runtime = Runtime()
    try:
        runtime.new_context().close()
    finally:
        runtime.close()


def _append_single_in_flight_note(middleware: Any) -> None:
    """Tell the model the REPL takes one call at a time.

    Mutates the description of the tool this factory just built, rather than the
    class, so no other consumer of ``langchain_quickjs`` is affected. A rendering
    change upstream drops the note rather than corrupting it, which the factory
    test catches.
    """
    for tool in getattr(middleware, "tools", ()):
        if tool.name == EVAL_TOOL_NAME:
            tool.description = tool.description.rstrip() + SINGLE_IN_FLIGHT_NOTE
            return
    logger.warning(
        "Code interpreter: no %r tool to annotate, so the model is not told that "
        "only one eval may be in flight",
        EVAL_TOOL_NAME,
    )


def _without_camel_collisions(
    tools: Iterable[BaseTool], to_camel: Any, reserved: set[str]
) -> list[BaseTool]:
    """Drop every tool whose camelCase name is not uniquely its own."""
    by_camel: dict[str, list[BaseTool]] = {}
    for tool in tools:
        by_camel.setdefault(to_camel(tool.name), []).append(tool)

    kept: list[BaseTool] = []
    for camel, group in by_camel.items():
        if camel in reserved:
            logger.warning(
                "Tools %s withheld from PTC: %r is a workspace tool",
                [t.name for t in group],
                camel,
            )
            continue
        if len(group) > 1:
            logger.warning(
                "Tools %s withheld from PTC: their names all map to %r",
                [t.name for t in group],
                camel,
            )
            continue
        kept.append(group[0])
    return kept


def is_code_interpreter_middleware(middleware: AgentMiddleware[Any, Any]) -> bool:
    """Whether ``middleware`` is the code interpreter's, or hands it its tools."""
    if isinstance(middleware, _SwapIn):
        return True
    try:
        middleware_cls = _code_interpreter_middleware_cls()
    except ImportError:
        return False
    return isinstance(middleware, middleware_cls)


def _code_interpreter_middleware_cls() -> Any:
    """Import ``CodeInterpreterMiddleware``, or raise with install guidance."""
    try:
        from langchain_quickjs import CodeInterpreterMiddleware
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ImportError(_MISSING_EXTRA) from exc
    return CodeInterpreterMiddleware


def _name_validators() -> tuple[Any, Any]:
    """Upstream's identifier rule and camelCase conversion.

    Taken from ``langchain_quickjs._ptc`` rather than reimplemented: a local copy
    risks drifting *looser* than upstream, and anything upstream rejects raises
    from inside ``wrap_model_call``, faulting the run rather than degrading. The
    import is pinned by ``tests/agent/advanced/test_code_interpreter.py``.
    """
    try:
        from langchain_quickjs._ptc import is_valid_ptc_tool_name, to_camel_case
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ImportError(_MISSING_EXTRA) from exc
    return is_valid_ptc_tool_name, to_camel_case
