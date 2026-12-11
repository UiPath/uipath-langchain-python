"""Tool-scope guardrails for tools called from the code sandbox (``eval``).

The sandbox bridge calls ``tool.arun`` directly, so no ``wrap_tool_call`` hook runs
for a tool called from code. A tool whose Tool-scope guardrails only Log or Block
goes into the sandbox as a guarded copy, which runs the main agent's tool hooks
around the real tool, in the agent's order. A tool with an Escalate guardrail
stays out of the sandbox: an escalation would suspend inside ``eval``, and the
resume replays the whole ``eval``.

The JavaScript can catch a Block, so :class:`SandboxGuardrailLatch` latches it for
the rest of the ``eval``: no tool, guarded or not, and no ``task()`` starts after
it, and ``eval`` raises it in place of its result, whatever the code did with the
error, so the ``eval`` tool run fails and the run ends.
The latch travels in the ``eval``'s own runtime, which the bridge reads; every tool
the sandbox calls is a copy that checks it.
"""

import functools
import json
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from uipath.platform.guardrails import GuardrailBlockException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.guardrails.middlewares._utils import convert_block_exception

from ..code_interpreter import EVAL_TOOL_NAME

_Handler = Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
_Hook = Callable[[ToolCallRequest, _Handler], Awaitable[ToolMessage | Command[Any]]]

# Dunder, so a checkpoint doesn't record it in its metadata.
_SCOPE_KEY = "__uipath_sandbox_scope"
_TASK_TOOL_NAME = "task"

_GUARDRAIL_CODES = frozenset(
    AgentRuntimeError.full_code(code)
    for code in (
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
    )
)


@dataclass
class _EvalScope:
    """The running ``eval`` call: what the copies build a tool request from."""

    state: Any
    runtime: ToolRuntime
    blocked: AgentRuntimeError | None = None

    def latch(self, error: AgentRuntimeError) -> AgentRuntimeError:
        if self.blocked is None:
            self.blocked = error
        return self.blocked

    def ensure_open(self, name: str) -> None:
        if self.blocked is not None:
            raise _refused(name, self.blocked)


def _scope_of(config: RunnableConfig | None) -> _EvalScope | None:
    scope = ((config or {}).get("configurable") or {}).get(_SCOPE_KEY)
    return scope if isinstance(scope, _EvalScope) else None


def _as_block(exc: BaseException) -> AgentRuntimeError | None:
    if isinstance(exc, GuardrailBlockException):
        return convert_block_exception(exc)
    if isinstance(exc, AgentRuntimeError) and exc.error_info.code in _GUARDRAIL_CODES:
        return exc
    return None


def _tool_hooks(middleware: Sequence[AgentMiddleware[Any, Any]]) -> list[_Hook]:
    """The tool hooks in ``middleware``, selected as ``create_agent`` selects them."""
    return [
        m.awrap_tool_call
        for m in middleware
        if m.__class__.awrap_tool_call is not AgentMiddleware.awrap_tool_call
        or m.__class__.wrap_tool_call is not AgentMiddleware.wrap_tool_call
    ]


def _chain(hooks: Sequence[_Hook], handler: _Handler) -> _Handler:
    """Compose the hooks around ``handler``, the first outermost."""
    for hook in reversed(hooks):

        async def _wrapped(
            request: ToolCallRequest, _hook: _Hook = hook, _next: _Handler = handler
        ) -> ToolMessage | Command[Any]:
            return await _hook(request, _next)

        handler = _wrapped
    return handler


def _sandbox_error(name: str, detail: str) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
        title=f"Tool [{name}] could not be checked in the code sandbox",
        detail=detail,
        category=UiPathErrorCategory.SYSTEM,
    )


def _refused(name: str, blocked: AgentRuntimeError) -> AgentRuntimeError:
    error = AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        title=f"Tool [{name}] was not run",
        detail="A guardrail blocked an earlier call in this eval.",
        category=UiPathErrorCategory.USER,
    )
    error.__cause__ = blocked
    return error


def _inject_runtime_args(
    tool: BaseTool, args: dict[str, Any], runtime: ToolRuntime, call_id: str
) -> dict[str, Any]:
    """Add the injected arguments (``ToolRuntime``, state, store) the bridge would."""
    from langchain_quickjs._ptc import inject_tool_args

    return inject_tool_args(tool, args, runtime, call_id)


def _uses_injected_call_id(tool: BaseTool) -> bool:
    from langchain_quickjs._ptc import uses_injected_tool_call_id

    return uses_injected_tool_call_id(tool)


def _as_tool_message(
    output: Any, call_id: str, name: str
) -> ToolMessage | Command[Any]:
    """``output`` as the hooks expect a tool result."""
    if isinstance(output, (ToolMessage, Command)):
        return output
    content = output if isinstance(output, (str, list)) else _stringify(output)
    return ToolMessage(content=content, tool_call_id=call_id, name=name)


def _in_output_shape(result: ToolMessage, output: Any) -> Any:
    """A changed result as the object the tool returned, when it returned one."""
    if isinstance(output, (str, list, ToolMessage, Command)) or not isinstance(
        result.content, str
    ):
        return result
    try:
        return json.loads(result.content)
    except ValueError:
        return result


def _raise_latched(scope: _EvalScope, block: AgentRuntimeError, exc: Exception) -> None:
    latched = scope.latch(block)
    if latched is exc:
        raise exc
    raise latched from exc


def _stringify(output: Any) -> str:
    try:
        return json.dumps(output, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(output)


class _GuardedSandboxTool(BaseTool):
    """A tool as the sandbox sees it, with its Tool-scope guardrails around it.

    It overrides ``arun`` and opens no run of its own: the real tool's run, tagged
    with the call id the checks saw, is the call's only tool span, as for a tool
    the model calls. The real tool runs as the bridge runs it, so the code gets its
    native result unless a check changed it.
    """

    inner: BaseTool
    hooks: list[Any]

    async def arun(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        config = cast(RunnableConfig, kwargs.get("config") or {})
        scope = _scope_of(config)
        if scope is None:
            raise _sandbox_error(
                self.name,
                "No async eval call is running: checked tools run only in an "
                "async eval, and a sync eval isn't supported.",
            )
        scope.ensure_open(self.name)
        call_id = f"ptc_{self.name}_{uuid.uuid4().hex[:8]}"
        request = ToolCallRequest(
            tool_call={
                "name": self.inner.name,
                "args": dict(tool_input) if isinstance(tool_input, dict) else {},
                "id": call_id,
                "type": "tool_call",
            },
            tool=self.inner,
            state=scope.state,
            runtime=scope.runtime,
        )
        callbacks = kwargs.get("callbacks")
        inner_config: RunnableConfig = {
            **config,
            "callbacks": callbacks
            if callbacks is not None
            else config.get("callbacks"),
        }

        unchanged: dict[str, Any] = {}

        async def _execute(req: ToolCallRequest) -> ToolMessage | Command[Any]:
            args = _inject_runtime_args(
                self.inner, dict(req.tool_call["args"]), scope.runtime, call_id
            )
            output = await self.inner.arun(
                args,
                callbacks=inner_config.get("callbacks"),
                metadata={"_call_id": call_id},
                config=inner_config,
                tool_call_id=call_id if _uses_injected_call_id(self.inner) else None,
            )
            message = _as_tool_message(output, call_id, self.inner.name)
            unchanged["message"], unchanged["output"] = message, output
            return message

        try:
            result = await _chain(self.hooks, _execute)(request)
        except GraphBubbleUp as exc:
            # Tools with an Escalate guardrail are kept out of the sandbox; a
            # suspend here would replay the whole eval on resume.
            raise scope.latch(
                _sandbox_error(
                    self.name, "A check tried to suspend the run inside eval."
                )
            ) from exc
        except Exception as exc:
            if (block := _as_block(exc)) is not None:
                _raise_latched(scope, block, exc)
            raise
        if isinstance(result, Command):
            raise scope.latch(
                _sandbox_error(
                    self.name, "A check deferred an action, which eval can't carry."
                )
            )
        if result is unchanged.get("message"):
            return unchanged["output"]
        if "output" in unchanged:
            return _in_output_shape(result, unchanged["output"])
        return result

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise _sandbox_error(self.name, "Checked tools run only in an async eval.")


class _SandboxTask(BaseTool):
    """The ``task`` tool as ``task()`` in the sandbox calls it, behind the latch."""

    inner: BaseTool
    scope: Any

    async def arun(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        self.scope.ensure_open(self.name)
        try:
            return await self.inner.arun(tool_input, *args, **kwargs)
        except Exception as exc:
            if (block := _as_block(exc)) is not None:
                _raise_latched(self.scope, block, exc)
            raise

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise _sandbox_error(self.name, "task() runs only in an async eval.")


class _LatchedSandboxTool(BaseTool):
    """A tool as the sandbox sees it without a guardrail: refused after a Block.

    It opens no run of its own and passes the bridge's call through as it is. It
    keeps the tool's schema and function, so the bridge injects the same arguments.
    """

    inner: BaseTool
    func: Any = None
    coroutine: Any = None

    async def arun(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        if (scope := _scope_of(kwargs.get("config"))) is not None:
            scope.ensure_open(self.name)
        return await self.inner.arun(tool_input, *args, **kwargs)

    def run(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        if (scope := _scope_of(kwargs.get("config"))) is not None:
            scope.ensure_open(self.name)
        return self.inner.run(tool_input, *args, **kwargs)

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise _sandbox_error(self.name, "Called outside the sandbox bridge.")


def latched_sandbox_tool(tool: BaseTool) -> BaseTool:
    """A copy of ``tool`` that ``eval`` can't start once it latched a Block."""
    return _LatchedSandboxTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema or tool.get_input_schema(),
        return_direct=tool.return_direct,
        response_format=tool.response_format,
        metadata=tool.metadata,
        tags=tool.tags,
        extras=tool.extras,
        inner=tool,
        func=getattr(tool, "func", None),
        coroutine=getattr(tool, "coroutine", None),
    )


def guarded_sandbox_tool(
    tool: BaseTool, middleware: Sequence[AgentMiddleware[Any, Any]]
) -> BaseTool:
    """A copy of ``tool`` that runs the tool hooks in ``middleware`` around it."""
    return _GuardedSandboxTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.tool_call_schema,
        metadata=tool.metadata,
        tags=tool.tags,
        inner=tool,
        hooks=_tool_hooks(middleware),
    )


def _sandbox_runtime(runtime: ToolRuntime, scope: _EvalScope) -> ToolRuntime:
    """``runtime`` with the latch in it, for the bridge to call tools with."""
    config = runtime.config or {}
    sandbox_config: RunnableConfig = {
        **config,
        "configurable": {**(config.get("configurable") or {}), _SCOPE_KEY: scope},
    }
    tools = [
        _SandboxTask(
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            inner=tool,
            scope=scope,
        )
        if tool.name == _TASK_TOOL_NAME
        else tool
        for tool in runtime.tools
    ]
    return replace(runtime, config=sandbox_config, tools=tools)


def _raising_latched(tool: BaseTool | None, scope: _EvalScope) -> BaseTool | None:
    """``eval`` raising the latched Block in place of its result, inside its run."""
    coroutine = getattr(tool, "coroutine", None)
    if not isinstance(tool, StructuredTool) or coroutine is None:
        return tool

    @functools.wraps(coroutine)
    async def _eval(*args: Any, **kwargs: Any) -> Any:
        result = await coroutine(*args, **kwargs)
        if scope.blocked is not None:
            raise scope.blocked
        return result

    return tool.model_copy(update={"coroutine": _eval})


class SandboxGuardrailLatch(AgentMiddleware[Any, Any]):
    """Latches a Block inside each ``eval`` call, and ends the run on it."""

    @property
    def name(self) -> str:
        """The middleware's name."""
        return "uipath_sandbox_guardrail_latch"

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: _Handler
    ) -> ToolMessage | Command[Any]:
        """Run ``eval`` with the latch; ``eval`` raises a latched Block itself."""
        if request.tool_call.get("name") != EVAL_TOOL_NAME:
            return await handler(request)
        scope = _EvalScope(state=request.state, runtime=request.runtime)
        scope.runtime = _sandbox_runtime(request.runtime, scope)
        sandboxed = replace(
            request,
            runtime=scope.runtime,
            tool=_raising_latched(request.tool, scope),
        )
        try:
            result = await handler(sandboxed)
        except Exception as exc:
            if scope.blocked is not None and exc is not scope.blocked:
                raise scope.blocked from exc
            raise
        if scope.blocked is not None:
            raise scope.blocked
        return result

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Any]
    ) -> Any:
        """Run unlatched: a checked copy refuses to run in a sync ``eval``."""
        return handler(request)
