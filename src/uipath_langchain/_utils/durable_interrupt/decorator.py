"""Durable interrupt: side-effect-safe interrupt/resume for LangGraph subgraphs.

LangGraph's ``@task`` + ``interrupt()`` pattern ensures that a side-effecting
operation (starting a process, creating an escalation task, etc.) runs exactly
once even when the graph resumes from the interrupt.  However, ``@task``'s
checkpoint-based caching breaks when the tool node is wrapped in a **subgraph**
(e.g. guardrails), because the subgraph's Pregel context does not reliably
preserve per-task checkpoints across interrupt/resume boundaries.

``@durable_interrupt`` replaces the ``@task`` + ``interrupt()`` two-step
pattern with a single decorator that guarantees exactly-once execution and
correct interrupt/resume semantics::

    @durable_interrupt
    async def start_job():
        client = UiPath()
        job = await client.processes.invoke_async(...)
        return WaitJob(job=job, ...)

    # First run:  body executes → interrupt(WaitJob(...)) → GraphInterrupt
    # Resume:     body skipped  → interrupt(None) → returns resume value
    result = await start_job()

The decorated function's return value is passed directly to ``interrupt()``.
On resume, the body is skipped and ``interrupt(None)`` returns the resume
value from the runtime.

When several nodes wait at once and only some get an answer, LangGraph replays
the others from their start.  The body is skipped there too: the interrupt saved
in the checkpoint is raised again, so a process or task is not created twice.
This needs an ``async`` function, because checkpoints are read asynchronously.  A
sync function runs again in that case, so it should only build a value.

Multiple ``@durable_interrupt`` calls in the same node are supported.  An
internal per-node counter (auto-reset via scratchpad identity) keeps our
index in sync with LangGraph's own ``interrupt_counter``.
"""

import asyncio
import contextvars
import functools
from typing import Any, Callable, NamedTuple, TypeVar

from langchain_core.runnables import RunnableConfig
from langgraph._internal._constants import (
    CONFIG_KEY_CHECKPOINT_ID,
    CONFIG_KEY_CHECKPOINT_MAP,
    CONFIG_KEY_CHECKPOINT_NS,
    CONFIG_KEY_CHECKPOINTER,
    CONFIG_KEY_RESUMING,
    CONFIG_KEY_SCRATCHPAD,
    CONFIG_KEY_TASK_ID,
    CONFIG_KEY_THREAD_ID,
    INTERRUPT,
    NS_SEP,
)
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.config import get_config
from langgraph.types import Interrupt, interrupt

from .skip_interrupt import SkipInterruptValue

F = TypeVar("F", bound=Callable[..., Any])

# Tracks (scratchpad identity, call index) per node execution.
# Resets automatically when the scratchpad changes (new node execution).
_durable_state: contextvars.ContextVar[tuple[int, int] | None] = contextvars.ContextVar(
    "_durable_interrupt_state", default=None
)


def _peek_durable_index() -> tuple[Any, int]:
    """Return (scratchpad, index) for the next durable_interrupt call.

    The index auto-resets when the scratchpad object changes, which happens
    at the start of each node execution.  This keeps our counter in sync with
    LangGraph's internal ``interrupt_counter`` without touching it directly.
    """
    try:
        conf = get_config()
        scratchpad = (conf.get("configurable") or {}).get(CONFIG_KEY_SCRATCHPAD)
    except RuntimeError:
        scratchpad = None

    sp_id = id(scratchpad) if scratchpad else 0
    state = _durable_state.get()

    if state is None or state[0] != sp_id:
        idx = 0
    else:
        idx = state[1]

    return scratchpad, idx


def _next_durable_index() -> tuple[Any, int]:
    """Return (scratchpad, index) for this durable_interrupt call and advance it."""
    scratchpad, idx = _peek_durable_index()
    _durable_state.set((id(scratchpad) if scratchpad else 0, idx + 1))
    return scratchpad, idx


def _is_resumed(scratchpad: Any, idx: int) -> bool:
    return scratchpad is not None and scratchpad.resume and idx < len(scratchpad.resume)


class _CheckpointRef(NamedTuple):
    """Where the running node's own writes are saved."""

    checkpointer: BaseCheckpointSaver[Any]
    config: RunnableConfig
    task_id: str
    task_ns: str


def _get_checkpoint_ref() -> _CheckpointRef | None:
    """Locate the running node's checkpoint, or ``None`` if it is not a replay."""
    try:
        conf = get_config().get("configurable") or {}
    except RuntimeError:
        return None
    checkpointer = conf.get(CONFIG_KEY_CHECKPOINTER)
    task_id = conf.get(CONFIG_KEY_TASK_ID)
    if (
        not conf.get(CONFIG_KEY_RESUMING)
        or not isinstance(checkpointer, BaseCheckpointSaver)
        or not task_id
    ):
        return None

    # The node's namespace is the one of its graph plus a last part of its own.
    task_ns = conf.get(CONFIG_KEY_CHECKPOINT_NS, "")
    graph_ns = task_ns.rpartition(NS_SEP)[0]
    checkpoint_id = (conf.get(CONFIG_KEY_CHECKPOINT_MAP) or {}).get(graph_ns)
    if not checkpoint_id:
        return None
    return _CheckpointRef(
        checkpointer,
        {
            "configurable": {
                CONFIG_KEY_THREAD_ID: conf.get(CONFIG_KEY_THREAD_ID),
                CONFIG_KEY_CHECKPOINT_NS: graph_ns,
                CONFIG_KEY_CHECKPOINT_ID: checkpoint_id,
            }
        },
        task_id,
        task_ns,
    )


def _find_open_interrupt(
    saved: CheckpointTuple | None, task_id: str, task_ns: str, idx: int
) -> Interrupt | None:
    """Return the node's saved interrupt if call ``idx`` raised it.

    The id tells which call that was: LangGraph builds it from the node's namespace
    and the number of earlier answers. An answered interrupt stays saved when the
    node fails later on, so finding one is not enough.
    """
    slot_ns = f"{task_ns}{NS_SEP}{idx}" if idx else task_ns
    expected_id = Interrupt.from_ns(None, slot_ns).id
    for write_task_id, channel, interrupts in (saved and saved.pending_writes) or []:
        if write_task_id == task_id and channel == INTERRUPT:
            return next((i for i in interrupts if i.id == expected_id), None)
    return None


async def _load_open_interrupt(idx: int) -> Interrupt | None:
    ref = _get_checkpoint_ref()
    if ref is None:
        return None
    return _find_open_interrupt(
        await ref.checkpointer.aget_tuple(ref.config), ref.task_id, ref.task_ns, idx
    )


async def is_replaying() -> bool:
    """Whether the next ``@durable_interrupt`` call skips its body.

    A node is replayed from its start when it, or another node that waits at the
    same time, gets an answer. Code placed before a ``@durable_interrupt`` then
    runs again. Check this first to skip work that only matters before the run
    suspends.
    """
    scratchpad, idx = _peek_durable_index()
    if _is_resumed(scratchpad, idx):
        return True
    return await _load_open_interrupt(idx) is not None


def _inject_resume(scratchpad: Any, value: Any) -> Any:
    """Inject a value into the scratchpad resume list and return it via interrupt(None).

    This keeps LangGraph's interrupt_counter in sync (interrupt(None) increments it)
    while avoiding a real suspend — interrupt(None) finds the injected value and
    returns it immediately without raising GraphInterrupt.
    """
    if scratchpad is not None:
        if scratchpad.resume is None:
            scratchpad.resume = []
        scratchpad.resume.append(value)
        return interrupt(None)
    return value


SUSPENDS_RUN = "suspends_run"
"""Tool-metadata key: this tool may raise ``GraphInterrupt`` instead of returning.

A caller that invokes tools outside the graph's tool node must not offer these.
The node is replayed from its checkpoint on resume, so every call made before the
interrupt runs again, and such bridges do not reach approval hooks.

Set unconditionally on a tool that suspends only sometimes: the answer for a
caller outside the tool node is the same either way.
"""


def suspends_run(tool: Any) -> bool:
    """Whether ``tool`` suspends the run instead of returning a value.

    Per-tool rather than per-factory: ``context_tool`` builds both suspending and
    non-suspending variants depending on retrieval mode. An unstamped tool reports
    ``False``.
    """
    return bool((getattr(tool, "metadata", None) or {}).get(SUSPENDS_RUN))


def durable_interrupt(fn: F) -> F:
    """Decorator that executes a side-effecting function exactly once and interrupts.

    On first execution the body runs and its return value is passed to
    ``interrupt()`` (which raises ``GraphInterrupt``).  On resume the body
    is skipped and ``interrupt(None)`` returns the resume value from the
    runtime. If the node is replayed while its interrupt is still open, the body
    is skipped and the same interrupt is raised again.

    If the body returns a ``SkipInterruptValue``, the resolved value is
    injected into the scratchpad resume list and ``interrupt(None)`` returns
    it immediately — no real suspend/resume cycle occurs.

    Replaces the ``@task`` + ``interrupt()`` two-step pattern with a single
    decorator that enforces the pairing contract.  Works correctly in both
    parent graphs and subgraphs.

    Supports both sync and async functions::

        @durable_interrupt
        async def create_task():
            return await client.tasks.create_async(...)

        # Returns resume value on resume, raises GraphInterrupt on first run
        result = await create_task()

        @durable_interrupt
        def create_task_sync():
            return CreateTask(...)

        result = create_task_sync()
    """

    if asyncio.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            scratchpad, idx = _next_durable_index()
            if _is_resumed(scratchpad, idx):
                return interrupt(None)
            if (waiting := await _load_open_interrupt(idx)) is not None:
                return interrupt(waiting.value)
            result = await fn(*args, **kwargs)
            if isinstance(result, SkipInterruptValue):
                return _inject_resume(scratchpad, result.resume_value)
            return interrupt(result)

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        scratchpad, idx = _next_durable_index()
        if _is_resumed(scratchpad, idx):
            return interrupt(None)
        result = fn(*args, **kwargs)
        if isinstance(result, SkipInterruptValue):
            return _inject_resume(scratchpad, result.resume_value)
        return interrupt(result)

    return sync_wrapper  # type: ignore[return-value]
