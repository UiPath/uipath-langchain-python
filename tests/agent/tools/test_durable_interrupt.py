"""Tests for the durable_interrupt decorator."""

import operator
from collections.abc import Generator
from typing import Annotated, Any, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.runnables.config import RunnableConfig
from langgraph._internal._constants import CONFIG_KEY_SCRATCHPAD
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, Send
from uipath.platform.common import WaitJob
from uipath.platform.orchestrator.job import Job

from uipath_langchain._utils.durable_interrupt import (
    SkipInterruptValue,
    _durable_state,
    durable_interrupt,
    is_replaying,
)


class FakeScratchpad:
    """Minimal scratchpad with a resume list."""

    def __init__(self, resume: list[Any] | None = None) -> None:
        self.resume = resume or []


def _make_config(scratchpad: FakeScratchpad | None = None) -> dict[str, Any]:
    """Build a config dict matching get_config() shape."""
    if scratchpad is None:
        return {"configurable": {}}
    return {"configurable": {CONFIG_KEY_SCRATCHPAD: scratchpad}}


PATCH_GET_CONFIG = "uipath_langchain._utils.durable_interrupt.decorator.get_config"
PATCH_INTERRUPT = "uipath_langchain._utils.durable_interrupt.decorator.interrupt"


@pytest.fixture(autouse=True)
def _reset_durable_state() -> Generator[None]:
    """Reset per-node counter between tests for isolation."""
    token = _durable_state.set(None)
    yield
    _durable_state.reset(token)


class TestAsyncFirstExecution:
    """Async first execution (no resume values): body runs and interrupt is called with result."""

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    async def test_runs_function_body(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: v

        action = AsyncMock(return_value="job-123")

        @durable_interrupt
        async def start_job() -> str:
            return await action()

        await start_job()

        action.assert_called_once()

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    async def test_calls_interrupt_with_function_result(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: v

        @durable_interrupt
        async def start_job() -> dict[str, str]:
            return {"wait": "job-123"}

        result = await start_job()

        mock_interrupt.assert_called_once_with({"wait": "job-123"})
        assert result == {"wait": "job-123"}


class TestAsyncResumeExecution:
    """Async resume execution: function skipped, interrupt(None) returns resume value."""

    @patch(PATCH_INTERRUPT, return_value="resume-value")
    @patch(PATCH_GET_CONFIG)
    async def test_skips_function_body(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=["completed-job"])
        mock_get_config.return_value = _make_config(scratchpad)

        action = AsyncMock()

        @durable_interrupt
        async def start_job() -> Any:
            return await action()

        await start_job()

        action.assert_not_called()

    @patch(PATCH_INTERRUPT, return_value="resume-value")
    @patch(PATCH_GET_CONFIG)
    async def test_calls_interrupt_with_none(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=["completed-job"])
        mock_get_config.return_value = _make_config(scratchpad)

        @durable_interrupt
        async def start_job() -> str:
            return "should-not-reach"

        result = await start_job()

        mock_interrupt.assert_called_once_with(None)
        assert result == "resume-value"


class TestSyncFirstExecution:
    """Sync first execution (no resume values): body runs and interrupt is called with result."""

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    def test_runs_function_body(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: v

        action = MagicMock(return_value="job-123")

        @durable_interrupt
        def start_job() -> str:
            return action()

        start_job()

        action.assert_called_once()

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    def test_calls_interrupt_with_function_result(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: v

        @durable_interrupt
        def start_job() -> dict[str, str]:
            return {"wait": "job-123"}

        result = start_job()

        mock_interrupt.assert_called_once_with({"wait": "job-123"})
        assert result == {"wait": "job-123"}


class TestSyncResumeExecution:
    """Sync resume execution: function skipped, interrupt(None) returns resume value."""

    @patch(PATCH_INTERRUPT, return_value="resume-value")
    @patch(PATCH_GET_CONFIG)
    def test_skips_function_body(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=["completed-job"])
        mock_get_config.return_value = _make_config(scratchpad)

        action = MagicMock()

        @durable_interrupt
        def start_job() -> Any:
            return action()

        start_job()

        action.assert_not_called()

    @patch(PATCH_INTERRUPT, return_value="resume-value")
    @patch(PATCH_GET_CONFIG)
    def test_calls_interrupt_with_none(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=["completed-job"])
        mock_get_config.return_value = _make_config(scratchpad)

        @durable_interrupt
        def start_job() -> str:
            return "should-not-reach"

        result = start_job()

        mock_interrupt.assert_called_once_with(None)
        assert result == "resume-value"


class TestNoPregelContext:
    """No Pregel context (RuntimeError from get_config): function runs, interrupt called."""

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG, side_effect=RuntimeError("Not in Pregel context"))
    async def test_async_runs_function_body(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        mock_interrupt.side_effect = lambda v: v
        action = AsyncMock(return_value="result")

        @durable_interrupt
        async def start_job() -> dict[str, str]:
            r = await action()
            return {"payload": r}

        result = await start_job()

        action.assert_called_once()
        mock_interrupt.assert_called_once_with({"payload": "result"})
        assert result == {"payload": "result"}

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG, side_effect=RuntimeError("Not in Pregel context"))
    def test_sync_runs_function_body(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        mock_interrupt.side_effect = lambda v: v
        action = MagicMock(return_value="result")

        @durable_interrupt
        def start_job() -> dict[str, str]:
            return {"payload": action()}

        result = start_job()

        action.assert_called_once()
        mock_interrupt.assert_called_once_with({"payload": "result"})
        assert result == {"payload": "result"}


class TestFunctionException:
    """Function exception propagates normally (interrupt is not called)."""

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    async def test_async_propagates_exception(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)

        @durable_interrupt
        async def start_job() -> str:
            raise ConnectionError("network fail")

        with pytest.raises(ConnectionError, match="network fail"):
            await start_job()

        mock_interrupt.assert_not_called()

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    def test_sync_propagates_exception(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)

        @durable_interrupt
        def start_job() -> str:
            raise ConnectionError("network fail")

        with pytest.raises(ConnectionError, match="network fail"):
            start_job()

        mock_interrupt.assert_not_called()


class TestMultipleCallsInSameNode:
    """Multiple @durable_interrupt calls in one node execution."""

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    async def test_partial_resume_skips_first_runs_second(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        """One resume value: first call (idx 0) skips, second call (idx 1) runs."""
        scratchpad = FakeScratchpad(resume=["result-A"])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: f"interrupt({v})"

        action_a = AsyncMock()
        action_b = AsyncMock(return_value="job-B")

        @durable_interrupt
        async def task_a() -> Any:
            return await action_a()

        @durable_interrupt
        async def task_b() -> dict[str, str]:
            r = await action_b()
            return {"wait": r}

        result_a = await task_a()
        result_b = await task_b()

        action_a.assert_not_called()
        action_b.assert_called_once()
        assert result_a == "interrupt(None)"
        assert result_b == "interrupt({'wait': 'job-B'})"

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    async def test_full_resume_skips_all_functions(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        """Two resume values: both calls (idx 0, idx 1) skip their functions."""
        scratchpad = FakeScratchpad(resume=["result-A", "result-B"])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.return_value = "resumed"

        action_a = AsyncMock()
        action_b = AsyncMock()

        @durable_interrupt
        async def task_a() -> Any:
            return await action_a()

        @durable_interrupt
        async def task_b() -> Any:
            return await action_b()

        await task_a()
        await task_b()

        action_a.assert_not_called()
        action_b.assert_not_called()
        # Both called interrupt(None)
        assert mock_interrupt.call_count == 2
        assert all(c.args == (None,) for c in mock_interrupt.call_args_list)

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    def test_sync_partial_resume_skips_first_runs_second(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        """Sync variant: one resume value, first skips, second runs."""
        scratchpad = FakeScratchpad(resume=["result-A"])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: f"interrupt({v})"

        action_a = MagicMock()
        action_b = MagicMock(return_value="job-B")

        @durable_interrupt
        def task_a() -> Any:
            return action_a()

        @durable_interrupt
        def task_b() -> str:
            return action_b()

        result_a = task_a()
        result_b = task_b()

        action_a.assert_not_called()
        action_b.assert_called_once()
        assert result_a == "interrupt(None)"
        assert result_b == "interrupt(job-B)"


class TestIndexResetOnScratchpadChange:
    """Index auto-resets when scratchpad identity changes (new node execution)."""

    @patch(PATCH_INTERRUPT, return_value="resumed")
    @patch(PATCH_GET_CONFIG)
    async def test_new_scratchpad_resets_index_to_zero(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        """After calls with one scratchpad, a different scratchpad restarts at idx 0.

        Without reset: counter stays at 2, so idx=2 >= len(resume)=1 -> runs function.
        With reset: counter resets to 0, so idx=0 < len(resume)=1 -> skips function.
        """
        # Node 1: two calls advance internal counter to 2
        scratchpad_1 = FakeScratchpad(resume=["result-A"])
        mock_get_config.return_value = _make_config(scratchpad_1)

        @durable_interrupt
        async def task_1a() -> str:
            return "skip"

        @durable_interrupt
        async def task_1b() -> str:
            return "run"

        await task_1a()  # idx=0, skipped (resumed)
        await task_1b()  # idx=1, runs

        # Node 2: different scratchpad, index must reset to 0
        scratchpad_2 = FakeScratchpad(resume=["result-B"])
        mock_get_config.return_value = _make_config(scratchpad_2)

        action_new = AsyncMock()

        @durable_interrupt
        async def task_2() -> Any:
            return await action_new()

        await task_2()

        # Body should NOT have run (idx=0 < len(resume)=1 → skipped)
        action_new.assert_not_called()


class TestDecoratorPreservesMetadata:
    """@durable_interrupt preserves function name and docstring."""

    async def test_async_preserves_function_name(self) -> None:
        @durable_interrupt
        async def my_special_function() -> str:
            return "value"

        assert my_special_function.__name__ == "my_special_function"

    async def test_async_preserves_docstring(self) -> None:
        @durable_interrupt
        async def my_special_function() -> str:
            """This is the docstring."""
            return "value"

        assert my_special_function.__doc__ == "This is the docstring."

    def test_sync_preserves_function_name(self) -> None:
        @durable_interrupt
        def my_special_function() -> str:
            return "value"

        assert my_special_function.__name__ == "my_special_function"

    def test_sync_preserves_docstring(self) -> None:
        @durable_interrupt
        def my_special_function() -> str:
            """This is the docstring."""
            return "value"

        assert my_special_function.__doc__ == "This is the docstring."

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    async def test_async_passes_arguments_through(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: v

        received_args: dict[str, Any] = {}

        @durable_interrupt
        async def start_job(name: str, count: int = 1) -> dict[str, Any]:
            received_args["name"] = name
            received_args["count"] = count
            return {"name": name, "count": count}

        await start_job("test", count=5)

        assert received_args == {"name": "test", "count": 5}

    @patch(PATCH_INTERRUPT)
    @patch(PATCH_GET_CONFIG)
    def test_sync_passes_arguments_through(
        self, mock_get_config: MagicMock, mock_interrupt: MagicMock
    ) -> None:
        scratchpad = FakeScratchpad(resume=[])
        mock_get_config.return_value = _make_config(scratchpad)
        mock_interrupt.side_effect = lambda v: v

        received_args: dict[str, Any] = {}

        @durable_interrupt
        def start_job(name: str, count: int = 1) -> dict[str, Any]:
            received_args["name"] = name
            received_args["count"] = count
            return {"name": name, "count": count}

        start_job("test", count=5)

        assert received_args == {"name": "test", "count": 5}


class TestWrapperTypeMatchesFunction:
    """@durable_interrupt returns an async wrapper for async fns, sync for sync fns."""

    def test_async_function_produces_coroutine(self) -> None:
        import asyncio

        @durable_interrupt
        async def my_async_fn() -> str:
            return "value"

        assert asyncio.iscoroutinefunction(my_async_fn)

    def test_sync_function_does_not_produce_coroutine(self) -> None:
        import asyncio

        @durable_interrupt
        def my_sync_fn() -> str:
            return "value"

        assert not asyncio.iscoroutinefunction(my_sync_fn)


class _ValuesState(TypedDict):
    values: list[Any]


class TestIsReplaying:
    async def test_false_outside_a_graph(self) -> None:
        assert await is_replaying() is False

    async def test_follows_each_interrupt_without_advancing(self) -> None:
        """Asking does not move the index, and the second interrupt is still fresh."""
        seen: list[list[bool]] = []

        async def node(state: _ValuesState) -> _ValuesState:
            run: list[bool] = []
            seen.append(run)
            values: list[Any] = []
            for _ in range(2):
                run.append(await is_replaying())
                assert await is_replaying() is run[-1]

                @durable_interrupt
                async def ask() -> str:
                    return "question"

                values.append(await ask())
            return {"values": values}

        builder = StateGraph(_ValuesState)
        builder.add_node("node", node)
        builder.add_edge(START, "node")
        graph = builder.compile(checkpointer=MemorySaver())
        config: RunnableConfig = {"configurable": {"thread_id": "is-replaying"}}

        final = await graph.ainvoke({"values": []}, config)
        for answer in ("a", "b"):
            [waiting] = final["__interrupt__"]
            final = await graph.ainvoke(Command(resume={waiting.id: answer}), config)

        assert seen == [[False], [True, False], [True, True]]
        assert final["values"] == ["a", "b"]


class _CallOutput(TypedDict, total=False):
    values: Annotated[list[Any], operator.add]


class _CallState(_CallOutput, total=False):
    call: str


class _Ready(SkipInterruptValue):
    @property
    def resume_value(self) -> str:
        return "ready"


class TestReplayWhileWaiting:
    """A node that still waits is replayed when another one gets its answer."""

    @pytest.fixture(params=["node", "subgraph"])
    def started(self, request: pytest.FixtureRequest) -> list[str]:
        self.in_subgraph = request.param == "subgraph"
        return []

    def _graph(
        self,
        started: list[str],
        checkpointer: Any,
        questions: int = 1,
        skip_first: bool = False,
        fails_once: str | None = None,
    ) -> Any:
        async def work(state: _CallState) -> _CallState:
            call = state["call"]
            answers: list[Any] = []

            @durable_interrupt
            async def prepare() -> _Ready:
                started.append(f"{call}-ready")
                return _Ready()

            if skip_first:
                answers.append(await prepare())

            @durable_interrupt
            async def start(key: str) -> WaitJob:
                started.append(key)
                if key == fails_once and started.count(key) == 1:
                    raise RuntimeError("could not start")
                return WaitJob(job=Job(id=1, key=key, folder_key="f"))

            for question in range(questions):
                answers.append(await start(f"{call}{question}"))
            return {"values": [(call, *answers)]}

        target: Any = work
        if self.in_subgraph:
            inner = StateGraph(_CallState, output_schema=_CallOutput)
            inner.add_node("work", work)
            inner.add_edge(START, "work")
            target = inner.compile()
        builder = StateGraph(_CallState)
        builder.add_node("call", target)
        builder.add_conditional_edges(
            START, lambda _: [Send("call", {"call": "a"}), Send("call", {"call": "b"})]
        )
        return builder.compile(checkpointer=checkpointer)

    async def test_body_runs_once_per_call(self, started: list[str]) -> None:
        config: RunnableConfig = {"configurable": {"thread_id": "t"}}
        async with AsyncSqliteSaver.from_conn_string(":memory:") as checkpointer:
            graph = self._graph(started, checkpointer)
            state = await graph.ainvoke({"values": []}, config)
            first, second = state["__interrupt__"]

            state = await graph.ainvoke(Command(resume={second.id: "B"}), config)
            [waiting] = state["__interrupt__"]
            assert waiting == first
            assert isinstance(waiting.value, WaitJob)

            final = await graph.ainvoke(Command(resume={first.id: "A"}), config)

        assert sorted(started) == ["a0", "b0"]
        assert sorted(map(tuple, final["values"])) == [("a", "A"), ("b", "B")]

    async def test_later_interrupt_of_an_answered_node_still_starts(
        self, started: list[str]
    ) -> None:
        """Only the call that is waiting is skipped, not the one after it."""
        config: RunnableConfig = {"configurable": {"thread_id": "t"}}
        graph = self._graph(started, MemorySaver(), questions=2)
        state = await graph.ainvoke({"values": []}, config)
        for _ in range(4):
            waiting = state["__interrupt__"][0]
            state = await graph.ainvoke(
                Command(resume={waiting.id: waiting.value.job.key}), config
            )

        assert sorted(started) == ["a0", "a1", "b0", "b1"]
        assert sorted(map(tuple, state["values"])) == [
            ("a", "a0", "a1"),
            ("b", "b0", "b1"),
        ]

    async def test_step_that_skipped_its_interrupt_counts(
        self, started: list[str]
    ) -> None:
        """The open interrupt is found at its own call, after a skipped one."""
        config: RunnableConfig = {"configurable": {"thread_id": "t"}}
        async with AsyncSqliteSaver.from_conn_string(":memory:") as checkpointer:
            graph = self._graph(started, checkpointer, skip_first=True)
            state = await graph.ainvoke({"values": []}, config)
            first, second = state["__interrupt__"]

            state = await graph.ainvoke(Command(resume={second.id: "B"}), config)
            assert state["__interrupt__"] == [first]

            final = await graph.ainvoke(Command(resume={first.id: "A"}), config)

        assert sorted(started) == ["a-ready", "a0", "b-ready", "b0"]
        assert sorted(map(tuple, final["values"])) == [
            ("a", "ready", "A"),
            ("b", "ready", "B"),
        ]

    async def test_step_that_failed_to_start_is_started_again(
        self, started: list[str]
    ) -> None:
        """The answered interrupt before it stays saved, and is not raised again."""
        config: RunnableConfig = {"configurable": {"thread_id": "t"}}
        async with AsyncSqliteSaver.from_conn_string(":memory:") as checkpointer:
            graph = self._graph(started, checkpointer, questions=2, fails_once="a1")
            state = await graph.ainvoke({"values": []}, config)
            first = next(i for i in state["__interrupt__"] if i.value.job.key == "a0")
            with pytest.raises(RuntimeError, match="could not start"):
                await graph.ainvoke(Command(resume={first.id: "a0"}), config)

            state = await graph.ainvoke(None, config)
            assert sorted(i.value.job.key for i in state["__interrupt__"]) == [
                "a1",
                "b0",
            ]
            while waiting := state.get("__interrupt__"):
                state = await graph.ainvoke(
                    Command(resume={waiting[0].id: waiting[0].value.job.key}), config
                )

        assert sorted(started) == ["a0", "a1", "a1", "b0", "b1"]
        assert sorted(map(tuple, state["values"])) == [
            ("a", "a0", "a1"),
            ("b", "b0", "b1"),
        ]
