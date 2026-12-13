"""The factory caches one compiled graph per cache key."""

import os
import tempfile
from collections.abc import Hashable
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from uipath.runtime import UiPathRuntimeContext

from uipath_langchain.runtime.factory import UiPathLangGraphRuntimeFactory


class _State(TypedDict):
    v: int


def _graph() -> StateGraph[Any, Any, Any]:
    graph = StateGraph(_State)
    graph.add_node("noop", lambda state: state)
    graph.add_edge(START, "noop")
    graph.add_edge("noop", END)
    return graph


class _CountingFactory(UiPathLangGraphRuntimeFactory):
    def __init__(self, context: UiPathRuntimeContext) -> None:
        super().__init__(context)
        self.loaded: list[dict[str, Any]] = []

    async def _load_graph(self, entrypoint: str, **kwargs: Any) -> Any:
        self.loaded.append(kwargs)
        return _graph()


class _VariantFactory(_CountingFactory):
    def _graph_cache_key(self, entrypoint: str, **kwargs: Any) -> Hashable:
        return (entrypoint, kwargs.get("variant"))


@pytest.fixture
def context() -> UiPathRuntimeContext:
    runtime_dir = tempfile.mkdtemp()
    return UiPathRuntimeContext(
        runtime_dir=runtime_dir,
        state_file=os.path.join(runtime_dir, "state.db"),
    )


async def test_one_graph_per_entrypoint_by_default(
    context: UiPathRuntimeContext,
) -> None:
    factory = _CountingFactory(context)
    memory = await factory._get_memory()

    first = await factory._resolve_and_compile_graph("agent", memory, variant="a")
    second = await factory._resolve_and_compile_graph("agent", memory, variant="b")

    assert first is second
    assert len(factory.loaded) == 1
    await factory.dispose()


async def test_a_factory_can_cache_one_graph_per_variant(
    context: UiPathRuntimeContext,
) -> None:
    factory = _VariantFactory(context)
    memory = await factory._get_memory()

    first = await factory._resolve_and_compile_graph("agent", memory, variant="a")
    other = await factory._resolve_and_compile_graph("agent", memory, variant="b")
    again = await factory._resolve_and_compile_graph("agent", memory, variant="a")

    assert first is not other
    assert again is first
    assert [kwargs["variant"] for kwargs in factory.loaded] == ["a", "b"]
    await factory.dispose()
