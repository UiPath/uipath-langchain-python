"""Data Fabric and ontology tools can be simulated in an evaluation."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import AgentContextResourceConfig
from uipath.core.feature_flags import FeatureFlags
from uipath.eval.mocks import UiPathMockRuntime
from uipath.eval.mocks._mocker import UiPathMockResponseGenerationError
from uipath.eval.mocks._types import MockingContext, MockitoMockingStrategy

from uipath_langchain.agent.tools import (
    _simulated_query,
    create_datafabric_tool,
    create_ontology_tool,
)
from uipath_langchain.agent.tools.context_tool import create_context_tool
from uipath_langchain.agent.tools.datafabric_tool.models import DataFabricQueryInput
from uipath_langchain.agent.tools.ontology import DATAFABRIC_ONTOLOGY_FF

CONTEXT_NAME = "Order Data"
CODED_NAME = "query_orders"


def _low_code_tool(context_type: str) -> BaseTool:
    resource = AgentContextResourceConfig.model_validate(
        {
            "$resourceType": "context",
            "name": CONTEXT_NAME,
            "description": "Orders and customers",
            "contextType": context_type,
            "entitySet": [],
            "ontologySet": [{"id": "onto-1", "name": "orders", "folderId": "f-1"}],
        }
    )
    tool = create_context_tool(resource, MagicMock(), agent=MagicMock(messages=[]))
    assert isinstance(tool, BaseTool)
    return tool


def _coded_tool(create: Any, **source: Any) -> BaseTool:
    return create(
        llm=MagicMock(),
        name=CODED_NAME,
        description="Orders and customers",
        base_system_prompt="",
        **source,
    )


@pytest.fixture(
    params=["datafabricentityset", "datafabricontology", "coded", "coded ontology"]
)
def tool_and_name(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> tuple[BaseTool, str]:
    monkeypatch.setattr(
        FeatureFlags,
        "is_flag_enabled",
        lambda name, default=False: name == DATAFABRIC_ONTOLOGY_FF or default,
    )
    if request.param == "coded":
        return _coded_tool(create_datafabric_tool, entities=[]), CODED_NAME
    if request.param == "coded ontology":
        return _coded_tool(create_ontology_tool, ontology_id="onto-1"), CODED_NAME
    return _low_code_tool(request.param), CONTEXT_NAME


async def _run_with_simulation(tool: BaseTool, name: str, answer: Any) -> Any:
    context = MockingContext(
        name="row",
        inputs={},
        strategy=MockitoMockingStrategy.model_validate(
            {"config": [{"function": name, "then": [answer]}]}
        ),
    )

    async def execute(*_: Any) -> Any:
        return await tool.ainvoke({"user_query": "open orders"})

    return await UiPathMockRuntime(MagicMock(execute=execute), context).execute({})


def _set_run(tool: BaseTool, monkeypatch: pytest.MonkeyPatch, run: AsyncMock) -> None:
    handler = tool.coroutine.__self__  # type: ignore[attr-defined]
    monkeypatch.setattr(handler, "_run_query", run)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"answer": "3 orders"}, "3 orders"),
        ("3 orders", "3 orders"),
        ([{"city": "München"}], '[{"city": "München"}]'),
    ],
)
async def test_a_simulated_query_does_not_read_the_data(
    tool_and_name: tuple[BaseTool, str],
    monkeypatch: pytest.MonkeyPatch,
    value: Any,
    expected: str,
) -> None:
    tool, name = tool_and_name
    run = AsyncMock()
    _set_run(tool, monkeypatch, run)

    result = await _run_with_simulation(tool, name, {"type": "return", "value": value})

    assert result == expected
    run.assert_not_called()


async def test_the_simulator_gets_the_description_of_the_tool(
    tool_and_name: tuple[BaseTool, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tool, name = tool_and_name
    _set_run(tool, monkeypatch, AsyncMock(return_value="[]"))
    mockable = MagicMock(side_effect=lambda **_: lambda query: query)
    monkeypatch.setattr(_simulated_query, "mockable", mockable)

    await tool.ainvoke({"user_query": "open orders"})

    sent = mockable.call_args.kwargs
    assert sent["name"] == name
    assert tool.description in sent["description"]
    assert "Orders and customers" in sent["description"]
    assert sent["input_schema"] == DataFabricQueryInput.model_json_schema()


async def test_a_failed_simulation_does_not_read_the_data(
    tool_and_name: tuple[BaseTool, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tool, name = tool_and_name
    run = AsyncMock()
    _set_run(tool, monkeypatch, run)

    with pytest.raises(UiPathMockResponseGenerationError):
        await _run_with_simulation(tool, name, {"type": "raise", "value": "no access"})
    run.assert_not_called()


async def test_a_query_that_is_not_simulated_reads_the_data(
    tool_and_name: tuple[BaseTool, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tool, _ = tool_and_name
    run = AsyncMock(return_value='[{"id": 7}]')
    _set_run(tool, monkeypatch, run)

    result = await _run_with_simulation(
        tool, "another tool", {"type": "return", "value": "3 orders"}
    )

    assert result == '[{"id": 7}]'
    run.assert_awaited_once_with("open orders")
