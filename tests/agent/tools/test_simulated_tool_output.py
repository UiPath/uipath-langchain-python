"""A simulated tool gives the agent what a real call of that tool can return."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import jsonschema
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import (
    AgentClientSideToolResourceConfig,
    AgentIntegrationToolResourceConfig,
    AgentMcpResourceConfig,
    AgentProcessToolResourceConfig,
)
from uipath.eval.mocks import UiPathMockRuntime
from uipath.eval.mocks import _simulate_component_mocker as mocker
from uipath.eval.mocks._types import MockingContext

from uipath_langchain.agent.tools import integration_tool
from uipath_langchain.agent.tools.client_side_tool import (
    available_client_side_tools,
    create_client_side_tool,
)
from uipath_langchain.agent.tools.integration_tool import create_integration_tool
from uipath_langchain.agent.tools.mcp import create_mcp_tools
from uipath_langchain.agent.tools.process_tool import create_process_tool
from uipath_langchain.agent.tools.utils import ANY_OUTPUT_SCHEMA

NAME = "lookup"
INPUT_SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}
EMPTY_SCHEMA = {"type": "object", "properties": {}}
PRICE_SCHEMA = {
    "type": "object",
    "properties": {"price": {"type": "number"}},
    "required": ["price"],
}
CONTENT_BLOCKS = [
    {"type": "text", "text": '{"price": 7719}'},
    {"type": "image", "data": "aGk=", "mimeType": "image/png"},
]


class FakeSimulator:
    """Answers a static simulation by the eval worker's rule for its value.

    A value that is not an object needs a schema that is not an object schema, or
    one that declares no output. Otherwise the worker answers ``{}``.
    """

    def __init__(self) -> None:
        self.output_schema: dict[str, Any] = {}

    async def simulate(self, payload: dict[str, Any]) -> dict[str, Any]:
        schema = self.output_schema = payload["outputSchema"]
        value = payload["mockValue"]
        needs_object = schema.get("type") == "object" and bool(
            schema.get("properties") or schema.get("additionalProperties")
        )
        usable = isinstance(value, dict) or (bool(schema) and not needs_object)
        return {"status": 1, "simulatedOutput": value if usable else {}}


@pytest.fixture
def simulator(monkeypatch: pytest.MonkeyPatch) -> FakeSimulator:
    fake = FakeSimulator()
    monkeypatch.setattr(mocker, "_create_simulate_component_service", lambda: fake)
    return fake


async def _simulate(tool: BaseTool, value: Any) -> Any:
    context = MockingContext.model_validate(
        {
            "strategy": None,
            "components": [
                {"componentId": NAME, "simulationStrategy": 2, "mockValue": value}
            ],
        }
    )

    async def execute(*_: Any) -> Any:
        return await tool.ainvoke(
            {"name": tool.name, "args": {"q": "x"}, "id": "tc-1", "type": "tool_call"}
        )

    return await UiPathMockRuntime(MagicMock(execute=execute), context).execute({})


async def _mcp_tool(output_schema: dict[str, Any] | None) -> BaseTool:
    client = MagicMock(call_tool=AsyncMock(side_effect=AssertionError("ran for real")))
    [tool] = await create_mcp_tools(
        AgentMcpResourceConfig.model_validate(
            {
                "$resourceType": "mcp",
                "name": "server",
                "description": "",
                "folderPath": "/Shared",
                "slug": "server",
                "availableTools": [
                    {
                        "name": NAME,
                        "description": "",
                        "inputSchema": INPUT_SCHEMA,
                        "outputSchema": output_schema,
                    }
                ],
            }
        ),
        client,
    )
    return tool


def _client_side_tool(output_schema: dict[str, Any] | None) -> BaseTool:
    return create_client_side_tool(
        AgentClientSideToolResourceConfig(
            name=NAME,
            description="",
            input_schema=INPUT_SCHEMA,
            output_schema=output_schema,
        )
    )


def _connector_tool(
    output_schema: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> BaseTool:
    monkeypatch.setattr(integration_tool, "UiPath", MagicMock())
    return create_integration_tool(
        AgentIntegrationToolResourceConfig.model_validate(
            {
                "$resourceType": "tool",
                "type": "Integration",
                "name": NAME,
                "description": "",
                "inputSchema": INPUT_SCHEMA,
                "outputSchema": output_schema,
                "properties": {
                    "method": "GET",
                    "toolPath": "/lookup",
                    "objectName": "lookup",
                    "toolDisplayName": "Lookup",
                    "toolDescription": "",
                    "connection": {
                        "id": "connection-1",
                        "name": "c",
                        "elementInstanceId": 1,
                    },
                    "parameters": [],
                },
            }
        )
    )


@pytest.mark.parametrize("output_schema", [None, EMPTY_SCHEMA, PRICE_SCHEMA])
@pytest.mark.parametrize("value", [CONTENT_BLOCKS, {"price": 7719}])
async def test_mcp_tool_returns_the_simulated_value_as_written(
    simulator: FakeSimulator, output_schema: dict[str, Any] | None, value: Any
) -> None:
    result = await _simulate(await _mcp_tool(output_schema), value)

    # LangChain keeps content blocks as a list and turns an object into JSON text.
    content = result.content
    assert (content if isinstance(value, list) else json.loads(content)) == value


async def test_mcp_tool_declares_content_blocks_that_carry_the_server_schema(
    simulator: FakeSimulator,
) -> None:
    await _simulate(await _mcp_tool(PRICE_SCHEMA), CONTENT_BLOCKS)

    jsonschema.validate(CONTENT_BLOCKS, simulator.output_schema)
    text = simulator.output_schema["items"]["properties"]["text"]
    assert json.dumps(PRICE_SCHEMA) in text["description"]


@pytest.mark.parametrize("output_schema", [None, EMPTY_SCHEMA])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("sunny", "sunny"),
        ([1, 2], "[1, 2]"),
        ({"city": "Oslo"}, '{"city": "Oslo"}'),
        ({"output": "sunny"}, "sunny"),
    ],
)
async def test_client_side_tool_takes_any_simulated_value(
    simulator: FakeSimulator,
    output_schema: dict[str, Any] | None,
    value: Any,
    expected: str,
) -> None:
    available_client_side_tools.set(None)  # other tests leave their filter set

    result = await _simulate(_client_side_tool(output_schema), value)

    assert isinstance(result, ToolMessage)
    assert result.status == "success"
    assert result.content == expected


@pytest.mark.parametrize("output_schema", [None, EMPTY_SCHEMA])
@pytest.mark.parametrize("value", ["sunny", [{"id": 1}], {"id": 1}])
async def test_connector_tool_without_declared_output_takes_any_simulated_value(
    simulator: FakeSimulator,
    monkeypatch: pytest.MonkeyPatch,
    output_schema: dict[str, Any] | None,
    value: Any,
) -> None:
    result = await _simulate(_connector_tool(output_schema, monkeypatch), value)

    content = result.content
    assert (content if isinstance(value, str) else json.loads(content)) == value


async def test_connector_tool_keeps_its_declared_output(
    simulator: FakeSimulator, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _simulate(_connector_tool(PRICE_SCHEMA, monkeypatch), {"price": 7719})

    assert simulator.output_schema["type"] == "object"
    assert list(simulator.output_schema["properties"]) == ["price"]


def _process_tool(output_schema: dict[str, Any], tool_type: str) -> BaseTool:
    return create_process_tool(
        AgentProcessToolResourceConfig.model_validate(
            {
                "$resourceType": "tool",
                "type": tool_type,
                "name": NAME,
                "description": "",
                "inputSchema": INPUT_SCHEMA,
                "outputSchema": output_schema,
                "properties": {"processName": NAME, "folderPath": "/Shared"},
            }
        )
    )


@pytest.mark.parametrize("tool_type", ["Process", "Agent"])
@pytest.mark.parametrize("value", ["The job failed.", [{"id": 1}], {"id": 1}])
async def test_process_tool_with_an_empty_schema_takes_any_simulated_value(
    simulator: FakeSimulator, tool_type: str, value: Any
) -> None:
    result = await _simulate(_process_tool(EMPTY_SCHEMA, tool_type), value)

    content = result.content
    assert (content if isinstance(value, str) else json.loads(content)) == value


async def test_process_tool_keeps_its_declared_output(simulator: FakeSimulator) -> None:
    await _simulate(_process_tool(PRICE_SCHEMA, "Process"), {"price": 7719})

    assert simulator.output_schema["type"] == "object"
    assert list(simulator.output_schema["properties"]) == ["price"]


@pytest.mark.parametrize("value", ["a", 1, 1.5, True, {"a": 1}, [], [1, "a", {}]])
def test_any_output_schema_fits_json_values(value: Any) -> None:
    jsonschema.validate(value, ANY_OUTPUT_SCHEMA)
