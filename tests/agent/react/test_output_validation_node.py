"""Tests for the output validation node: an output that fails the schema goes
back to the model with the errors instead of faulting the run."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from uipath.agent.react import END_EXECUTION_TOOL, RAISE_ERROR_TOOL
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.react.output_validation_node import (
    create_output_validation_node,
)
from uipath_langchain.agent.react.types import AgentGraphNode, AgentGraphState

# The shape from PC-4989: UI budgets as maxLength, a capped array of checks.
OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string", "maxLength": 80},
        "checks": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "verdict": {"type": "string", "maxLength": 80},
                },
                "required": ["name", "verdict"],
            },
        },
    },
    "required": ["headline", "checks"],
}

OVERLONG_VERDICT = "Reported filing gap is a" + "x" * 50 + "g review are incomplete"


def check(verdict: str = "Consistent") -> dict[str, str]:
    return {"name": "filing", "verdict": verdict}


def valid_output() -> dict[str, Any]:
    return {"headline": "All checks pass", "checks": [check(), check()]}


def state_ending_with(
    args: dict[str, Any],
    *,
    tool_name: str | None = None,
    retries: int = 0,
    turns: int = 1,
) -> AgentGraphState:
    """State whose latest of ``turns`` AI messages calls a flow-control tool."""
    earlier: list[Any] = []
    for i in range(turns - 1):
        earlier += [
            AIMessage(
                content="",
                tool_calls=[{"name": "search", "args": {}, "id": f"earlier-{i}"}],
            ),
            ToolMessage(content="found", tool_call_id=f"earlier-{i}"),
        ]
    state = AgentGraphState(
        messages=[
            HumanMessage(content="go"),
            *earlier,
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool_name or END_EXECUTION_TOOL.name,
                        "args": args,
                        "id": "call-1",
                    }
                ],
            ),
        ]
    )
    state.inner_state.output_validation_retries = retries
    return state


@pytest.fixture
def node():
    return create_output_validation_node(
        create_model(OUTPUT_SCHEMA), max_retries=2, llm_messages_limit=25
    )


class TestOutputValidationNode:
    def test_valid_output_proceeds_to_termination(self, node):
        command = node(state_ending_with(valid_output()))

        assert command.goto == AgentGraphNode.TERMINATE
        assert not command.update

    def test_overlong_string_goes_back_to_the_model(self, node):
        """PC-4989: a verdict a few characters over maxLength faulted the job."""
        output = {**valid_output(), "checks": [check(), check(OVERLONG_VERDICT)]}

        command = node(state_ending_with(output))

        assert command.goto == AgentGraphNode.AGENT
        (message,) = command.update["messages"]
        assert isinstance(message, ToolMessage)
        assert message.tool_call_id == "call-1"
        assert message.name == END_EXECUTION_TOOL.name
        assert message.status == "error"
        assert (
            "- checks[1].verdict: String should have at most 80 characters "
            f"(yours has {len(OVERLONG_VERDICT)})" in message.content
        )
        assert "Call `end_execution` again" in message.content
        assert command.update["inner_state"]["output_validation_retries"] == 1

    def test_too_many_items_goes_back_to_the_model(self, node):
        output = {**valid_output(), "checks": [check()] * 5}

        command = node(state_ending_with(output))

        assert command.goto == AgentGraphNode.AGENT
        assert "- checks: List should have at most 4 items" in (
            command.update["messages"][0].content
        )
        assert "(yours has 5)" in command.update["messages"][0].content

    def test_every_violation_is_listed(self, node):
        output = {"checks": [check(OVERLONG_VERDICT)]}

        content = node(state_ending_with(output)).update["messages"][0].content

        assert "- headline: Field required" in content
        assert "- checks[0].verdict: String should have at most 80" in content

    def test_retries_are_capped_then_the_run_faults(self, node):
        output = {**valid_output(), "headline": "h" * 81}

        with pytest.raises(AgentRuntimeError) as exc_info:
            node(state_ending_with(output, retries=2))

        error = exc_info.value.error_info
        assert error.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.OUTPUT_VALIDATION_ERROR
        )
        assert error.category == UiPathErrorCategory.USER
        assert error.title == "Agent output did not match the expected schema"
        assert "given 2 chance(s) to correct it" in error.detail
        assert "string_too_long" in error.detail

    def test_no_turn_left_faults_on_validation_not_on_iterations(self):
        """A correction needs a model turn. Without one the run would fault on the
        iteration limit, which hides why the output was refused."""
        node = create_output_validation_node(
            create_model(OUTPUT_SCHEMA), max_retries=2, llm_messages_limit=3
        )
        output = {**valid_output(), "headline": "h" * 81}

        with pytest.raises(AgentRuntimeError) as exc_info:
            node(state_ending_with(output, turns=3))

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.OUTPUT_VALIDATION_ERROR
        )

    def test_a_turn_left_still_allows_a_correction(self):
        node = create_output_validation_node(
            create_model(OUTPUT_SCHEMA), max_retries=2, llm_messages_limit=3
        )
        output = {**valid_output(), "headline": "h" * 81}

        command = node(state_ending_with(output, turns=2))

        assert command.goto == AgentGraphNode.AGENT

    def test_without_an_output_schema_the_tool_schema_applies(self):
        """TERMINATE falls back to end_execution's own schema; so does the gate."""
        node = create_output_validation_node(None, max_retries=2, llm_messages_limit=25)

        assert node(state_ending_with({"success": True})).goto == (
            AgentGraphNode.TERMINATE
        )
        command = node(state_ending_with({"message": "done"}))
        assert command.goto == AgentGraphNode.AGENT
        assert "- success: Field required" in command.update["messages"][0].content

    def test_reaching_the_node_without_end_execution_is_loud(self, node):
        with pytest.raises(AgentRuntimeError) as exc_info:
            node(
                state_ending_with({"message": "boom"}, tool_name=RAISE_ERROR_TOOL.name)
            )

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.ROUTING_ERROR
        )
        assert exc_info.value.error_info.category == UiPathErrorCategory.SYSTEM

    def test_every_end_execution_call_of_the_turn_is_answered(self, node):
        """The model is called again next, and a provider rejects a request
        carrying a tool call without its result."""
        state = AgentGraphState(
            messages=[
                HumanMessage(content="go"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": END_EXECUTION_TOOL.name,
                            "args": {"headline": "h" * 81, "checks": []},
                            "id": "call-1",
                        },
                        {
                            "name": END_EXECUTION_TOOL.name,
                            "args": valid_output(),
                            "id": "call-2",
                        },
                    ],
                ),
            ]
        )

        command = node(state)

        assert command.goto == AgentGraphNode.AGENT
        assert [m.tool_call_id for m in command.update["messages"]] == [
            "call-1",
            "call-2",
        ]
        assert all(m.status == "error" for m in command.update["messages"])
