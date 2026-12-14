import json
from typing import Any

from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from langgraph.types import Command
from pydantic import BaseModel
from uipath.eval.mocks import is_tool_simulated

from uipath_langchain.agent.attachments.job_attachments import (
    get_job_attachment_paths,
    get_job_attachments,
    resolve_attachment_references,
)
from uipath_langchain.agent.attachments.pydantic_json import coerce_json_strings
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.tool_node import AsyncToolWrapperWithState


def _parse(content: str) -> Any:
    if not content:
        return content

    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        pass

    return content


async def resolve_job_attachment_args(
    tool: BaseTool,
    call: ToolCall,
    state: AgentGraphState,
) -> dict[str, Any] | None:
    """Replace job attachment ids in a tool call's arguments with full attachment objects.

    Mutates ``call["args"]`` in place. Returns an error dict when a referenced id
    is not a valid UUID or is absent from state, else None.
    """
    input_args = call["args"]
    modified_input_args = input_args

    schema = None
    if isinstance(tool.args_schema, type) and issubclass(tool.args_schema, BaseModel):
        schema = tool.args_schema
        resolution = await resolve_attachment_references(
            get_job_attachment_paths(schema),
            input_args,
            state.inner_state.job_attachments,
            lookup_unknown=False,
        )
        modified_input_args = resolution.args

        if resolution.errors:
            return {"error": "\n".join(resolution.errors)}

    call["args"] = coerce_json_strings(modified_input_args, schema)
    return None


def get_job_attachment_wrapper(
    output_type: Any | None = None,
) -> AsyncToolWrapperWithState:
    """Create a tool wrapper that handles job attachments in both tool inputs and outputs.

    This wrapper performs two main functions:
    1. Input Processing: Extracts job attachment paths from the tool's schema, validates that
       all referenced attachments exist in the agent state, and replaces attachment IDs with
       complete attachment objects before invoking the tool.
    2. Output Processing: If output_type is provided, extracts job attachments from the tool's
       output and adds them to the agent's inner_state for use in subsequent tool calls.
       An invalid output attachment fails the run, unless the tool is simulated: then
       it is logged and left out.

    Args:
        output_type: Optional Pydantic model type that defines the structure of the tool's output.
                    If provided, the wrapper will extract job attachments from the output.

    Returns:
        An async tool wrapper function that handles job attachment validation, replacement,
        and extraction from tool outputs
    """

    async def job_attachment_wrapper(
        tool: BaseTool,
        call: ToolCall,
        state: AgentGraphState,
    ) -> dict[str, Any] | Command[Any] | None:
        """Validate and replace job attachments in tool arguments, invoke tool, and extract output attachments.

        Processing flow:
        1. Validates and replaces job attachment IDs in tool input arguments with full attachment objects
        2. Invokes the tool with the modified arguments
        3. Extracts job attachments from tool output (if output_type was provided to the wrapper)
        4. Returns a Command object containing the tool result message and updated inner_state with extracted attachments

        Args:
            tool: The tool to wrap
            call: The tool call containing arguments
            state: The agent graph state containing job attachments

        Returns:
            Command object with tool result message and updated job attachments in inner_state,
            or error dict if attachment validation fails
        """
        error = await resolve_job_attachment_args(tool, call, state)
        if error is not None:
            return error

        tool_result = await tool.ainvoke(call)
        job_attachments_dict = {}
        if output_type is not None:
            # A simulated tool's output is invented by an LLM, which can make up
            # attachment ids that are not UUIDs. That is not a platform failure:
            # leave such attachments out instead of failing the run.
            job_attachments = get_job_attachments(
                output_type,
                _parse(tool_result.content),
                skip_invalid=is_tool_simulated(tool.name),
            )
            job_attachments_dict = {
                str(att.id): att for att in job_attachments if att.id is not None
            }

        return Command(
            update={
                "messages": [tool_result],
                "inner_state": {"job_attachments": job_attachments_dict},
            }
        )

    return job_attachment_wrapper
