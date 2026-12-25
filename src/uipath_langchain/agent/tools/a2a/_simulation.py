"""Simulated replies for the agents that a tool calls over A2A."""

import json
from typing import Any
from uuid import NAMESPACE_OID, uuid5

from uipath.eval.mocks import mockable

_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "message": {
            "type": "string",
            "description": "The message sent to the agent.",
        }
    },
    "required": ["message"],
}

_REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent_response": {
            "type": "string",
            "description": "The text the agent replies with.",
        }
    },
    "required": ["agent_response"],
}


_NOT_SIMULATED = object()


async def simulate_reply(name: str, description: str, message: str) -> str | None:
    """Return the simulated reply of an agent, or None when it is not simulated.

    Args:
        name: The resource name, which simulations match on.
        description: What the agent does.
        message: The message the model sends to the agent.
    """

    @mockable(
        name=name,
        description=description,
        input_schema=_INPUT_SCHEMA,
        output_schema=_REPLY_SCHEMA,
    )
    async def reply(*, message: str) -> Any:
        return _NOT_SIMULATED

    simulated = await reply(message=message)
    if simulated is _NOT_SIMULATED:
        return None
    if isinstance(simulated, dict) and "agent_response" in simulated:
        simulated = simulated["agent_response"]
    if simulated is None:
        return "No response received."
    return simulated if isinstance(simulated, str) else json.dumps(simulated)


def simulated_context_id(name: str, message: str) -> str:
    """Return a conversation id that is the same on every run of an evaluation.

    The id ends up in the run history, which is part of the key that simulated
    responses are cached under.
    """
    return str(uuid5(NAMESPACE_OID, f"{name}\n{message}"))
