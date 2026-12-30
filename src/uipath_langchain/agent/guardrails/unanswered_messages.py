"""Earlier messages and tool results of a chat that never got an answer.

They were never checked if their run stopped or failed first. An agent-scope check
would let them through, as it reads only the newest message, and an LLM input check
would block every later message for them. So each run leaves out the ones a Block
guardrail stops. A tool result keeps its place, as providers reject a call without one.
The files of a message left out are not checked again, or that check would block every
later message. A call whose run was stopped before it had a result gets one.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from uipath.platform.guardrails import (
    BaseGuardrail,
    BuiltInValidatorGuardrail,
    GuardrailScope,
)

from ..attachments.job_attachments import parse_attachments_from_conversation_messages
from ..messages.chat_exchange import user_text
from ..messages.guardrail_payloads import NO_TEXT_PLACEHOLDER, message_text
from .actions.base_action import GuardrailAction
from .attachment_refs import resolve_guardrail_attachments
from .guardrail_nodes import _evaluate_builtin_guardrail
from .stages import runs_at_stage
from .types import ExecutionStage, GuardrailEnforcementContext

logger = logging.getLogger(__name__)

_Check = tuple[BuiltInValidatorGuardrail, GuardrailAction, GuardrailScope]

LEFT_OUT_RESULT = "This tool result was left out by a guardrail."
NO_RESULT = "Stopped before there was a result. The tool may have run."


def _unanswered(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """The user's messages and tool results followed by another message of the user
    instead of an answer."""
    unanswered: list[BaseMessage] = []
    following: BaseMessage | None = None
    for message in reversed(messages):
        if isinstance(message, (HumanMessage, ToolMessage)) and isinstance(
            following, HumanMessage
        ):
            unanswered.append(message)
        if not isinstance(message, ToolMessage):
            following = message
    return unanswered


def _with_every_result(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """The messages, with a result for the tool calls that have none."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    complete: list[BaseMessage] = []
    for message in messages:
        complete.append(message)
        if isinstance(message, AIMessage):
            complete += [
                ToolMessage(
                    NO_RESULT,
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                )
                for call in message.tool_calls
                if call["id"] is not None and call["id"] not in answered
            ]
    return complete


def _block_checks(
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    *scopes: GuardrailScope,
) -> list[_Check]:
    """The guardrails that can block an input at one of the scopes, each at one."""
    checks: list[_Check] = []
    for guardrail, action in guardrails or []:
        if not (
            isinstance(guardrail, BuiltInValidatorGuardrail)
            and guardrail.selector is not None
            and action.action_type == "Block"
            and runs_at_stage(guardrail, ExecutionStage.PRE_EXECUTION)
        ):
            continue
        for scope in scopes:
            if scope in guardrail.selector.scopes:
                checks.append((guardrail, action, scope))
                break
    return checks


async def _passes(message: BaseMessage, check: _Check) -> bool:
    """Whether the guardrail lets the message through; not if it can't be checked."""
    guardrail, action, scope = check
    try:
        text = (
            user_text(message)
            if isinstance(message, HumanMessage)
            else message_text(message)
        ).strip()
        attachments = await resolve_guardrail_attachments(
            parse_attachments_from_conversation_messages([message]), guardrail
        )
        if not text and not attachments:
            return True
        result, _ = await _evaluate_builtin_guardrail(
            guardrail,
            text or NO_TEXT_PLACEHOLDER,
            attachments,
            action.termination_mode,
            GuardrailEnforcementContext(
                scope=scope,
                execution_stage=ExecutionStage.PRE_EXECUTION,
                action_type=action.action_type,
            ),
        )
    except Exception as e:
        logger.warning(
            "Guardrail '%s' could not check an unanswered message: %s",
            guardrail.name,
            type(e).__name__,
        )
        return False
    return result.result == "passed"


def leave_out_blocked_messages(
    init_node: Callable[[Any], Any],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
) -> Callable[[Any], Any]:
    """Run ``init_node`` without the unanswered messages and results a guardrail
    blocks, and with a result for every tool call."""
    user_checks = _block_checks(guardrails, GuardrailScope.AGENT, GuardrailScope.LLM)
    result_checks = _block_checks(guardrails, GuardrailScope.LLM)

    async def is_blocked(message: BaseMessage) -> bool:
        checks = result_checks if isinstance(message, ToolMessage) else user_checks
        return not all(
            await asyncio.gather(*(_passes(message, check) for check in checks))
        )

    async def init(state: Any) -> Any:
        unanswered = _unanswered(state.messages)
        blocked = await asyncio.gather(*map(is_blocked, unanswered))
        left_out = {id(m) for m, stop in zip(unanswered, blocked, strict=True) if stop}
        if left_out:
            logger.info("Leaving %d unanswered messages out", len(left_out))
        dropped = [m for m in state.messages if id(m) in left_out]
        messages = [
            m.model_copy(update={"content": LEFT_OUT_RESULT})
            if isinstance(m, ToolMessage) and id(m) in left_out
            else m
            for m in state.messages
            if isinstance(m, ToolMessage) or id(m) not in left_out
        ]
        state = state.model_copy(update={"messages": _with_every_result(messages)})
        update = init_node(state)
        # A file the user sends again is checked again.
        update["inner_state"]["left_out_files"] = {
            **dict.fromkeys(
                parse_attachments_from_conversation_messages(dropped), True
            ),
            **dict.fromkeys(
                parse_attachments_from_conversation_messages(state.messages), False
            ),
        }
        return update

    return init
