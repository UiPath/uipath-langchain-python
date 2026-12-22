"""Earlier messages of a chat that never got an answer.

A user can stop a run, or a run can fail, before the user's message was checked,
and the message stays in the conversation. An agent-scope check would then let it
reach the model unread, as it reads the newest message only, and an LLM input check
would block every later message for it. So each run checks these messages first and
leaves out the ones a Block guardrail stops.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from uipath.platform.guardrails import (
    BaseGuardrail,
    BuiltInValidatorGuardrail,
    GuardrailScope,
)

from ..attachments.job_attachments import parse_attachments_from_conversation_messages
from ..messages.chat_exchange import user_text
from ..messages.guardrail_payloads import NO_TEXT_PLACEHOLDER
from .actions.base_action import GuardrailAction
from .attachment_refs import resolve_guardrail_attachments
from .guardrail_nodes import _evaluate_builtin_guardrail
from .stages import runs_at_stage
from .types import ExecutionStage, GuardrailEnforcementContext

logger = logging.getLogger(__name__)

_Check = tuple[BuiltInValidatorGuardrail, GuardrailAction, GuardrailScope]


def _unanswered(messages: Sequence[BaseMessage]) -> list[HumanMessage]:
    """The user's messages followed by another one instead of an answer."""
    return [
        message
        for message, following in pairwise(messages)
        if isinstance(message, HumanMessage) and isinstance(following, HumanMessage)
    ]


def _message_checks(
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
) -> list[_Check]:
    """The guardrails that can block a user's message, each at one scope."""
    checks: list[_Check] = []
    for guardrail, action in guardrails or []:
        if not (
            isinstance(guardrail, BuiltInValidatorGuardrail)
            and guardrail.selector is not None
            and action.action_type == "Block"
            and runs_at_stage(guardrail, ExecutionStage.PRE_EXECUTION)
        ):
            continue
        for scope in (GuardrailScope.AGENT, GuardrailScope.LLM):
            if scope in guardrail.selector.scopes:
                checks.append((guardrail, action, scope))
                break
    return checks


async def _passes(message: HumanMessage, check: _Check) -> bool:
    """Whether the guardrail lets the message through; not if it can't be checked."""
    guardrail, action, scope = check
    try:
        text = user_text(message).strip()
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
    """Run ``init_node`` without the unanswered messages a guardrail blocks."""
    checks = _message_checks(guardrails)
    if not checks:
        return init_node

    async def is_blocked(message: HumanMessage) -> bool:
        return not all(
            await asyncio.gather(*(_passes(message, check) for check in checks))
        )

    async def init(state: Any) -> Any:
        unanswered = _unanswered(state.messages)
        blocked = await asyncio.gather(*map(is_blocked, unanswered))
        left_out = {id(m) for m, stop in zip(unanswered, blocked, strict=True) if stop}
        if left_out:
            logger.info("Leaving %d unanswered messages out", len(left_out))
            messages = [m for m in state.messages if id(m) not in left_out]
            state = state.model_copy(update={"messages": messages})
        return init_node(state)

    return init
