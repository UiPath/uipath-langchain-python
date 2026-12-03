"""LangChain governance callback handler.

A :class:`langchain_core.callbacks.BaseCallbackHandler` that calls a
framework-agnostic :class:`~uipath.core.adapters.EvaluatorProtocol`
on the model and tool lifecycle.

Wiring lives in :class:`UiPathLangGraphRuntimeFactory`: passing an
``evaluator`` to ``new_runtime`` causes the factory to build this
handler and hand it to :class:`UiPathLangGraphRuntime` through the
existing ``callbacks`` constructor arg. No adapter registry, no global
state, no import-time mutation.

Intercepts:

- ``on_llm_start`` / ``on_chat_model_start`` / ``on_llm_end`` → BEFORE_MODEL / AFTER_MODEL
- ``on_tool_start`` / ``on_tool_end``                         → TOOL_CALL / AFTER_TOOL

Chain-level boundaries (BEFORE_AGENT / AFTER_AGENT) are intentionally
*not* fired from here — they are owned by the governance host that
drives the agent. ``ignore_chain = True`` makes LangChain skip chain
notifications entirely, avoiding duplicate boundary evaluations.

Audit emission and enforcement (raising
:class:`GovernanceBlockException` on DENY) are owned by the evaluator
itself. This module just hooks the framework callbacks, extracts the
data, and calls ``evaluator.evaluate_*``; block exceptions propagate,
everything else is logged and swallowed so a governance bug never
breaks an agent run.

ESCALATE (enforce mode only — the evaluator demotes it to AUDIT in audit
mode) is the one verdict acted on here: when an ``escalation`` action is
configured, the violation is handed to
:class:`~uipath_langchain.guardrails.escalate_action.EscalateAction`, which
suspends the run with ``interrupt(CreateEscalation(...))`` so an Action
Center task is created. Approve continues the run unchanged (a callback
cannot rewrite the prompt or tool arguments); Reject raises
:class:`GovernanceBlockException`. LangGraph's ``GraphBubbleUp`` (the
interrupt signal) always propagates.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    Generation,
    GenerationChunk,
    LLMResult,
)
from langgraph.errors import GraphBubbleUp
from uipath.core.adapters import EvaluatorProtocol
from uipath.core.governance.exceptions import GovernanceBlockException
from uipath.core.governance.models import Action, AuditRecord
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails.decorators import GuardrailBlockException

from uipath_langchain.guardrails._action_context import (
    GuardrailActionContext,
    _action_context,
)
from uipath_langchain.guardrails.enums import GuardrailExecutionStage, GuardrailScope
from uipath_langchain.guardrails.escalate_action import EscalateAction

GenerationLike = Generation | ChatGeneration | GenerationChunk | ChatGenerationChunk

logger = logging.getLogger(__name__)

# Cap on the text scanned per model hook, so a long history / runaway
# response can't blow scan-time budgets.
_BEFORE_MODEL_TEXT_CAP = 64000


class GovernanceCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that fires governance evaluation.

    The evaluator owns audit emission and DENY-raising. Each ``on_*``
    callback only extracts the relevant payload and calls the matching
    ``evaluate_*`` method; :class:`GovernanceBlockException` is allowed
    to propagate, anything else is logged and swallowed.
    """

    run_inline: bool = True
    raise_error: bool = True
    ignore_llm: bool = False
    # Chain-level events (BEFORE_AGENT / AFTER_AGENT) are owned by the
    # governance host, so this handler skips them to avoid duplicate
    # boundary evaluations.
    ignore_chain: bool = True
    ignore_agent: bool = False
    ignore_retriever: bool = True
    ignore_retry: bool = True
    ignore_chat_model: bool = False
    ignore_custom_event: bool = True

    def __init__(
        self,
        evaluator: EvaluatorProtocol,
        agent_name: str,
        session_id: str,
        escalation: EscalateAction | None = None,
    ) -> None:
        """Initialize the handler.

        Args:
            evaluator: Policy evaluator called on every model / tool hook.
            agent_name: Agent name reported to the evaluator.
            session_id: Runtime id reported to the evaluator.
            escalation: Action used to escalate an ESCALATE verdict to an
                Action Center task. When ``None``, ESCALATE is logged and the
                run continues.
        """
        self._evaluator = evaluator
        self._agent_name = agent_name
        self._session_id = session_id
        self._escalation = escalation
        # ``trace_id`` is intentionally NOT held here. Trace correlation
        # is owned by the layer below: OTel-backed sinks read the live
        # span via ``trace.get_current_span()`` on the caller's thread;
        # HTTP-bound consumers resolve the canonical trace id at call
        # time. The callback handler is env-free and just forwards
        # extracted payload to the evaluator.
        self._session_state: dict[str, Any] = {"tool_calls": 0, "llm_calls": 0}
        # Tool name lookup keyed by LangChain ``run_id`` so ``on_tool_end``
        # can report the actual tool name to AFTER_TOOL evaluation.
        self._tool_runs: dict[str, str] = {}

    # ----- Escalation ------------------------------------------------------

    def _escalate_if_needed(
        self,
        record: object,
        *,
        data: str | dict[str, Any],
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        component: str | None = None,
    ) -> None:
        """Escalate an ESCALATE verdict to an Action Center task.

        Suspends the run via ``EscalateAction`` (``interrupt`` raises
        ``GraphInterrupt``, which the caller must let propagate). On resume
        Approve returns and the run continues; Reject is re-raised as
        :class:`GovernanceBlockException` so it terminates like a DENY.
        """
        if (
            not isinstance(record, AuditRecord)
            or record.final_action != Action.ESCALATE
        ):
            return
        matched = [
            e for e in record.evaluations if e.matched and e.action == Action.ESCALATE
        ] or [e for e in record.evaluations if e.matched]
        rule = matched[0] if matched else None
        rule_id = rule.rule_id if rule else "POLICY"
        rule_name = rule.rule_name if rule else "Governance Policy"
        if self._escalation is None:
            logger.warning(
                "Governance rule '%s' requires escalation but no escalation "
                "app is configured; continuing.",
                rule_name,
            )
            return
        result = GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason=(rule.detail if rule else "") or "Governance policy violation",
        )
        token = _action_context.set(
            GuardrailActionContext(
                scope=scope,
                execution_stage=stage,
                component=component,
                description=rule.description if rule else None,
            )
        )
        try:
            self._escalation.handle_validation_result(result, data, rule_name)
        except GuardrailBlockException as e:
            raise GovernanceBlockException(
                f"Governance escalation for rule '{rule_name}' was rejected: "
                f"{e.detail}",
                audit_record=record,
                rule_id=rule_id,
                rule_name=rule_name,
            ) from e
        finally:
            _action_context.reset(token)

    # ----- LLM callbacks ---------------------------------------------------

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        """Evaluate BEFORE_MODEL rules at LLM start (non-chat completion).

        ``prompts`` is a LangChain *batch* of independent completion
        requests (``BaseLLM.generate(prompts=[...])``), not turns of a
        single conversation. Every prompt is evaluated so a governed
        request cannot bypass BEFORE_MODEL merely by not being the last
        item in the batch; any DENY propagates.
        """
        try:
            self._session_state["llm_calls"] = (
                self._session_state.get("llm_calls", 0) + 1
            )
            for prompt in prompts:
                model_input = prompt[:_BEFORE_MODEL_TEXT_CAP]
                record = self._evaluator.evaluate_before_model(
                    model_input=model_input,
                    agent_name=self._agent_name,
                    runtime_id=self._session_id,
                )
                self._escalate_if_needed(
                    record,
                    data=model_input,
                    scope=GuardrailScope.LLM,
                    stage=GuardrailExecutionStage.PRE,
                )
        except (GovernanceBlockException, GraphBubbleUp):
            raise
        except Exception as e:
            logger.warning("on_llm_start governance check failed (continuing): %s", e)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        **kwargs: Any,
    ) -> None:
        """Evaluate BEFORE_MODEL rules for chat models.

        ``messages`` is LangChain's nested batch shape
        ``list[list[BaseMessage]]``: the **outer** list is the batch of
        independent requests, each **inner** list is one request's full
        message history. Every batch item is evaluated so an earlier
        independent request cannot bypass BEFORE_MODEL, but within each
        item only the **latest message** is scanned — not the full
        history. The LLM still receives the entire history (this
        callback doesn't mutate ``messages``); scoping to the newest
        message keeps a violation in an earlier turn from re-firing on
        every later turn that still carries it for context. Any DENY
        propagates.

        List-of-blocks content (multimodal, function-call, tool_use,
        extended thinking) is walked via :meth:`_extract_block_text` so
        dict-syntax noise from ``str(list)`` doesn't leak into the
        regex-scanned blob.
        """
        try:
            self._session_state["llm_calls"] = (
                self._session_state.get("llm_calls", 0) + 1
            )
            for message_list in messages:
                model_input = self._latest_message_input(message_list)
                record = self._evaluator.evaluate_before_model(
                    model_input=model_input,
                    agent_name=self._agent_name,
                    runtime_id=self._session_id,
                )
                self._escalate_if_needed(
                    record,
                    data=model_input,
                    scope=GuardrailScope.LLM,
                    stage=GuardrailExecutionStage.PRE,
                )
        except (GovernanceBlockException, GraphBubbleUp):
            raise
        except Exception as e:
            logger.warning(
                "on_chat_model_start governance check failed (continuing): %s", e
            )

    @staticmethod
    def _latest_message_input(message_list: list[BaseMessage]) -> str:
        """Extract content from the most-recent message of one batch item.

        ``message_list`` is a single request's full message stack — one
        inner list of LangChain's ``list[list[BaseMessage]]`` batch
        shape. We take its last entry. For string content, that's used
        directly; for list-of-blocks content, :meth:`_extract_block_text`
        pulls the text / arguments / input / thinking fields cleanly.

        Returns ``""`` (empty) when the message stack is empty or the
        last message carries no extractable content.
        """
        if not message_list:
            return ""
        last_msg = message_list[-1]
        # BaseMessage exposes ``.content``; dict-shaped messages
        # (LangGraph state, raw OpenAI format) carry it under the same
        # key.
        content = getattr(last_msg, "content", None)
        if content is None and isinstance(last_msg, dict):
            content = last_msg.get("content")
        if isinstance(content, str):
            return content[:_BEFORE_MODEL_TEXT_CAP]
        if isinstance(content, list):
            return GovernanceCallbackHandler._blocks_to_text(content)
        return ""

    @staticmethod
    def _blocks_to_text(content: list[str | dict[str, Any]]) -> str:
        """Concatenate governance-relevant text from a list of content blocks.

        Walks list-of-blocks message content (multimodal, function-call,
        tool_use, extended thinking) via :meth:`_extract_block_text`,
        capping the joined result at ``_BEFORE_MODEL_TEXT_CAP``.
        """
        pieces = (
            GovernanceCallbackHandler._extract_block_text(block)
            for block in content
            if isinstance(block, dict)
        )
        return GovernanceCallbackHandler._join_within_cap(pieces, "\n")

    @staticmethod
    def _join_within_cap(pieces: Iterable[str], sep: str) -> str:
        """Join non-empty ``pieces`` with ``sep``, stopping at the text cap.

        Shared accumulator for the model-input/output scan blobs: appends
        pieces until ``_BEFORE_MODEL_TEXT_CAP`` characters are reached
        (counting the separator), then caps the joined result.
        """
        out: list[str] = []
        remaining = _BEFORE_MODEL_TEXT_CAP
        for piece in pieces:
            if remaining <= 0:
                break
            if piece:
                out.append(piece)
                remaining -= len(piece) + len(sep)
        return sep.join(out)[:_BEFORE_MODEL_TEXT_CAP]

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Evaluate AFTER_MODEL rules at LLM end.

        Concatenates text from every generation. The result is capped at
        ``_BEFORE_MODEL_TEXT_CAP`` to match the BEFORE_MODEL budget, so
        batched calls or a runaway single response can't blow scan budgets.
        """
        try:
            model_output = self._collect_generations_text(response)
            record = self._evaluator.evaluate_after_model(
                model_output=model_output,
                agent_name=self._agent_name,
                runtime_id=self._session_id,
            )
            self._escalate_if_needed(
                record,
                data=model_output,
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.POST,
            )
        except (GovernanceBlockException, GraphBubbleUp):
            raise
        except Exception as e:
            logger.warning("on_llm_end governance check failed (continuing): %s", e)

    def _collect_generations_text(self, response: LLMResult) -> str:
        """Concatenate text across all generations, capped at the text budget."""
        pieces = (
            self._extract_generation_text(gen)
            for gen_list in response.generations
            for gen in gen_list
        )
        return self._join_within_cap(pieces, "")

    @staticmethod
    def _extract_generation_text(gen: GenerationLike) -> str:
        """Return the text payload of a LangChain generation.

        ``Generation.text`` is set from ``message.content`` only when content
        is a plain ``str``. For chat models whose content is a list of
        content blocks (multimodal, tool calls, "submit final answer"
        function calls, extended thinking) ``.text`` is ``""``. In that case
        walk ``gen.message.content`` so the governance evaluator sees the
        actual assistant text.
        """
        if isinstance(gen, (ChatGeneration, ChatGenerationChunk)):
            content = gen.message.content
            if isinstance(content, list):
                parts = [
                    GovernanceCallbackHandler._extract_block_text(block)
                    for block in content
                    if isinstance(block, dict)
                ]
                joined = "\n".join(p for p in parts if p)
                if joined:
                    return joined
        return gen.text or ""

    @staticmethod
    def _extract_block_text(block: dict[str, Any]) -> str:
        """Return any governance-relevant text from a content block.

        Covers the common block shapes across providers:

        - ``{"type": "text", "text": "..."}`` — plain text block.
        - ``{"type": "function_call", "arguments": "<json>"}`` — OpenAI
          function call; ``arguments`` is JSON-encoded and routinely
          carries the user-visible reply (e.g. ``end_execution(content=...)``
          tools used as a "submit final answer" pattern).
        - ``{"type": "tool_use", "input": {...}}`` — Anthropic tool use;
          string values in ``input`` are the assistant's outgoing payload.
        - ``{"type": "thinking", "thinking": "..."}`` — Claude extended
          thinking (governance-relevant: hidden reasoning can also leak
          commitments and PII).

        Metadata-only keys (``id``, ``call_id``, ``name``, ``status``,
        ``type``, ...) are excluded so the scanned text isn't padded with
        opaque identifiers that could false-positive a rule.
        """
        parts: list[str] = []
        text_value = block.get("text")
        if isinstance(text_value, str):
            parts.append(text_value)
        arguments_value = block.get("arguments")
        if isinstance(arguments_value, str):
            parts.append(arguments_value)
        thinking_value = block.get("thinking")
        if isinstance(thinking_value, str):
            parts.append(thinking_value)
        input_value = block.get("input")
        if isinstance(input_value, dict):
            parts.extend(v for v in input_value.values() if isinstance(v, str))
        return "\n".join(p for p in parts if p)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        logger.warning("LLM error in governed session %s: %s", self._session_id, error)

    # ----- Tool callbacks --------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Evaluate TOOL_CALL rules at tool start.

        ``run_id → tool_name`` is recorded so ``on_tool_end`` /
        ``on_tool_error`` can report the actual tool. If the evaluator
        BLOCKS, the tool is aborted, ``on_tool_end`` will not fire, and
        the mapping is dropped to keep ``_tool_runs`` from growing
        unbounded across blocked turns.
        """
        run_id = kwargs.get("run_id")
        run_id_str = str(run_id) if run_id is not None else None
        try:
            self._session_state["tool_calls"] = (
                self._session_state.get("tool_calls", 0) + 1
            )
            tool_name = (serialized or {}).get("name", "unknown")
            if run_id_str is not None:
                self._tool_runs[run_id_str] = tool_name
            tool_args = inputs or {"input": input_str}
            record = self._evaluator.evaluate_tool_call(
                tool_name=tool_name,
                tool_args=tool_args,
                agent_name=self._agent_name,
                runtime_id=self._session_id,
                session_state=self._session_state,
            )
            self._escalate_if_needed(
                record,
                data=tool_args,
                scope=GuardrailScope.TOOL,
                stage=GuardrailExecutionStage.PRE,
                component=tool_name,
            )
        except (GovernanceBlockException, GraphBubbleUp):
            # Tool will not run → no on_tool_end is coming. Drop the
            # mapping so it does not accumulate across blocked turns.
            if run_id_str is not None:
                self._tool_runs.pop(run_id_str, None)
            raise
        except Exception as e:
            logger.warning("on_tool_start governance check failed (continuing): %s", e)

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        """Evaluate AFTER_TOOL rules at tool end."""
        try:
            run_id = kwargs.get("run_id")
            tool_name = "unknown"
            if run_id is not None:
                tool_name = self._tool_runs.pop(str(run_id), "unknown")
            tool_result = str(output) if output is not None else ""
            record = self._evaluator.evaluate_after_tool(
                tool_name=tool_name,
                tool_result=tool_result,
                agent_name=self._agent_name,
                runtime_id=self._session_id,
            )
            self._escalate_if_needed(
                record,
                data=tool_result,
                scope=GuardrailScope.TOOL,
                stage=GuardrailExecutionStage.POST,
                component=tool_name,
            )
        except (GovernanceBlockException, GraphBubbleUp):
            raise
        except Exception as e:
            logger.warning("on_tool_end governance check failed (continuing): %s", e)

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        # Tool errored out — on_tool_end will not fire. Pop the mapping
        # so a session with many failing tool calls does not leak.
        run_id = kwargs.get("run_id")
        if run_id is not None:
            self._tool_runs.pop(str(run_id), None)
        logger.warning("Tool error in governed session %s: %s", self._session_id, error)
