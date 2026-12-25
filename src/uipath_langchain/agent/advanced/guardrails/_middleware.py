"""The middleware that runs one ``agent.json`` guardrail on an advanced agent."""

import ast
import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from pydantic import BaseModel
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    GuardrailAttachment,
    GuardrailScope,
)
from uipath.platform.guardrails.decorators import (
    GuardrailAction,
    GuardrailExecutionStage,
)

from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.messages.guardrail_payloads import ForkTask, Payload
from uipath_langchain.agent.react.guardrails.guardrails_subgraph import (
    _VALIDATOR_ALLOWED_STAGES,
)
from uipath_langchain.agent.tools.internal_tools.create_file_tool import (
    CreateFileTool,
)
from uipath_langchain.agent.tools.internal_tools.workspace_path import (
    checking_workspace_reads,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
    _get_tool_message_content,
)

from ._create_file import (
    create_file_args_after_review,
    create_file_payload,
    unchecked_rest,
)
from ._escalate import _publish_agent_input
from ._filter import tool_output_is_object

logger = logging.getLogger(__name__)


class AgentJsonGuardrailMiddleware(BuiltInGuardrailMiddlewareMixin):
    """One ``agent.json`` built-in validator guardrail, as middleware hooks.

    Args:
        guardrail: The guardrail as ``agent.json`` declares it.
        action: The middleware action its ``agent.json`` action maps to.
        scopes: The scopes to hook, a subset of the guardrail's own.
        hook_name: Prefix of the hook names, unique within one agent.
        tool_names: The tools Tool scope checks; the selector's names if omitted.
        create_files: The agent's Create File tools that read ``filePath`` from
            a workspace, by name: a check of such a call reads the file's text.
    """

    def __init__(
        self,
        guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
        action: GuardrailAction,
        scopes: Sequence[GuardrailScope],
        hook_name: str,
        tool_names: Sequence[str] | None = None,
        *,
        create_files: Mapping[str, CreateFileTool] | None = None,
    ) -> None:
        """Build the hooks for ``scopes``."""
        self._create_files = create_files or {}
        self._guardrail = guardrail
        self._name = guardrail.name
        self.action = action
        self.scopes = list(scopes)
        self.enabled_for_evals = guardrail.enabled_for_evals
        self._tool_stage = _stage_for(getattr(guardrail, "validator_type", ""))
        if tool_names is None and guardrail.selector:
            tool_names = guardrail.selector.match_names
        self._tool_names = self._resolve_tool_names(tool_names)
        if GuardrailScope.TOOL in self.scopes and not self._tool_names:
            logger.warning(
                "Guardrail '%s' has Tool scope but names no tool; skipping that scope.",
                guardrail.name,
            )
            self.scopes.remove(GuardrailScope.TOOL)
        self._middleware_instances = self._build_scope_instances(hook_name)

    def __iter__(self) -> Iterator[AgentMiddleware[Any, Any]]:
        """Iterate over the hooks, so the instance can be unpacked into a list."""
        return iter(self._middleware_instances)

    def _attachments_for(
        self,
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        state: Mapping[str, Any] | None,
        tool_args: Any = None,
        tool_result: Any = None,
        input_messages: Sequence[BaseMessage] = (),
    ) -> list[GuardrailAttachment] | None:
        _publish_agent_input(state)
        return super()._attachments_for(
            scope=scope,
            stage=stage,
            state=state,
            tool_args=tool_args,
            tool_result=tool_result,
            input_messages=input_messages,
        )

    async def _run_tool_guardrail(
        self, request: ToolCallRequest, handler: Any
    ) -> ToolMessage | Command[Any]:
        with checking_workspace_reads(str(request.tool_call.get("id"))):
            return await super()._run_tool_guardrail(request, handler)

    async def _tool_input_payload(
        self, tool_call: Mapping[str, Any], args: str | dict[str, Any]
    ) -> str | dict[str, Any]:
        return await create_file_payload(
            self._create_files,
            self._guardrail,
            self._name,
            tool_call,
            args,
        )

    def _tool_args_after_review(
        self,
        tool_call: Mapping[str, Any],
        args: str | dict[str, Any],
        payload: str | dict[str, Any],
        modified: str | dict[str, Any] | None,
    ) -> str | dict[str, Any] | None:
        tool = self._create_files.get(sanitize_tool_name(tool_call.get("name", "")))

        def rest(file_path: str, shown: str) -> str:
            if tool is None or tool.workspace is None:
                return ""
            return unchecked_rest(tool.workspace.cwd, file_path, shown)

        return create_file_args_after_review(
            args, payload, modified, reviewed=self._pauses, rest=rest
        )

    def _extract_tool_output_data(
        self, result: ToolMessage | Command[Any]
    ) -> dict[str, Any]:
        tool_output_is_object.set(_is_object(_get_tool_message_content(result)))
        return super()._extract_tool_output_data(result)

    def _run_output_action(
        self, state: Mapping[str, Any], hook_name: str
    ) -> dict[str, Any] | None:
        _publish_agent_input(state)
        return super()._run_output_action(state, hook_name)

    def _check_messages(
        self,
        messages: list[BaseMessage],
        scope: GuardrailScope | None = None,
        stage: GuardrailExecutionStage | None = None,
        input_text: Payload | None = None,
        attachments: list[GuardrailAttachment] | None = None,
        *,
        beside_node: bool = False,
        fork_task: ForkTask | None = None,
    ) -> list[GuardrailAttachment] | None:
        """Check messages; Agent input only on the first pass of a run."""
        if (
            scope == GuardrailScope.AGENT
            and stage == GuardrailExecutionStage.PRE
            and any(isinstance(m, AIMessage) for m in messages)
        ):
            return None
        return super()._check_messages(
            messages,
            scope=scope,
            stage=stage,
            input_text=input_text,
            attachments=attachments,
            beside_node=beside_node,
            fork_task=fork_task,
        )

    def _check_agent_output(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        structured = state.get("structured_response")
        if structured is None:
            return super()._check_agent_output(state)
        if isinstance(structured, BaseModel):
            data = structured.model_dump(mode="json")
        else:
            data = structured
        text = json.dumps(data)
        answer = AIMessage(content=text)
        self._check_messages(
            [answer],
            scope=GuardrailScope.AGENT,
            stage=GuardrailExecutionStage.POST,
            input_text=self._last_input_text(state.get("messages", [])),
            attachments=self._attachments_for(
                scope=GuardrailScope.AGENT,
                stage=GuardrailExecutionStage.POST,
                state=state,
            ),
        )
        if answer.content == text:
            return None
        try:
            reviewed = json.loads(str(answer.content))
        except ValueError:
            logger.warning(
                "Guardrail '%s': the reviewed output is not JSON; kept the original.",
                self._name,
            )
            return None
        if isinstance(structured, BaseModel):
            reviewed = type(structured).model_validate(reviewed)
        return {"structured_response": reviewed}


def _is_object(content: Any) -> bool:
    """Whether a tool's content is a JSON object, parsed as the extractor parses it."""
    if not isinstance(content, str):
        return isinstance(content, dict)
    for parse in (json.loads, ast.literal_eval):
        try:
            return isinstance(parse(content), dict)
        except (ValueError, SyntaxError, TypeError):
            continue
    return False


def _stage_for(validator_type: str) -> GuardrailExecutionStage:
    """The stages this validator runs at."""
    allowed = _VALIDATOR_ALLOWED_STAGES.get(
        validator_type, {ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION}
    )
    if allowed == {ExecutionStage.PRE_EXECUTION}:
        return GuardrailExecutionStage.PRE
    if allowed == {ExecutionStage.POST_EXECUTION}:
        return GuardrailExecutionStage.POST
    return GuardrailExecutionStage.PRE_AND_POST
