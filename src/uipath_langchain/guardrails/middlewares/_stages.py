"""One guardrail's check and action, for a host that is not a LangChain agent.

``create_agent`` runs a guardrail through the hooks ``BuiltInGuardrailMiddlewareMixin``
builds. A host with its own graph, such as the low-code agent, places the check and
the action in its own nodes and calls them through ``GuardrailStages``: the
evaluation, the verdict saved for the action's node, the action's dispatch and
the spans are the ones coded and advanced agents run.
"""

import asyncio
import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from langgraph.errors import GraphBubbleUp
from uipath.core.guardrails import (
    DeterministicGuardrail,
    GuardrailScope,
    GuardrailValidationResult,
)
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    DetectionScope,
    GuardrailAttachment,
)
from uipath.platform.guardrails.decorators import (
    GuardrailAction,
    GuardrailExecutionStage,
)

from uipath_langchain.agent.attachments.job_attachments import files_read

from ._base import BuiltInGuardrailMiddlewareMixin, _saved_attachments
from ._grouping import guardrail_stage, guardrails_in_use
from ._options import GuardrailOptions
from ._verdicts import _acting_on, _saving_verdicts

__all__ = ["Check", "GuardrailOptions", "GuardrailStages", "HostedGuardrail"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Check:
    """What one evaluation decided.

    Attributes:
        result: The guardrail's result; always a pass or a failure.
        verdict: Set when the check failed: what the action's node needs, as
            checkpointable data (the result, the payload, the files sent, the
            check's time and span container).
        files_read: The files the service read, for the host's record of the
            files an LLM input check has already sent.
    """

    result: GuardrailValidationResult
    verdict: dict[str, Any] | None
    files_read: list[GuardrailAttachment] | None = None

    @property
    def passed(self) -> bool:
        """Whether the checked content may go on unchanged."""
        return self.verdict is None


class HostedGuardrail(BuiltInGuardrailMiddlewareMixin):
    """One guardrail on the shared logic, without LangChain hooks.

    It builds no hook: the host calls its check and action through
    ``GuardrailStages`` from nodes of its own. Building one turns on the
    grouping of guardrail spans into stage containers.

    Args:
        guardrail: A built-in validator, or a custom guardrail's rules.
        action: The action taken on a violation.
        scopes: The scopes the host checks.
        tool_names: The tools a Tool scope check guards.
        tool_stage: The Tool scope stages checked.
        detection_scope: Which content a built-in validator evaluates.
        options: What the host changes in the shared logic.
        files_sent_key: The key under which an LLM input check records the
            files it sent.
    """

    def __init__(
        self,
        guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
        action: GuardrailAction,
        *,
        scopes: Sequence[GuardrailScope],
        tool_names: Sequence[str] | None = None,
        tool_stage: GuardrailExecutionStage = GuardrailExecutionStage.PRE_AND_POST,
        detection_scope: DetectionScope | None = None,
        options: GuardrailOptions | None = None,
        files_sent_key: str = "",
    ) -> None:
        """Set what the shared logic reads; build no hook."""
        self._guardrail = guardrail
        self._name = guardrail.name
        self.action = action
        self.scopes = list(scopes)
        self._tool_names = self._resolve_tool_names(tool_names)
        self._tool_stage = tool_stage
        self.detection_scope = detection_scope
        self.guardrail_options = options if options is not None else GuardrailOptions()
        self._files_sent_key = files_sent_key
        guardrails_in_use()


class GuardrailStages:
    """The check and the action of one guardrail, called from the host's nodes.

    ``guardrail`` is a ``BuiltInGuardrailMiddlewareMixin`` built without its
    LangChain hooks. The host owns what each stage checks and how an edit is
    written back to its state.
    """

    def __init__(self, guardrail: BuiltInGuardrailMiddlewareMixin) -> None:
        """Wrap ``guardrail``, typically a ``HostedGuardrail``."""
        self._guardrail = guardrail

    @property
    def guardrail(self) -> BuiltInGuardrailMiddlewareMixin:
        """The guardrail whose check and action run here."""
        return self._guardrail

    @property
    def name(self) -> str:
        """The guardrail's name."""
        return self._guardrail._name

    async def check(
        self,
        payload: str | dict[str, Any],
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        attachments: list[GuardrailAttachment] | None = None,
        tool_args: dict[str, Any] | None = None,
        component: str | None = None,
        call_id: str | None = None,
        unevaluated: GuardrailValidationResult | None = None,
    ) -> Check:
        """Evaluate ``payload`` in the stage's container; never act.

        Runs off the event loop. A result that is neither a pass nor a failure
        ends the run, as does a check that cannot run.

        Args:
            payload: The text a built-in validator reads, or a custom rule's data.
            scope: Agent, LLM or Tool.
            stage: Before or after the guarded step.
            attachments: The files to send; ``None`` says nothing about files.
            tool_args: A tool call's arguments, for rules checking its output.
            component: The guarded tool's name, for the container and the action.
            call_id: The tool call's id, so the container joins its Tool call span.
            unevaluated: A result to record in the container without asking the
                service, for a host that finds nothing to check.

        Returns:
            The result, with a verdict to save when the check failed.
        """
        mw = self._guardrail
        with (
            mw._guardrail_errors(),
            guardrail_stage(
                scope,
                stage,
                beside_node=True,
                component=component,
                call_id=call_id,
                execution_id=mw.guardrail_options.container_execution_id,
            ),
            _saving_verdicts() as saved,
        ):
            if unevaluated is not None:
                result, sent = unevaluated, None
            else:
                result, sent = await asyncio.to_thread(
                    mw._evaluated_with_files,
                    payload,
                    attachments,
                    scope,
                    stage,
                    tool_args,
                    component=component,
                )
            mw._handle_validation_result(
                result,
                payload,
                scope=scope,
                stage=stage,
                component=component,
                attachments=sent,
            )
        return Check(
            result=result,
            verdict=saved[0] if saved else None,
            files_read=files_read(result, sent) if sent else None,
        )

    def act(
        self,
        verdict: Mapping[str, Any],
        data: str | dict[str, Any],
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        component: str | None = None,
        input_payload: str | None = None,
    ) -> str | dict[str, Any] | None:
        """Run the guardrail's action on a saved ``verdict``; never evaluate.

        The action's span goes in the container the check ran in. An action that
        pauses the run is tracked as a review: the tracker is told when it waits
        and when it is decided. Replaying this call after a resume evaluates
        nothing and creates nothing.

        Args:
            verdict: ``Check.verdict`` as the host saved it.
            data: The flagged content the action receives.
            scope: Agent, LLM or Tool.
            stage: Before or after the guarded step.
            component: The guarded tool's name.
            input_payload: For an output check, the input that produced it.

        Returns:
            The content the action changed, or ``None`` when it changed nothing.

        Raises:
            AgentRuntimeError: The action blocked the content.
        """
        mw = self._guardrail
        with (
            mw._guardrail_errors(),
            _acting_on(verdict),
            guardrail_stage(
                scope,
                stage,
                beside_node=True,
                component=component,
                execution_id=mw.guardrail_options.container_execution_id,
            ),
        ):
            return mw._handle_validation_result(
                GuardrailValidationResult.model_validate(verdict["result"]),
                data,
                scope=scope,
                stage=stage,
                component=component,
                input_payload=input_payload,
                attachments=_saved_attachments(verdict),
            )

    @contextmanager
    def acting(
        self,
        verdict: Mapping[str, Any],
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        component: str | None = None,
    ) -> Generator[None]:
        """Run a host's own step as part of the action on a saved ``verdict``.

        A step such as creating a review task belongs to the action, but runs
        where the host runs it. One that raises is reported as the action
        raising, from the check's container: the container ends failed, while
        this process holds it open, and an observer is told. The error is
        raised unchanged.

        Args:
            verdict: ``Check.verdict`` as the host saved it.
            scope: Agent, LLM or Tool.
            stage: Before or after the guarded step.
            component: The guarded tool's name.
        """
        mw = self._guardrail
        try:
            yield
        except GraphBubbleUp:
            raise
        except Exception as error:
            try:
                with (
                    _acting_on(verdict),
                    guardrail_stage(
                        scope,
                        stage,
                        beside_node=True,
                        component=component,
                        execution_id=mw.guardrail_options.container_execution_id,
                    ),
                ):
                    mw._action_step_failed(error, verdict, scope, stage, component)
            except Exception as failure:
                logger.warning(
                    "Could not report a failed step of guardrail '%s' (%s)",
                    mw._name,
                    type(failure).__name__,
                )
            raise
