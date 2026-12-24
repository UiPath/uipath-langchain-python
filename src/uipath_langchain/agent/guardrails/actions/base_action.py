from abc import ABC, abstractmethod
from copy import copy
from typing import TYPE_CHECKING, Any, Sequence, Union

from uipath.platform.guardrails import (
    BaseGuardrail,
    GuardrailScope,
    GuardrailTerminationMode,
)

from uipath_langchain.agent.guardrails.types import ExecutionStage

if TYPE_CHECKING:
    from uipath_langchain.agent.react.types import AgentGuardrailsGraphState

GuardrailActionNode = tuple[str, Any]

# A single node or an ordered sequence of nodes that will be chained with edges.
# When a sequence is returned the first node is the entry-point (the one the
# guardrail evaluation node routes to on failure) and the **last** node gets the
# outgoing edge to `next_node`.
GuardrailActionNodes = Union[GuardrailActionNode, Sequence[GuardrailActionNode]]


def files_let_through(state: "AgentGuardrailsGraphState") -> dict[str, Any]:
    """The update recording the files a failed LLM input check sent, as the run goes on."""
    pending = state.inner_state.guardrail_files_sent_pending
    if not pending:
        return {}
    return {
        "inner_state": {
            "guardrail_files_sent": pending,
            "guardrail_files_sent_pending": None,
        }
    }


class GuardrailAction(ABC):
    """Extensible action interface producing a node to enforce the action on guardrail validation failure."""

    guards_chat: bool = False
    """Whether the action is one ``for_chat`` returned."""

    handles_failed_check: bool = False
    """Whether the action also runs when the check raises, instead of ending the run."""

    asks_user: bool = False
    """Whether the action has the chat's user confirm the tool call."""

    def for_chat(self) -> "GuardrailAction":
        """The action as a guarded chat applies it."""
        action = copy(self)
        action.guards_chat = True
        return action

    def without_asking(self) -> "GuardrailAction":
        """The action for a tool the chat runs itself.

        The chat runs such a call as soon as the user confirms it, before an input
        they edited is checked again.
        """
        action = copy(self)
        action.asks_user = False
        return action

    @property
    @abstractmethod
    def action_type(self) -> str:
        """Return the action type identifier (e.g., 'Block', 'Log', 'Filter', 'Escalate', 'UserConfirmation')."""
        ...

    @property
    def termination_mode(self) -> GuardrailTerminationMode:
        """When the guardrail service may stop scanning; everything unless the action says so."""
        return GuardrailTerminationMode.EVALUATE_ALL

    @abstractmethod
    def action_node(
        self,
        *,
        guardrail: BaseGuardrail,
        scope: GuardrailScope,
        execution_stage: ExecutionStage,
        guarded_component_name: str,
    ) -> GuardrailActionNodes:
        """Create and return the Action node(s) to execute on validation failure.

        May return a single ``(name, callable)`` tuple or an ordered sequence of
        such tuples.  When a sequence is returned the nodes will be chained
        together with edges in the subgraph (first → second → … → next_node).
        """
        ...
