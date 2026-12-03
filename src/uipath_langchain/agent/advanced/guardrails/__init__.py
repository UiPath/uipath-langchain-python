"""Run ``agent.json`` guardrails on an advanced agent as middleware.

Each built-in validator guardrail and its action become one
``AgentJsonGuardrailMiddleware``, built on the same mixin as the coded-agent
middlewares, so the checks, actions and spans are theirs. A custom
(deterministic) guardrail becomes an ``AgentJsonDeterministicGuardrailMiddleware``,
which evaluates its rules locally the way the standard path does. Each validator
runs at the stages the standard path uses. The main agent gets every scope;
subagents get LLM and Tool scope only, so Agent-scope checks run once per run,
on the run's input and final output.

Escalate maps onto the middleware ``EscalateAction``: the app and folder as on the
standard path, and the recipient resolved up front when it needs nothing at run
time (user, group, email, workload, round robin), or when the escalation fires
for an asset or an argument recipient. Argument recipients read the run's input,
which the advanced agent wrapper keeps in state for them (``AgentInputStateMiddleware``).
Tool-output recipients are left unassigned, as on the standard path. A recipient
that can't be resolved ends the run.

Filter removes the guardrail's fields from a tool call's arguments or result, as
on the standard path; on any other scope a violation ends the run.

Known gaps, where the shared middleware differs from the standard path; to be
closed in the shared middleware, for coded agents too:

- Content: an LLM input check reads the whole conversation on every model call,
  a subagent's brief included; LLM and Agent output checks read the answer's
  text only, not its tool-call arguments, so an autonomous agent's structured
  output (the ``end_execution`` call) isn't checked.
- Escalate: resuming evaluates the content again, so a detector that passes on
  the replay skips the reviewer's decision; a tool output escalation runs the
  tool again on resume; a reviewer's edit of tool-call arguments, structured
  output or a tool result isn't applied.
- Failures: a guardrail that can't be evaluated is logged and the content goes
  through.

Tool scope covers the tools an agent definition can select. deepagents' built-in
workspace tools (``write_file``, ``edit_file`` and the others) aren't among them,
so a Tool-scope guardrail never sees them. In particular, text saved with
``write_file`` and turned into an attachment with Create File's ``filePath``
reaches a Create File guardrail as a path, not as its content. Validators that
scan files see it on the Create File output. To keep it out of Tool scope's
blind spot, switch the workspace tools off in the agent's built-in tool settings.

Modules:

- ``_builder``: converts the guardrails and splits them between the main agent
  and subagents.
- ``_middleware``: one built-in validator guardrail as middleware hooks;
  ``_deterministic``: one custom guardrail.
- ``_escalate``: the Escalate action and its recipient.
- ``_filter``: the Filter action.
"""

from ._builder import AdvancedAgentGuardrails, build_advanced_agent_guardrails
from ._deterministic import AgentJsonDeterministicGuardrailMiddleware
from ._escalate import AgentJsonEscalateAction
from ._middleware import AgentJsonGuardrailMiddleware

__all__ = [
    "AdvancedAgentGuardrails",
    "AgentJsonDeterministicGuardrailMiddleware",
    "AgentJsonEscalateAction",
    "AgentJsonGuardrailMiddleware",
    "build_advanced_agent_guardrails",
]
