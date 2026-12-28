"""Whether the current run is an evaluation, where nobody can answer a tool."""

from contextvars import ContextVar

# The runtime sets it for each run. Tools read it, and never the job's environment.
eval_run: ContextVar[bool] = ContextVar("eval_run", default=False)
