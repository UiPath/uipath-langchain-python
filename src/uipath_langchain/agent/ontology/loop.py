"""One bounded tool loop: a model with the ontology's tools working one task to a typed result.

Built on UiPath's agent graph (``uipath_langchain.agent.react.create_agent``): INIT, the model and
the tools in a loop, ended by its ``end_execution`` tool carrying the output schema, with UiPath's
guardrails and LLM-call limit. The result is the output model, validated by that graph.
"""

from __future__ import annotations

from typing import Any, Callable, Generic, Sequence, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

Result = TypeVar("Result", bound=BaseModel)


class Task(BaseModel):
    """What a loop is asked: the task in words and the ontology context it works from."""

    task: str = Field(description="The question or the explanation to check.")
    context: str = Field(
        "", description="The part of the ontology the task's words point to."
    )


class Answer(BaseModel):
    """A query's result: the answer and how complete it is."""

    answer: str = Field(
        description="The records and values that answer the question, as short plain text."
    )
    partial: bool = Field(
        False, description="True when a read was cut at a page limit (hasMore)."
    )


RAISED = "AGENT_RUNTIME.TERMINATION_LLM_RAISED_ERROR"


class ToolLoop(Generic[Result]):
    """``raised`` turns the model's own ``raise_error`` (what it calls when the ontology does not
    hold what is asked: "there are no invoices") into the result, so that answer reaches the caller
    instead of failing the run."""

    def __init__(
        self,
        model: Any,
        tools: Sequence[Any],
        system: str,
        output: type[Result],
        llm_calls: int = 20,
        guardrails: Sequence[Any] | None = None,
        raised: Callable[[str], Result] | None = None,
    ):
        from uipath_langchain.agent.react import AgentGraphConfig, create_agent

        def messages(state: Any) -> list[SystemMessage | HumanMessage]:
            return [
                SystemMessage(content=system),
                HumanMessage(
                    content=f"{state.task}\n\nOntology context:\n{state.context}"
                ),
            ]

        self.output = output
        self.raised = raised
        self._graph = create_agent(
            model,
            list(tools),
            messages,
            input_schema=Task,
            output_schema=output,
            config=AgentGraphConfig(llm_messages_limit=llm_calls),
            guardrails=guardrails,
        ).compile()

    async def run(
        self, task: str, context: str = "", config: RunnableConfig | None = None
    ) -> Result:
        try:
            result = await self._graph.ainvoke(Task(task=task, context=context), config)
        except Exception as error:
            info = getattr(error, "error_info", None)
            if (
                info is None
                or self.raised is None
                or getattr(info, "code", None) != RAISED
            ):
                raise
            return self.raised(" ".join(t for t in (info.title, info.detail) if t))
        return self.output.model_validate(result)
