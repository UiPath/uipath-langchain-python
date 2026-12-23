"""The seam new ontology tools arrive through: a toolset gives tools and says when to use them.

The inner sub-graph runs whatever tools its toolsets give, and its prompt lists
each toolset's guidance in the order the toolsets come, which is the order the
model should reach for them. A new kind of tool (the ontology's operations, a
search over records) is a new :class:`OntologyToolset`, registered with the
query; nothing that runs the tools or writes the prompt changes.
"""

from dataclasses import dataclass, field
from typing import Protocol, Sequence

from langchain_core.tools import BaseTool

from ..datafabric_tool.ontology.ontology_service_client import OntologyServiceClient
from ..datafabric_tool.ontology.ontology_service_sql import (
    OntologyServiceQueryExecutor,
)
from .core import OntologyGraph


@dataclass(frozen=True)
class ToolContext:
    """What a toolset builds its tools over: one loaded ontology and its service."""

    graph: OntologyGraph
    client: OntologyServiceClient
    ontology_id: str
    label: str
    executor: OntologyServiceQueryExecutor = field(init=False)

    def __post_init__(self) -> None:
        # One executor per ontology, shared by every toolset that sends SQL.
        object.__setattr__(
            self,
            "executor",
            OntologyServiceQueryExecutor(self.client, self.ontology_id, self.label),
        )


class OntologyToolset(Protocol):
    """A group of ontology tools and the prompt lines that say when to use them."""

    def tools(self, context: ToolContext) -> Sequence[BaseTool]:
        """The tools, built over ``context``."""
        ...

    def guidance(self) -> str:
        """Prompt lines: each tool by name and when to reach for it."""
        ...
