"""The ontology tools' core: the ontology as a graph, with no LangChain dependency.

Kept free of LangChain so a later MCP server can serve the same tools; a test
fails if a module here imports ``langchain`` or ``langgraph``.
"""

from .context import (
    OntologyContext,
    describe_object,
    objects_named_in,
    ontology_context,
    render_join_tree,
    render_overview,
    render_paths,
)
from .errors import NoPathError, OntologyToolError, UnknownObjectError
from .graph import OntologyGraph
from .loader import OntologyGraphSource, load_ontology_graph
from .model import BusinessObject, Link, PathStep, Property

__all__ = [
    "BusinessObject",
    "Link",
    "NoPathError",
    "OntologyContext",
    "OntologyGraph",
    "OntologyGraphSource",
    "OntologyToolError",
    "PathStep",
    "Property",
    "UnknownObjectError",
    "describe_object",
    "load_ontology_graph",
    "objects_named_in",
    "ontology_context",
    "render_overview",
    "render_join_tree",
    "render_paths",
]
