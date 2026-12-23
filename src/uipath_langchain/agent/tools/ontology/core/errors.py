"""Failures the ontology core raises, each with a message a model can act on.

A tool turns these into its answer, so the message names what was wrong and what
exists instead; it never carries a source table, a column binding or a stack.
"""

from difflib import get_close_matches
from typing import Iterable


class OntologyToolError(Exception):
    """A request the ontology cannot answer as asked; the message says what to change."""


class UnknownObjectError(OntologyToolError):
    """A name that is no object of the ontology."""

    def __init__(self, name: str, known: Iterable[str]) -> None:
        self.name = name
        self.suggestions = tuple(get_close_matches(name, list(known), n=3, cutoff=0.6))
        hint = (
            f" Did you mean {', '.join(self.suggestions)}?" if self.suggestions else ""
        )
        super().__init__(f"The ontology has no object called '{name}'.{hint}")


class NoPathError(OntologyToolError):
    """Two objects that no chain of links connects."""

    def __init__(self, source: str, target: str) -> None:
        self.source = source
        self.target = target
        super().__init__(
            f"No chain of links joins {source} to {target}: they cannot be "
            "combined in one statement."
        )
