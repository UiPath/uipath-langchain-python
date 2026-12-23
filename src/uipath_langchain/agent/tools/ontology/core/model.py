"""The ontology's parts as the tools read them: objects, their properties, and links.

Plain values with no LangChain dependency, so the same core can later serve an
MCP server. Physical bindings are not modelled: SQL is written over business
objects and the Ontology service maps them to the source.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Property:
    """A property of an object: one column of the SQL table named as the object."""

    name: str
    type: str
    label: str | None = None
    description: str | None = None
    synonyms: tuple[str, ...] = ()
    aggregations: tuple[str, ...] = ()


@dataclass(frozen=True)
class BusinessObject:
    """An object of the ontology, queried as a SQL table of the same name."""

    name: str
    label: str | None = None
    description: str | None = None
    key: tuple[str, ...] = ()
    domain: str | None = None
    synonyms: tuple[str, ...] = ()
    properties: tuple[Property, ...] = ()

    def property(self, name: str) -> Property | None:
        """The property called ``name``, matching case-insensitively."""
        lowered = name.strip().lower()
        return next((p for p in self.properties if p.name.lower() == lowered), None)


@dataclass(frozen=True)
class Link:
    """A declared relationship, read from its ``source`` side.

    SQL walks it by name, ``ON source_alias.link = target_alias``: the form the
    Ontology service answers for every link, and the one its refusals suggest
    (``sql.join.by.link``). ``source_property`` and ``target_property`` are the
    columns behind it, when the ontology states them; they are shown to readers
    but never needed to join.
    """

    name: str
    source: str
    target: str
    cardinality: str | None = None
    label: str | None = None
    description: str | None = None
    source_property: str | None = None
    target_property: str | None = None

    def join_condition(self, source_alias: str, target_alias: str) -> str:
        """The ON condition that walks this link: ``source_alias.link = target_alias``."""
        return f"{source_alias}.{self.name} = {target_alias}"

    def key_pair(self) -> str | None:
        """The columns behind the link, as ``Source.column = Target.column``, when stated."""
        if not (self.source_property and self.target_property):
            return None
        return (
            f"{self.source}.{self.source_property} = "
            f"{self.target}.{self.target_property}"
        )


@dataclass(frozen=True)
class PathStep:
    """One hop of a path: a link, walked from ``source`` to ``target`` or back."""

    link: Link
    forward: bool

    @property
    def start(self) -> str:
        """The object this hop leaves from."""
        return self.link.source if self.forward else self.link.target

    @property
    def end(self) -> str:
        """The object this hop arrives at."""
        return self.link.target if self.forward else self.link.source
