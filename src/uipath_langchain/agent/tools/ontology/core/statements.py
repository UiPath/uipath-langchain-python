"""SELECT statements the exploring tools send, built by code from the graph.

The model names an object, a key value and a link; it never writes this SQL.
Every name is taken from the graph, never from the model's text, so only names
the ontology declares reach a statement, and every value is a ``:parameter``
the Ontology service binds. Links are walked as the service's rules say,
``ON source.link = target``.
"""

from dataclasses import dataclass, field
from typing import Any, Mapping

from .errors import OntologyToolError
from .graph import OntologyGraph
from .model import BusinessObject, Link

#: Rows a link walk returns when the model names no limit: the service's own page.
DEFAULT_ROWS = 50

#: The most rows a link walk may ask for: the service's cap on one answer.
MAX_ROWS = 200


@dataclass(frozen=True)
class Statement:
    """One SELECT and the values for its ``:parameters``."""

    text: str
    parameters: dict[str, Any] = field(default_factory=dict)


class UnknownLinkError(OntologyToolError):
    """A link the object does not have."""

    def __init__(self, object_name: str, link: str, known: list[str]) -> None:
        listed = ", ".join(known) or "none"
        super().__init__(
            f"{object_name} has no link called '{link}'. Its links are: {listed}."
        )


#: A record's key: one value, or a value for each property of a composite key.
KeyValue = str | int | float | Mapping[str, Any]


class KeyMismatchError(OntologyToolError):
    """A key value that does not name each of the object's key properties."""

    def __init__(self, obj: BusinessObject) -> None:
        super().__init__(
            f"{obj.name} is keyed by {', '.join(obj.key)} together. Give the key as "
            "an object with a value for each, e.g. "
            + "{"
            + ", ".join(f'"{k}": ...' for k in obj.key)
            + "}."
        )


def record_statement(
    graph: OntologyGraph, object_name: str, key: KeyValue
) -> Statement:
    """The one record of ``object_name`` whose key is ``key``, with every property."""
    obj = graph.object(object_name)
    where, parameters = _key_filter(obj, "r", key)
    return Statement(
        f"SELECT {_columns(obj, 'r')} FROM {obj.name} r WHERE {where} LIMIT 1",
        parameters,
    )


def link_statement(
    graph: OntologyGraph,
    object_name: str,
    key: KeyValue,
    link_name: str,
    limit: int = DEFAULT_ROWS,
) -> Statement:
    """The records the link ``link_name`` reaches from one record of ``object_name``.

    The link may be the object's own or one that points at it; either way the
    answer is the records at the far end, with every property.
    """
    start = graph.object(object_name)
    where, parameters = _key_filter(start, "s", key)
    link = _link_of(graph, start, link_name)
    far = graph.object(link.target if link.source == start.name else link.source)
    # Aliases are fixed: "s" is the record asked about, "f" the far end.
    source, target = ("s", "f") if link.source == start.name else ("f", "s")
    rows = max(1, min(limit, MAX_ROWS))
    return Statement(
        f"SELECT {_columns(far, 'f')} FROM {start.name} s "
        f"JOIN {far.name} f ON {link.join_condition(source, target)} "
        f"WHERE {where} LIMIT {rows}",
        parameters,
    )


def _key_filter(
    obj: BusinessObject, alias: str, key: KeyValue
) -> tuple[str, dict[str, Any]]:
    """``alias.k = :k AND …`` for each key property, and the values to bind."""
    if not obj.key:
        raise OntologyToolError(
            f"{obj.name} declares no key, so a single record cannot be named. "
            "Use execute_sql with a WHERE on the properties that identify it."
        )
    if isinstance(key, Mapping):
        given = {str(k).lower(): v for k, v in key.items()}
        if set(given) != {k.lower() for k in obj.key}:
            raise KeyMismatchError(obj)
        values = {k: given[k.lower()] for k in obj.key}
    elif len(obj.key) == 1:
        values = {obj.key[0]: key}
    else:
        raise KeyMismatchError(obj)
    where = " AND ".join(f"{alias}.{k} = :{k}" for k in values)
    return where, values


def _link_of(graph: OntologyGraph, obj: BusinessObject, name: str) -> Link:
    """The link ``name`` of ``obj``: its own, or one that points at it.

    ``Source.link`` names the declaring object too, for when two objects point
    at ``obj`` by links of the same name; a bare name that matches more than one
    is refused with the qualified names, never resolved by guessing.
    """
    links = graph.links_of(obj.name)
    wanted = name.strip().lower()
    found = [
        link
        for link in links
        if wanted in (link.name.lower(), f"{link.source}.{link.name}".lower())
    ]
    if not found:
        raise UnknownLinkError(obj.name, name, sorted({k.name for k in links}))
    if len(found) > 1:
        choices = ", ".join(sorted(f"{k.source}.{k.name}" for k in found))
        raise OntologyToolError(
            f"{obj.name} has more than one link called '{name}': {choices}. "
            "Name the one meant as Source.link."
        )
    return found[0]


def _columns(obj: BusinessObject, alias: str) -> str:
    names = [p.name for p in obj.properties] or list(obj.key)
    if not names:
        raise OntologyToolError(f"{obj.name} declares no properties to read.")
    return ", ".join(f"{alias}.{name}" for name in names)
