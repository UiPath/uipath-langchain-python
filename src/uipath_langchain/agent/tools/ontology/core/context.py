"""What the model reads of the ontology: drawn from the graph, sized to the question.

A small ontology is sent whole as a compact overview: each object with its
definition, key and columns, each link with the condition that walks it. A large
one would crowd out the question, so only the objects the question names and
their neighbours are drawn in full; every other object is listed by name, for the
model to read with ``describe_object`` when it needs one. Text here is the
ontology's own, so the prompt that carries it marks it as data, not instructions.
"""

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from .graph import OntologyGraph
from .model import BusinessObject, Link, PathStep, Property

#: Characters of overview sent whole; above it the context is focused on the question.
DEFAULT_MAX_OVERVIEW_CHARS = 40_000

#: Links followed out from the objects a question names when the context is focused.
FOCUS_DEPTH = 1

_WORD = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


@dataclass(frozen=True)
class OntologyContext:
    """The overview the model reads, and which objects it shows in full."""

    text: str
    objects_in_full: tuple[str, ...]
    objects_by_name_only: tuple[str, ...]

    @property
    def is_focused(self) -> bool:
        """Whether some objects are listed by name only."""
        return bool(self.objects_by_name_only)


def ontology_context(
    graph: OntologyGraph,
    question: str = "",
    max_chars: int = DEFAULT_MAX_OVERVIEW_CHARS,
) -> OntologyContext:
    """The overview for ``question``, the richest that fits ``max_chars``.

    In order: every object with each column's definition; every object with its
    column names only; then, focused on the question, the objects it names and
    their neighbours (with definitions, then without) and the rest by name.
    """
    every = tuple(o.name for o in graph.objects)
    named = objects_named_in(graph, question)
    near: tuple[str, ...] = graph.neighbourhood(named, FOCUS_DEPTH) if named else ()
    candidates = [(every, True), (every, False), (near, True), (near, False)]
    for in_full, detailed in candidates:
        rest = tuple(n for n in every if n not in in_full)
        text = render_overview(graph, in_full, rest, detailed=detailed)
        if len(text) <= max_chars:
            break
    # The last candidate is sent even over the limit: the question's own objects
    # are the least the model can work from.
    return OntologyContext(text, in_full, rest)


def render_overview(
    graph: OntologyGraph,
    in_full: Sequence[str],
    by_name_only: Sequence[str] = (),
    *,
    detailed: bool = True,
) -> str:
    """The objects in ``in_full``, the links among them, the rest by name.

    ``detailed`` gives each column on its own line with its definition; otherwise
    an object's columns are one line of names and types.
    """
    shown = set(in_full)
    lines = [
        f"ONTOLOGY {graph.name}",
        "",
        "## Objects (each is a SQL table named as shown)",
    ]
    for obj in graph.objects:
        if obj.name in shown:
            lines.extend(_object(obj, detailed))
    links = [k for k in graph.links if k.source in shown and k.target in shown]
    if links:
        lines += ["", "## Links (join two objects with the ON shown)"]
        lines.extend(_link(link) for link in links)
    if by_name_only:
        lines += [
            "",
            "## Other objects (read one with describe_object before using it)",
            ", ".join(by_name_only),
        ]
    return "\n".join(lines)


def describe_object(graph: OntologyGraph, name: str) -> str:
    """One object in full: every column with its definition, and every link it has."""
    obj = graph.object(name)
    lines = [f"OBJECT {obj.name}" + (f" (key {', '.join(obj.key)})" if obj.key else "")]
    if obj.description:
        lines.append(obj.description)
    if obj.synonyms:
        lines.append(f"Also called: {', '.join(obj.synonyms)}")
    if obj.properties:
        lines += ["", "Columns:"]
        lines.extend(_column(p) for p in obj.properties)
    links = graph.links_of(obj.name)
    if links:
        lines += ["", "Links:"]
        lines.extend(_link(link) for link in links)
    return "\n".join(lines)


def render_paths(paths: Sequence[Sequence[PathStep]]) -> str:
    """Each path as its links and the ``FROM … JOIN`` clause that walks it."""
    if not paths:
        return "No chain of links joins these objects."
    if not paths[0]:
        return "Both are the same object: no join is needed."
    blocks = []
    for number, path in enumerate(paths, start=1):
        heading = f"Path {number}" if len(paths) > 1 else "Path"
        blocks.append(f"{heading}: {_walk(path)}\n{_join_clause(path)}")
    return "\n\n".join(blocks)


def render_join_tree(start: str, steps: Sequence[PathStep]) -> str:
    """The links that join several objects, and the one ``FROM … JOIN`` clause."""
    if not steps:
        return f"Only one object: FROM {start} {_aliases([start])[0]}"
    names = [start, *(s.end for s in steps)]
    alias = dict(zip(names, _aliases(names), strict=True))
    clause = [f"FROM {start} {alias[start]}"]
    for step in steps:
        here, there = alias[step.start], alias[step.end]
        source_alias, target_alias = (here, there) if step.forward else (there, here)
        clause.append(
            f"JOIN {step.end} {there} ON "
            f"{step.link.join_condition(source_alias, target_alias)}"
        )
    walked = "\n".join(f"- {_walk([step])}" for step in steps)
    return f"Links walked:\n{walked}\n\n" + "\n".join(clause)


def objects_named_in(graph: OntologyGraph, question: str) -> tuple[str, ...]:
    """The objects whose name, label, synonym or column the question mentions."""
    words = " " + " ".join(_WORD.findall(question.lower())) + " "
    found = []
    for obj in graph.objects:
        forms = (form for term in _terms(obj) for form in _plural_forms(term))
        if any(f" {form} " in words for form in forms):
            found.append(obj.name)
    return tuple(found)


def _plural_forms(term: str) -> tuple[str, ...]:
    """``term`` and its English plurals on the last word: claim, claims; party, parties."""
    head, _, last = term.rpartition(" ")
    prefix = f"{head} " if head else ""
    plurals = [f"{last}s", f"{last}es"]
    if last.endswith("y"):
        plurals.append(f"{last[:-1]}ies")
    return (term, *(prefix + p for p in plurals))


def _terms(obj: BusinessObject) -> set[str]:
    """Every phrase that names ``obj`` or one of its columns, as lower-case words."""
    phrases: list[str] = [obj.name, *(obj.synonyms)]
    if obj.label:
        phrases.append(obj.label)
    for prop in obj.properties:
        if prop.name not in obj.key:
            phrases += [prop.name, *(prop.synonyms)]
    # One- and two-letter words ("id", "no") would name every object.
    return {w for w in (_words(p) for p in phrases) if len(w) > 2}


def _words(phrase: str) -> str:
    return " ".join(_WORD.findall(_CAMEL.sub(" ", phrase).lower()))


def _object(obj: BusinessObject, detailed: bool) -> list[str]:
    head = f"- {obj.name}"
    if obj.key:
        head += f" (key {', '.join(obj.key)})"
    if obj.description:
        head += f": {obj.description}"
    out = [head]
    if obj.synonyms:
        out.append(f"  also called: {', '.join(obj.synonyms)}")
    if obj.properties and detailed:
        out.extend(f"  {_column(p)}" for p in obj.properties)
    elif obj.properties:
        out.append(f"  columns: {_column_list(obj.properties)}")
    return out


def _column_list(properties: Iterable[Property]) -> str:
    return ", ".join(f"{p.name}: {p.type}" for p in properties)


def _column(prop: Property) -> str:
    text = f"- {prop.name}: {prop.type}"
    if prop.description:
        text += f" — {prop.description}"
    if prop.synonyms:
        text += f" (also called {', '.join(prop.synonyms)})"
    if prop.aggregations:
        text += f" [totals: {', '.join(prop.aggregations)}]"
    return text


def _link(link: Link) -> str:
    text = f"- {link.source}.{link.name} → {link.target}"
    if link.cardinality:
        text += f" [{link.cardinality.lower().replace('_', ' ')}]"
    text += f" ON {link.join_condition(link.source, link.target)}"
    if link.description:
        text += f": {link.description}"
    return text


def _walk(path: Sequence[PathStep]) -> str:
    text = path[0].start
    for step in path:
        direction = "" if step.forward else " (reverse)"
        text += f" -[{step.link.name}{direction}]-> {step.end}"
    return text


def _join_clause(path: Sequence[PathStep]) -> str:
    aliases = _aliases([path[0].start, *(s.end for s in path)])
    clause = [f"FROM {path[0].start} {aliases[0]}"]
    for index, step in enumerate(path):
        here, there = aliases[index], aliases[index + 1]
        source_alias, target_alias = (here, there) if step.forward else (there, here)
        clause.append(
            f"JOIN {step.end} {there} ON "
            f"{step.link.join_condition(source_alias, target_alias)}"
        )
    return "\n".join(clause)


def _aliases(names: Sequence[str]) -> list[str]:
    """A short, distinct alias per object in the walk: ``c``, ``cc``, ``c2``…"""
    taken: set[str] = set()
    aliases = []
    for name in names:
        initials = "".join(ch for ch in name if ch.isupper()).lower() or name[0].lower()
        alias, counter = initials, 2
        while alias in taken:
            alias, counter = f"{initials}{counter}", counter + 1
        taken.add(alias)
        aliases.append(alias)
    return aliases
