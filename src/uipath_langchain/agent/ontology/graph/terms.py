"""Finding what a question means in the held ontology, and the context it needs.

A BM25 index (bm25s) over each object's, property's and relationship's names, labels, synonyms
and code meanings finds the terms; a code the question names ("197") finds the property that
lists it; an object named in full outranks one named only in part ("denial cases" is DenialCase,
not Denial). The context is the objects involved, their relevant fields, the relationships among
them and the shortest paths between them, bounded so it costs little in every model call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import bm25s  # type: ignore[import-untyped]
from pydantic import BaseModel, Field
from uipath.platform.ontology import OntologyPropertyView

from uipath_langchain.agent.ontology.graph.held import HeldOntology
from uipath_langchain.agent.ontology.text import words

MAX_OBJECTS = 4
MAX_PROPERTIES = 8
MIN_SCORE = 0.5
DESCRIPTION_CUT = 240


@dataclass(frozen=True)
class Term:
    """One thing a question can name: an object, a property or a relationship."""

    kind: str  # object | property | relationship
    object: str
    member: str | None
    label: str | None
    names: tuple[str, ...]
    codes: tuple[str, ...] = ()

    @property
    def qualified(self) -> str:
        return self.object if self.member is None else f"{self.object}.{self.member}"

    def says_whole(self, asked: set[str]) -> bool:
        """Whether the question says one of the term's names in full."""
        return any((w := set(words(name))) and w <= asked for name in self.names)


@dataclass
class Match:
    term: Term
    score: float
    words: list[str] = field(default_factory=list)


# ---- the context of one question ---------------------------------------------------------------


class ContextProperty(BaseModel):
    name: str
    label: str | None = None
    kind: str | None = None
    description: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    codes: dict[str, str] = Field(default_factory=dict)
    measures: list[str] = Field(default_factory=list)


class ContextObject(BaseModel):
    name: str
    label: str | None = None
    description: str | None = None
    key: str | None = None
    on_path: bool = False
    properties: list[ContextProperty] = Field(default_factory=list)
    other_properties: list[str] = Field(default_factory=list)
    codes: dict[str, dict[str, str]] = Field(default_factory=dict)


class ContextRelationship(BaseModel):
    name: str
    source: str
    target: str
    cardinality: str | None = None
    inverse_of: str | None = None
    description: str | None = None


class ContextPath(BaseModel):
    source: str
    target: str
    relationships: list[str]


class Ambiguity(BaseModel):
    word: str
    candidates: list[str]


class QuestionContext(BaseModel):
    """What a question needs from the ontology: the terms it names, the objects involved, the
    relationships among them, the paths between them and the words with several meanings."""

    matches: list[dict[str, Any]] = Field(default_factory=list)
    objects: list[ContextObject] = Field(default_factory=list)
    relationships: list[ContextRelationship] = Field(default_factory=list)
    paths: list[ContextPath] = Field(default_factory=list)
    ambiguities: list[Ambiguity] = Field(default_factory=list)

    def json_for_model(self) -> str:
        return self.model_dump_json(exclude_defaults=True)

    def object(self, name: str) -> ContextObject | None:
        return next((o for o in self.objects if o.name == name), None)

    def codes(self) -> list[tuple[str, str, str]]:
        """Every code the context defines, as (where, code, meaning): parsed with the graph, and
        stated in an object's description ("'delivered' = every shipment is delivered")."""
        out = []
        for o in self.objects:
            for code, meaning in re.findall(
                r"'([^']{1,40})'\s*=\s*([^|'.;]+)", o.description or ""
            ):
                out.append((o.name, code.strip(), meaning.strip()))
            for p in o.properties:
                out += [
                    (f"{o.name}.{p.name}", str(c), str(m)) for c, m in p.codes.items()
                ]
            for field_name, codes in o.codes.items():
                out += [
                    (f"{o.name}.{field_name}", str(c), str(m)) for c, m in codes.items()
                ]
        return out


# ---- the index ----------------------------------------------------------------------------------


class TermIndex:
    """The held ontology's terms, indexed once per session."""

    def __init__(self, ontology: HeldOntology):
        self.ontology = ontology
        self.terms: list[Term] = []
        for obj in ontology.objects.values():
            self.terms.append(
                Term(
                    "object",
                    obj.name,
                    None,
                    obj.label,
                    (obj.name, obj.label or "", *obj.synonyms),
                )
            )
            for p in obj.properties:
                self.terms.append(
                    Term(
                        "property",
                        obj.name,
                        p.name,
                        p.label,
                        (p.name, p.label or "", *p.synonyms, *p.codes.values()),
                        tuple(str(code).lower() for code in p.codes),
                    )
                )
        for rel in ontology.answer.relationships:
            self.terms.append(
                Term(
                    "relationship",
                    rel.source,
                    rel.name,
                    rel.label,
                    (rel.name, rel.label or ""),
                )
            )
        corpus = [
            " ".join(w for name in t.names for w in words(name)) or "_"
            for t in self.terms
        ]
        self._bm25 = bm25s.BM25()
        self._bm25.index(
            bm25s.tokenize(corpus, stopwords=None, show_progress=False),
            show_progress=False,
        )

    def find(self, question: str, limit: int = 20) -> list[Match]:
        """The terms the question's words name, best first, each with the words it matched."""
        asked = words(question)
        if not asked:
            return []
        results, scores = self._bm25.retrieve(
            bm25s.tokenize([" ".join(asked)], stopwords=None, show_progress=False),
            k=min(limit * 3, len(self.terms)),
            show_progress=False,
        )
        found: dict[int, tuple[float, set[str]]] = {}
        for position, score in zip(results[0], scores[0], strict=True):
            if score > 0:
                term = self.terms[int(position)]
                found[int(position)] = (
                    float(score),
                    {w for n in term.names for w in words(n)} & set(asked),
                )
        # A code the question names ("197") can mean only the properties that list it: as strong
        # a match as the best name.
        top = max((s for s, _ in found.values()), default=1.0)
        raw = {w.lower() for w in re.findall(r"[\w'-]+", question)}
        for position, term in enumerate(self.terms):
            named = raw & set(term.codes)
            if named:
                score, hit = found.get(position, (0.0, set()))
                found[position] = (max(score, top), hit | named)
        ranked = sorted(
            found.items(), key=lambda item: (-item[1][0], self.terms[item[0]].qualified)
        )
        best = ranked[0][1][0] if ranked else 0
        kept = [
            Match(self.terms[i], s, sorted(h))
            for i, (s, h) in ranked
            if s >= MIN_SCORE and s >= best * 0.2
        ]
        return _prefer_named(kept, set(asked))[:limit]


def _prefer_named(matches: list[Match], asked: set[str]) -> list[Match]:
    """The matches without the ones the question did not mean. An object named in full drops
    other objects named only in part, and other objects' fields matched only on words it answers;
    of two objects named in full, the longer name wins ("denial cases": DenialCase)."""
    named = {
        m.term.object
        for m in matches
        if m.term.kind == "object" and m.term.says_whole(asked)
    }
    if not named:
        return matches
    spans = {
        m.term.object: max(
            (set(words(n)) for n in m.term.names if set(words(n)) <= asked),
            key=len,
            default=set(),
        )
        for m in matches
        if m.term.kind == "object" and m.term.object in named
    }
    named = {
        o
        for o in named
        if not any(
            o != other and spans.get(o, set()) < spans.get(other, set())
            for other in named
        )
    }
    answered = {w for m in matches if m.term.object in named for w in m.words}
    kept = []
    for m in matches:
        if m.term.object in named:
            kept.append(m)
        elif m.term.kind == "object" and not m.term.says_whole(asked):
            continue
        elif m.term.kind in ("property", "relationship") and set(m.words) <= answered:
            continue
        else:
            kept.append(m)
    return kept


class ContextBuilder:
    """The bounded context of a question, from the held ontology and its term index."""

    def __init__(self, ontology: HeldOntology, index: TermIndex):
        self.ontology = ontology
        self.index = index

    def context(self, question: str) -> QuestionContext:
        matches = self.index.find(question)
        relevance: dict[str, float] = {}
        for m in matches:
            relevance[m.term.object] = relevance.get(m.term.object, 0) + m.score
            if m.term.kind == "relationship" and m.term.member:
                target = self.ontology.target(m.term.object, m.term.member)
                if target:
                    relevance[target] = relevance.get(target, 0) + m.score
        named = [o for o, _ in sorted(relevance.items(), key=lambda kv: -kv[1])][
            :MAX_OBJECTS
        ]
        paths, involved = [], list(named)
        for i, a in enumerate(named):
            for b in named[i + 1 :]:
                steps = self.ontology.path(a, b)
                if steps:
                    paths.append(ContextPath(source=a, target=b, relationships=steps))
                    involved += [
                        n for n in self.ontology.nodes_on(a, b) if n not in involved
                    ]
        matched = {
            (m.term.object, m.term.member) for m in matches if m.term.kind == "property"
        }
        return QuestionContext(
            matches=[
                {
                    "kind": m.term.kind,
                    "name": m.term.qualified,
                    "label": m.term.label,
                    "score": round(m.score, 2),
                    "words": m.words,
                }
                for m in matches
            ],
            objects=[self._object(name, name in named, matched) for name in involved],
            relationships=[
                ContextRelationship(
                    name=r.name,
                    source=r.source,
                    target=r.target,
                    cardinality=r.cardinality,
                    inverse_of=r.inverse_of,
                    description=r.description,
                )
                for r in self.ontology.answer.relationships
                if r.source in involved and r.target in involved
            ],
            paths=paths,
            ambiguities=_ambiguities(matches),
        )

    def _object(
        self, name: str, named: bool, matched: set[tuple[str, str | None]]
    ) -> ContextObject:
        obj = self.ontology.objects[name]
        if not named:
            # On a path between named objects only: what it is, not its fields.
            return ContextObject(name=name, label=obj.label, key=obj.key, on_path=True)
        chosen = [
            p for p in obj.properties if (name, p.name) in matched or p.name == obj.key
        ]
        chosen += [p for p in obj.properties if p not in chosen and p.codes][
            : max(0, MAX_PROPERTIES - len(chosen))
        ]
        chosen = chosen[:MAX_PROPERTIES]
        return ContextObject(
            name=name,
            label=obj.label,
            description=_cut(obj.description, 2 * DESCRIPTION_CUT),
            key=obj.key,
            properties=[_brief(p) for p in chosen],
            other_properties=[p.name for p in obj.properties if p not in chosen],
            # Every coded field's codes, so a term a code defines is found whatever the cap.
            codes={
                p.name: p.codes for p in obj.properties if p.codes and p not in chosen
            },
        )


def _brief(p: OntologyPropertyView) -> ContextProperty:
    """A property as a question's context shows it: a coded one by its codes, a long description
    cut; the whole is one describe away."""
    description = None if p.codes else _cut(p.description, DESCRIPTION_CUT)
    return ContextProperty(
        name=p.name,
        label=p.label,
        kind=p.kind,
        description=description,
        synonyms=p.synonyms,
        codes=p.codes,
        measures=p.measures,
    )


def _cut(text: str | None, limit: int) -> str | None:
    return text if not text or len(text) <= limit else text[:limit] + "…"


def _ambiguities(matches: list[Match]) -> list[Ambiguity]:
    """A word two or more fields of different objects match about equally well, with no whole
    name settling it: where the ontology gives a word more than one meaning."""
    by_word: dict[str, list[Match]] = {}
    for m in matches:
        if m.term.kind == "property":
            for w in m.words:
                by_word.setdefault(w, []).append(m)
    out = []
    for word, candidates in by_word.items():
        if len(candidates) < 2 or len({m.term.object for m in candidates}) < 2:
            continue
        best = max(m.score for m in candidates)
        close = [m.term.qualified for m in candidates if best - m.score <= best * 0.25][
            :5
        ]
        if len(close) > 1:
            out.append(Ambiguity(word=word, candidates=close))
    return out
