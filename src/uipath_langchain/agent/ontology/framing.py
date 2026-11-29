"""How a question is handled: answered, answered under a stated meaning, or asked back — decided
in code, on the ontology's own signals, by a chain of small rules.

The model's first step reads the question and its context and returns a ``Frame``: the record it
names, the word that selects which records (its qualifier), the meanings that word could have and
where the ontology holds each. Each ``DecisionRule`` then looks at the frame and the context and
either decides or passes; the first decision wins. A new rule is a new class in the chain.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from uipath_langchain.agent.ontology.graph.terms import QuestionContext
from uipath_langchain.agent.ontology.text import words


class Mode(StrEnum):
    QUERY = "query"
    CLARIFY = "clarify"
    INVESTIGATE = "investigate"


class Option(BaseModel):
    model_config = ConfigDict(extra="ignore")
    meaning: str = ""
    ontology: str = ""


class Anchor(BaseModel):
    """The records a question is about: an object and the filter that selects them."""

    model_config = ConfigDict(extra="ignore")
    object: str
    filter: dict[str, dict[str, Any]] = Field(default_factory=dict)


class Frame(BaseModel):
    """The first step's reading of a question. The field descriptions are the instructions a
    structured-output model reads, so each says what belongs in it and what does not."""

    model_config = ConfigDict(extra="ignore")
    mode: Mode = Field(
        Mode.QUERY,
        description="investigate when it asks why, what caused or what is holding something up; else query.",
    )
    named_record: str | None = Field(
        None,
        description="The record or party the question names, as it names it: a number, a code or a name "
        "(Aetna, Miller, the knee replacement claim for Medicare).",
    )
    qualifier: str | None = Field(
        None,
        description="The word that selects WHICH records by their state or category (open, not started, "
        "returned, overdue). Never a name of a record or party, never the property asked for, never a "
        "superlative.",
    )
    qualifier_meaning: str | None = Field(
        None,
        description="Object.field = 'code': the ontology's own code whose stated meaning is the qualifier.",
    )
    options: list[Option] = Field(
        default_factory=list,
        description="Only when no code means the qualifier and two or more fields or codes of the context "
        "could each be meant.",
    )
    clarifying_question: str | None = Field(
        None, description="One short question naming those options."
    )
    assumption: str | None = Field(
        None, description="The option to take if nobody can be asked."
    )
    each_record: bool = Field(
        False, description="True when it asks about several records, each on its own."
    )
    anchor: Anchor | None = Field(
        None,
        description="For an investigation and for the status of a named record: the object whose records it "
        "is about and the filter selecting them, with field paths.",
    )
    hypotheses: list[str] = Field(
        default_factory=list,
        description="Two or three explanations to check, for when no anchor can be read.",
    )

    @classmethod
    def read(cls, text: str) -> "Frame":
        """The frame in the model's reply; a reply that is not one is a plain query."""
        start, end = text.find("{"), text.rfind("}")
        try:
            return (
                cls.model_validate(json.loads(text[start : end + 1]))
                if start >= 0
                else cls()
            )
        except (json.JSONDecodeError, ValidationError):
            return cls()


class Handling(StrEnum):
    ANSWER = "answer"
    ASSUME = "assume"  # answer under ``meaning``, said in one line
    ASK = "ask"


@dataclass(frozen=True)
class Decision:
    handling: Handling
    meaning: str | None = None
    rule: str = ""
    question: str | None = None  # the question to ask back, for ASK


class DecisionRule(Protocol):
    def decide(self, frame: Frame, context: QuestionContext) -> Decision | None: ...


# ---- reading where the ontology holds a meaning --------------------------------------------------


@dataclass(frozen=True)
class Place:
    """Where an offered meaning lives: ``Object.field``, or an object and a concept its description
    defines ("SalesOrder delivery status"), with a code when one is named."""

    owner: str
    member: str
    code: str | None

    @property
    def key(self) -> str:
        return f"{self.owner}.{self.member}".lower()

    @classmethod
    def of(cls, text: str) -> "Place | None":
        lead = re.match(r"\s*([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?\s*(.*)", text or "")
        if not lead:
            return None
        code = re.search(r"'([^']+)'", text)
        member = lead.group(2)
        if not member:
            # The concept ends where its code or a note begins.
            concept = re.split(r"[=(]", lead.group(3))[0].strip()
            member = re.sub(r"[^A-Za-z ]", "", concept).title().replace(" ", "")
        return (
            cls(lead.group(1), member, code.group(1) if code else None)
            if member
            else None
        )

    def name_words(self) -> set[str]:
        return set(words(self.member))


class Places:
    """What a context holds: its fields, relationships, codes and the concepts its objects'
    descriptions define."""

    def __init__(self, context: QuestionContext):
        self.context = context
        self.fields = {
            f"{o.name}.{n}".lower()
            for o in context.objects
            for n in [p.name for p in o.properties] + o.other_properties
        }
        self.fields |= {r.name.lower() for r in context.relationships}
        self.codes = {code.lower() for _, code, _ in context.codes()}
        self.descriptions = {
            o.name.lower(): (o.description or "").lower() for o in context.objects
        }

    def holds(self, place: Place, need_code: bool = True) -> bool:
        if place.key not in self.fields and not self.defines(place):
            return False
        return not (need_code and place.code and place.code.lower() not in self.codes)

    def defines(self, place: Place) -> bool:
        concept = " ".join(words(place.member))
        return bool(concept) and concept in self.descriptions.get(
            place.owner.lower(), ""
        )

    def held(self, options: Sequence[Option]) -> list[tuple[Option, Place]]:
        """The offered meanings the ontology holds, one per place: two codes of one field are one
        meaning to ask about."""
        out, seen = [], set()
        for option in options:
            place = Place.of(option.ontology)
            if place and self.holds(place) and place.key not in seen:
                seen.add(place.key)
                out.append((option, place))
        return out


# ---- the rules -----------------------------------------------------------------------------------


class CodeMatchRule:
    """The qualifier is a code or its stated meaning ("in transit": '40'), holds one ("fully
    delivered": 'delivered'), or its words are one code's meaning's words, compared by stem and
    without the words that only name the code's own object ("no orders" is not the order code
    'no shipment')."""

    def decide(self, frame: Frame, context: QuestionContext) -> Decision | None:
        qualifier = (frame.qualifier or "").strip()
        if not qualifier:
            return None
        found = self.match(qualifier, context)
        return Decision(Handling.ASSUME, found, type(self).__name__) if found else None

    @staticmethod
    def match(qualifier: str, context: QuestionContext) -> str | None:
        asked = " ".join(re.findall(r"[\w']+", qualifier.lower()))
        best: tuple[int, str] | None = None
        codes = context.codes()
        for where, code, meaning in codes:
            for text in (code.lower(), meaning.lower()):
                if text and (
                    text == asked or re.search(rf"\b{re.escape(text)}\b", asked)
                ):
                    if best is None or len(text) > best[0]:
                        best = (len(text), f"{where} = '{code}' ({meaning})")
        if best:
            return best[1]
        wanted = {w for w in words(qualifier) if len(w) > 3}
        scored: dict[tuple[str, str], tuple[int, str]] = {}
        for where, code, meaning in codes:
            owner = where.split(".")[0]
            obj = context.object(owner)
            content = wanted - set(words(owner) + words(obj.label if obj else ""))
            held = len({w[:6] for w in content} & {w[:6] for w in words(meaning)})
            if held and held > scored.get((where, code), (0, ""))[0]:
                scored[(where, code)] = (held, meaning)
        if scored:
            top = max(h for h, _ in scored.values())
            leaders = [(k, m) for k, (h, m) in scored.items() if h == top]
            if len(leaders) == 1:
                (where, code), meaning = leaders[0]
                return f"{where} = '{code}' ({meaning})"
        return None


def shares_a_stem(asked: str | None, text: str) -> bool:
    """Whether a word of ``asked`` and a word of ``text`` begin alike ("partly" and 'Partial')."""
    return bool(
        {w[:4] for w in words(asked) if len(w) > 2}
        & {w[:4] for w in words(text) if len(w) > 2}
    )


class ListedMeaningRule:
    """The model named a code for the qualifier, the field's own description lists it, and the code
    or its stated meaning says the qualifier."""

    def decide(self, frame: Frame, context: QuestionContext) -> Decision | None:
        meaning = (frame.qualifier_meaning or "").strip()
        place = Place.of(meaning)
        if not meaning or not place or not place.code:
            return None
        obj = context.object(place.owner)
        if not obj:
            return None
        texts = (
            [obj.description or ""]
            + [
                " ".join([p.description or "", *map(str, p.codes)])
                for p in obj.properties
                if p.name == place.member
            ]
            + [" ".join(map(str, obj.codes.get(place.member, {})))]
        )
        listed = any(
            re.search(rf"\b{re.escape(place.code.lower())}\b", t.lower()) for t in texts
        )
        stated = next(
            (
                m
                for w, c, m in context.codes()
                if c.lower() == place.code.lower() and w.startswith(place.owner)
            ),
            "",
        )
        if not listed or not shares_a_stem(frame.qualifier, f"{place.code} {stated}"):
            # A code the field lists but whose meaning is not the qualifier ("open" taken as 'A' = not
            # yet processed) is the model's choice among several, not the ontology's definition.
            return None
        return Decision(Handling.ASSUME, meaning, type(self).__name__)


class ExactNameRule:
    """An offered meaning whose field or concept is named exactly as the qualifier settles it: "each
    status" and a field named status; "delivery status" and the delivery status an order defines."""

    def decide(self, frame: Frame, context: QuestionContext) -> Decision | None:
        term = set(words(frame.qualifier))
        if not term:
            return None
        for option in frame.options:
            place = Place.of(option.ontology)
            if place and place.name_words() == term:
                return Decision(Handling.ASSUME, option.ontology, type(self).__name__)
        return None


class HeldOptionsRule:
    """Two or more meanings the ontology holds in different places: asked back in conversation,
    the first taken when nobody can be asked."""

    def decide(self, frame: Frame, context: QuestionContext) -> Decision | None:
        if (
            not frame.qualifier
            or names_the_record(frame)
            or superlative(frame.qualifier)
        ):
            return None
        held = Places(context).held(frame.options)
        if len(held) < 2:
            return None
        labels = [option.meaning or option.ontology for option, _ in held]
        question = (
            frame.clarifying_question
            or "Which do you mean: " + ", or ".join(labels) + "?"
        )
        return Decision(
            Handling.ASK, frame.assumption or labels[0], type(self).__name__, question
        )


def superlative(qualifier: str) -> bool:
    """Whether the qualifier ranks rather than selects ("largest", "most recent"): it takes its
    usual measure, the amount for largest, and is never asked about."""
    first = (qualifier or "").strip().lower().split(" ")[0]
    return first in ("most", "least") or (len(first) > 4 and first.endswith("est"))


def names_the_record(frame: Frame) -> bool:
    """Whether the qualifier is the named record's own words ("Medicare" in "the knee replacement
    claim for Medicare"): a name the answer reports under every meaning, not a choice to ask about."""
    said = set(words(frame.qualifier))
    return bool(said) and said <= set(words(frame.named_record))


class NamedRecordRule:
    """A question about one named record is answered: every meaning of its words is reported."""

    def decide(self, frame: Frame, context: QuestionContext) -> Decision | None:
        return (
            Decision(Handling.ANSWER, None, type(self).__name__)
            if frame.named_record
            else None
        )


class AmbiguityRule:
    """A word the context gives several meanings, no description settling it."""

    def decide(self, frame: Frame, context: QuestionContext) -> Decision | None:
        if names_the_record(frame):
            return None
        described = " ".join(o.description or "" for o in context.objects).lower()
        unsettled = [a for a in context.ambiguities if a.word not in described]
        if not unsettled:
            return None
        if not frame.clarifying_question:
            return None  # nothing to put to the caller: answer under the usual meaning
        return Decision(
            Handling.ASK,
            frame.assumption,
            type(self).__name__,
            frame.clarifying_question,
        )


DEFAULT_RULES: tuple[DecisionRule, ...] = (
    CodeMatchRule(),
    ListedMeaningRule(),
    ExactNameRule(),
    HeldOptionsRule(),
    NamedRecordRule(),
    AmbiguityRule(),
)


class DecisionChain:
    """The rules in order; the first that decides wins, and nothing decided is an answer."""

    def __init__(self, rules: Sequence[DecisionRule] = DEFAULT_RULES):
        self.rules = tuple(rules)

    def decide(
        self, frame: Frame, context: QuestionContext, autonomous: bool = False
    ) -> Decision:
        for rule in self.rules:
            decision = rule.decide(frame, context)
            if decision is None:
                continue
            if decision.handling is Handling.ASK and autonomous:
                # Nobody to ask: answer under the meaning that would have been assumed.
                return Decision(
                    Handling.ASSUME if decision.meaning else Handling.ANSWER,
                    decision.meaning,
                    decision.rule,
                )
            return decision
        return Decision(Handling.ANSWER, None, "default")
