"""The agent's prompts, their examples written from the ontology it holds: a real to-one path, a
real to-many path, a real coded field and a real measure of this ontology, so the same prompts
work on any ontology and never teach names it does not have."""

from __future__ import annotations

from dataclasses import dataclass

from uipath_langchain.agent.ontology.graph.held import HeldOntology


@dataclass(frozen=True)
class Examples:
    root: str
    to_one: str  # a to-one field path from root: "placedBy.customerName"
    to_many: str  # a to-many field path from root: "shippedBy.shipmentStatus"
    to_many_code: str  # a code of that field
    to_many_relationship: str
    measure_object: str
    measure_field: str
    group_field: str


def examples(ontology: HeldOntology) -> Examples:
    """The richest object's relationships, as the examples every prompt shows."""

    def score(name: str) -> int:
        rels = ontology.relationships_from(name)
        return sum(1 for r in rels if r.to_one) + 2 * sum(
            1 for r in rels if not r.to_one
        )

    root = max(ontology.objects, key=score)
    rels = ontology.relationships_from(root)
    one = next((r for r in rels if r.to_one), None)
    many = next((r for r in rels if not r.to_one), None)

    def field_of(obj: str, prefer_code: bool = False) -> tuple[str, str]:
        props = ontology.properties(obj)
        coded = next((p for p in props if p.codes), None)
        if prefer_code and coded:
            return coded.name, next(iter(coded.codes))
        named = next((p for p in props if "name" in p.name.lower()), None) or (
            props[0] if props else None
        )
        return (named.name if named else "id"), ""

    one_field, _ = field_of(one.target) if one else ("", "")
    many_field, many_code = (
        field_of(many.target, prefer_code=True) if many else ("", "")
    )
    measured = next(
        (
            (o.name, p.name)
            for o in ontology.objects.values()
            for p in o.properties
            if "sum" in p.measures
        ),
        (root, ""),
    )
    group = next(
        (p.name for p in ontology.properties(measured[0]) if p.group_by and p.codes), ""
    ) or next((p.name for p in ontology.properties(measured[0]) if p.group_by), "")
    return Examples(
        root=root,
        to_one=f"{one.name}.{one_field}" if one else "",
        to_many=f"{many.name}.{many_field}" if many else "",
        to_many_code=many_code,
        to_many_relationship=many.name if many else "",
        measure_object=measured[0],
        measure_field=measured[1],
        group_field=group,
    )


def system(e: Examples) -> str:
    return f"""\
You answer business questions from an ontology: a business model of objects, their properties
and the relationships between them, bound to live data. You reach it only through your tools.

1. Understand. The question's context is given with it: the objects, fields and relationships
   its words point to, with their meanings, codes, cardinality and the paths between objects.
   describe_object gives one object in full.
2. Join. Plan ONE request that answers the question. plan_read takes the fields and conditions
   as Object.field, the way the context names them, and writes the joins for you along the
   ontology's relationships. read_records takes field paths you write yourself: "{e.to_one}" in
   select returns the related record's field; "{e.to_many}" in filter keeps the records with a
   related record that matches. How many, totals and groups: aggregate_records; with no group_by it
   answers one row (count records by the object's key).
3. Step by step only when needed: a refused request says what to fix; split it only when the
   service says the shape is not supported.
4. Conclude with the values asked for and the records they come from; say so when a result was
   cut at a page limit (hasMore).

"Has no X" / "without X": the relationship to X with isEmpty true on the object asked about;
"has some X": isEmpty false.

When the ontology does not hold what the question asks (no such object, field or code), that is
the answer: say what it does not hold and what it holds nearest, and end as usual.

You are past the point of asking: never answer with a question. Take a word's usual business
meaning ("largest" is the highest amount). Use only names the ontology returned; never invent
records or values. Give a code with its meaning. Amounts carry their currency code.

A listing of records gives, for each one, what makes it qualify, selected in the same request:
its codes with their meanings, its amounts, and through to-one paths the records that identify it
to a reader (its party: customer, supplier, payer; and its parent record with that record's
amount, so a part is shown against its whole).

The final answer: only the records and values that answer the question, as short plain text;
no working, no records that do not qualify.

## What the calls return
read_records / plan_read on {e.root}, select ["{e.to_one}", "{e.to_many}"] returns
  {{"data": [{{"$id": "{e.root}/…", "{e.to_one.split(".")[0]}": {{"$id": "…", "{e.to_one.split(".")[-1]}": …}},
             "{e.to_many_relationship}": [{{"$id": "…", "{e.to_many.split(".")[-1]}": …}}]}}],
   "page": {{"returned": 1, "hasMore": false}}}}
  A to-one path comes back nested under its relationship; a to-many path as a list.
aggregate_records on {e.measure_object}, group_by ["{e.group_field}"], measures {{"total": {{"sum": "{e.measure_field}"}}}}
  returns {{"columns": [...], "rows": [{{"{e.group_field}": …, "total": …}}]}}; a to-one path in group_by
  comes back with its dots as underscores.
A refusal returns {{"detail", "code", "errors": [{{"pointer", "didYouMean", "fix"}}]}}: fix what the pointer names.
"""


def frame(e: Examples) -> str:
    return f"""\
You decide how to handle a business question over an ontology, given the part of the ontology
its words point to, by filling in the frame:
{{"mode": "query" | "investigate",
 "named_record": "<the record the question names: a number, code or name>" or null,
 "qualifier": "<the word or phrase that selects WHICH records by their state or category, e.g.
   open, not started, returned, overdue>" or null,
 "qualifier_meaning": "<Object.field = 'code'>: the ontology's own code whose stated meaning says
   the same as the qualifier" or null,
 "options": [{{"meaning": "<business meaning>", "ontology": "<Object.field> or <Object.field = 'code'>"}}, ...],
 "clarifying_question": "<one short question naming those options>" or null,
 "assumption": "<the option you would take if nobody could be asked>" or null,
 "each_record": true | false,
 "anchor": {{"object": "<the object whose records the question is about>",
            "filter": {{"<field or field path>": {{"<operator>": <value>}}}}}} or null,
 "hypotheses": ["<explanation to check>", ...]}}
- Not a qualifier: the property asked for (its status, its value), a superlative (largest,
  latest), or a record's name or number.
- qualifier_meaning: a code whose stated meaning says the same thing as the qualifier, or a value
  the ontology lists that is the qualifier itself. Then options is [].
- options: only when no code says the same thing and two or more different fields or codes in
  the context could each be meant; [] when nothing in the context could be meant.
- anchor: for an investigation (why, what caused, what is holding something up) and for the
  status of a named record: the object and the filter selecting its records, with field paths
  (e.g. {e.root}, {{"{e.to_one}": {{"contains": "…"}}}}). Operators: eq, ne, gt, gte, lt, lte, in, nin,
  contains, startsWith, endsWith, isNull. each_record: true when it asks about several records.
- "query" otherwise; the code decides whether to ask back.
"""


TRAVERSE = """\
Answer the question from the records below: each read with everything it is related to, one
relationship away. Name only the records the question asks about and leave out the ones that do
not qualify (those already done, when it asks what is holding something up). Explain each from its
own related records,
using the code meanings given; give each record its own reason when it asks about several, with
the records and values that show it, and what should be done when it asks. Short plain text,
amounts with their currency code.
"""

CHECK = """\
Check one explanation for the question by reading the data, including the related records the
context's relationships lead to. End with one line "VERDICT: supported", "VERDICT: refuted" or
"VERDICT: unknown", then the evidence: for each record concerned, the records and values that
decide it.
"""

CONCLUDE = """\
Answer the question from the investigation's findings below, each record with its own reason, the
records and values that show it, and what should be done when it asks. Say what is not known.
Short plain text, amounts with their currency code.
"""

ANSWER = """\
Write the final answer from the draft below. Keep every record and value that answers the
question, with codes and their meanings, amounts with their currency code, and dates. Leave out
the reasoning and the records that do not qualify. When a meaning was assumed for a word of the
question, say which in one short line. Short plain text; no question back.
"""
