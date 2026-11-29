"""The words a question or an ontology text is matched by — one rule for every part of the SDK,
the same as the runtime's Context API: camelCase and snake_case split, lower case, a plural or past
ending dropped, words that carry no meaning left out."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an and are as at be by can did do does for from give has have how i in is it its list many me "
    "much my of on or our show tell that the their them there these this to was were what when where "
    "which who whose why with all each every any per only s".split()
)
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NOT_WORD = re.compile(r"[^\w]+")


def stem(word: str) -> str:
    """``word`` without a plural or past ending, when what is left is still a word. "es" belongs
    to the plural only after ss, us or x (addresses, statuses, boxes); "cases" is "case" + "s"."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "uses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    return word


def words(text: str | None) -> list[str]:
    """The meaningful words of ``text``, in order, normalised."""
    if not text:
        return []
    spaced = _CAMEL.sub(" ", text).replace("_", " ")
    return [
        w
        for w in (stem(raw) for raw in _NOT_WORD.split(spaced.lower()))
        if w and w not in STOPWORDS
    ]
