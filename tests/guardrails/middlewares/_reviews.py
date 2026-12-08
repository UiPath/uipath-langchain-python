"""A runtime that traces the reviews that pause a run."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from uipath_langchain.guardrails.tracing import (
    GuardrailReview,
    GuardrailReviewOutcome,
    register_guardrail_review_tracker,
)


@dataclass
class ReviewTracker:
    pauses: list[GuardrailReview] = field(default_factory=list)
    decisions: list[tuple[GuardrailReview, GuardrailReviewOutcome]] = field(
        default_factory=list
    )

    def paused(self, review: GuardrailReview) -> None:
        self.pauses.append(review)

    def decided(self, review: GuardrailReview, outcome: GuardrailReviewOutcome) -> None:
        self.decisions.append((review, outcome))


@contextmanager
def tracking_reviews() -> Iterator[ReviewTracker]:
    tracker = ReviewTracker()
    register_guardrail_review_tracker(tracker)
    try:
        yield tracker
    finally:
        register_guardrail_review_tracker(None)
