"""Scoring results and metric helpers shared by the M2 and ERRANT scorers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreResult:
    """Aggregate precision, recall and F-beta for a GEC system.

    The result can be read three ways::

        result.precision
        result["f_0.5"]
        p, r, f = result
    """

    precision: float
    recall: float
    f_beta: float
    beta: float

    def as_dict(self) -> dict[str, float]:
        """Return the metrics using the key names of the official scorer."""
        return {
            "precision": self.precision,
            "recall": self.recall,
            f"f_{self.beta}": self.f_beta,
        }

    def __getitem__(self, key: str) -> float:
        metrics = self.as_dict()
        if key in metrics:
            return metrics[key]
        if key in ("f_beta", "f1"):
            return self.f_beta
        raise KeyError(key)

    def __iter__(self) -> Iterator[float]:
        yield self.precision
        yield self.recall
        yield self.f_beta

    def __repr__(self) -> str:
        return (
            f"ScoreResult(precision={self.precision:.4f}, "
            f"recall={self.recall:.4f}, "
            f"f_{self.beta}={self.f_beta:.4f})"
        )


@dataclass(frozen=True)
class Counts:
    """Edit counts behind a ScoreResult."""

    tp: int
    fp: int
    fn: int

    @property
    def proposed(self) -> int:
        return self.tp + self.fp

    @property
    def gold(self) -> int:
        return self.tp + self.fn


def f_beta(precision: float, recall: float, beta: float) -> float:
    """Harmonic mean of precision and recall, weighting recall by beta."""
    denominator = beta * beta * precision + recall
    if denominator == 0.0:
        return 0.0
    return (1.0 + beta * beta) * precision * recall / denominator


def _f_beta_from_counts(correct: int, proposed: int, gold: int, beta: float) -> float:
    """F-beta from raw counts, matching the official empty-set rule."""
    denominator = beta * beta * gold + proposed
    if denominator == 0:
        return 1.0 if correct == 0 else 0.0
    return (1.0 + beta * beta) * correct / denominator


def result_from_counts(counts: Counts, beta: float) -> ScoreResult:
    """Convert edit counts into precision, recall and F-beta.

    Empty denominators follow the official scorer: a system that proposes no edits has
    perfect precision, and a reference with no edits gives perfect recall.
    """
    precision = counts.tp / counts.proposed if counts.proposed else 1.0
    recall = counts.tp / counts.gold if counts.gold else 1.0
    return ScoreResult(
        precision=precision,
        recall=recall,
        f_beta=f_beta(precision, recall, beta),
        beta=beta,
    )
