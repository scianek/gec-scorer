"""GEC evaluation: MaxMatch (M2) and ERRANT scorers in pure Python."""

from __future__ import annotations

from .api import count_edits, score, score_errant, score_m2
from .errant import reextract_gold_edits
from .io import load_hypotheses, load_m2, parse_m2
from .result import Counts, ScoreResult

__version__ = "0.1.0"

__all__ = [
    "Counts",
    "ScoreResult",
    "count_edits",
    "load_hypotheses",
    "load_m2",
    "parse_m2",
    "reextract_gold_edits",
    "score",
    "score_errant",
    "score_m2",
]
