"""GEC evaluation: MaxMatch (M2) and ERRANT scorers in Python."""

from __future__ import annotations

from .io import load_hypotheses, load_m2, parse_m2, read_text
from .result import Counts, ScoreResult

__version__ = "0.1.0"

__all__ = [
    "Counts",
    "ScoreResult",
    "load_hypotheses",
    "load_m2",
    "parse_m2",
    "read_text",
]
