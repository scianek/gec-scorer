"""Public scoring functions with file and in-memory input support."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errant import BATCH_SIZE, reextract_gold_edits
from .errant_compare import evaluate as errant_evaluate
from .io import GoldEdits, load_hypotheses, load_m2, parse_m2
from .m2 import evaluate as m2_evaluate
from .result import Counts, ScoreResult, result_from_counts

METRICS = ("m2", "errant")

_HYPOTHESIS_PATH_SUFFIXES = (".txt", ".m2", ".gz")


def _looks_like_path(value: str) -> bool:
    """Whether a single-line string names a data file rather than a sentence."""
    if any(character.isspace() for character in value):
        return False
    return value.endswith(_HYPOTHESIS_PATH_SUFFIXES) or "/" in value or "\\" in value


def resolve_hypotheses(
    hypotheses: str | Path | Sequence[str] | Iterable[str],
) -> list[str]:
    """Normalize hypothesis input to a list of sentences.

    A path or an existing file name is read from disk, a multi-line string is split into
    sentences and any other iterable is treated as already tokenized sentences. A
    single-line string that looks like a data file but does not exist raises
    FileNotFoundError rather than being scored as a sentence.
    """
    if isinstance(hypotheses, Path):
        return load_hypotheses(hypotheses)
    if isinstance(hypotheses, bytes):
        raise TypeError("Hypotheses must be text, not bytes")

    if isinstance(hypotheses, str):
        if "\n" in hypotheses:
            return [line.strip() for line in hypotheses.splitlines()]
        if os.path.isfile(hypotheses):
            return load_hypotheses(hypotheses)
        if _looks_like_path(hypotheses):
            raise FileNotFoundError(f"Hypothesis file not found: {hypotheses!r}")
        return [hypotheses.strip()]

    if hasattr(hypotheses, "__iter__"):
        return [str(sentence).strip() for sentence in hypotheses]

    raise TypeError(f"Unsupported hypothesis input: {type(hypotheses).__name__}")


def resolve_m2(m2: str | Path | Sequence[str]) -> tuple[list[str], list[GoldEdits]]:
    """Load gold M2 data from a path or from in-memory M2 text."""
    if isinstance(m2, Path):
        return load_m2(m2)

    if isinstance(m2, bytes):
        raise TypeError("M2 input must be text, not bytes")

    if isinstance(m2, str):
        if os.path.isfile(m2):
            return load_m2(m2)
        if "\n" in m2 or m2.lstrip().startswith("S "):
            return parse_m2(m2)
        raise FileNotFoundError(f"Gold M2 file not found: {m2!r}")

    if isinstance(m2, Sequence):
        parts = [str(part).rstrip("\n") for part in m2]
        # Blocks need a blank line; raw M2 lines do not.
        separator = "\n\n" if any("\n" in part for part in parts) else "\n"
        return parse_m2(separator.join(parts))


def _prepare(
    hypotheses: str | Path | Sequence[str] | Iterable[str],
    m2: str | Path | Sequence[str],
) -> tuple[list[str], list[str], list[GoldEdits]]:
    hyp_sentences = resolve_hypotheses(hypotheses)
    sources, gold_edits = resolve_m2(m2)

    if len(hyp_sentences) != len(sources):
        raise ValueError(
            f"Sentence count mismatch: got {len(hyp_sentences)} hypotheses, "
            f"but found {len(sources)} source sentences in the gold data."
        )
    return hyp_sentences, sources, gold_edits


@lru_cache(maxsize=1)
def _option_names() -> frozenset[str]:
    """Return every keyword option the scorers expose."""
    names: set[str] = set()
    for scorer in (m2_evaluate, errant_evaluate, score_m2, score_errant):
        for parameter in inspect.signature(scorer).parameters.values():
            if parameter.default is not inspect.Parameter.empty:
                names.add(parameter.name)
    return frozenset(names)


def _metric_kwargs(
    scorer: Callable[..., Any], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Drop keyword arguments the selected scorer does not accept.

    The two metrics take different options, so a keyword like
    `max_unchanged_words` must not reach the ERRANT scorer when the caller
    selects `metric="errant"`. A name that no scorer accepts is a typo and
    raises TypeError instead of being ignored.
    """
    unknown = sorted(set(kwargs) - _option_names())
    if unknown:
        raise TypeError(
            f"Unknown option(s): {', '.join(unknown)}. "
            f"Valid options are: {', '.join(sorted(_option_names()))}"
        )

    parameters = inspect.signature(scorer).parameters
    return {key: value for key, value in kwargs.items() if key in parameters}


def count_edits(
    hypotheses: str | Path | Sequence[str] | Iterable[str],
    m2: str | Path | Sequence[str],
    *,
    metric: str = "m2",
    reextract_gold: bool = False,
    **kwargs,
) -> Counts:
    """Return the TP/FP/FN counts behind a score.

    With `metric="errant"` and `reextract_gold=True` the reference edits
    are extracted from the gold target sentences with the local pipeline
    instead of being taken from the M2 annotation. It has no effect on the M2
    scorer, which reads the annotation as given.
    """
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}. Choose from {', '.join(METRICS)}")

    hyp_sentences, sources, gold_edits = _prepare(hypotheses, m2)

    if metric == "m2":
        return m2_evaluate(
            hyp_sentences,
            sources,
            gold_edits,
            **_metric_kwargs(m2_evaluate, kwargs),
        )
    if metric == "errant":
        options = _metric_kwargs(errant_evaluate, kwargs)
        if reextract_gold:
            gold_edits = reextract_gold_edits(
                sources,
                gold_edits,
                batch_size=options.get("batch_size", BATCH_SIZE),
            )
        return errant_evaluate(
            hyp_sentences,
            sources,
            gold_edits,
            **options,
        )


def score_m2(
    hypotheses: str | Path | Sequence[str] | Iterable[str],
    m2: str | Path | Sequence[str],
    *,
    beta: float = 0.5,
    max_unchanged_words: int = 2,
    ignore_whitespace_casing: bool = False,
) -> ScoreResult:
    """Score hypotheses with the MaxMatch (M2) algorithm.

    Parameters
    ----------
    hypotheses:
        System output as a path, a multi-line string or an iterable of
        tokenized sentences.
    m2:
        Gold annotations as an M2 path or M2-formatted text.
    beta:
        Recall weight in F-beta. The default 0.5 matches the M2 scorer.
    max_unchanged_words:
        Maximum number of unchanged tokens bridged when merging edits.
    ignore_whitespace_casing:
        Exclude edits that only change whitespace or casing.
    """
    counts = count_edits(
        hypotheses,
        m2,
        metric="m2",
        beta=beta,
        max_unchanged_words=max_unchanged_words,
        ignore_whitespace_casing=ignore_whitespace_casing,
    )
    return result_from_counts(counts, beta)


def score_errant(
    hypotheses: str | Path | Sequence[str] | Iterable[str],
    m2: str | Path | Sequence[str],
    *,
    beta: float = 0.5,
    batch_size: int = BATCH_SIZE,
    reextract_gold: bool = False,
) -> ScoreResult:
    """Score hypotheses with ERRANT's span-based edit comparison.

    `batch_size` controls how many spaCy documents are processed per batch.
    `reextract_gold` re-extracts the reference edits from the gold target
    sentences with the local pipeline, matching `errant_m2 -auto`, instead
    of using the M2 annotation as given. It is off by default because the
    shared-task benchmarks are scored against the annotation as given.
    """
    counts = count_edits(
        hypotheses,
        m2,
        metric="errant",
        beta=beta,
        batch_size=batch_size,
        reextract_gold=reextract_gold,
    )
    return result_from_counts(counts, beta)


def score(
    hypotheses: str | Path | Sequence[str] | Iterable[str],
    m2: str | Path | Sequence[str],
    *,
    metric: str,
    reextract_gold: bool = False,
    **kwargs,
) -> ScoreResult:
    """Score with the selected metric.

    `metric` is a required keyword-only argument set to `"m2"` or `"errant"`. Extra
    keyword arguments are forwarded only when the metric's scorer accepts them, so
    metric-specific options can be passed to either metric. `reextract_gold` applies to
    ERRANT and is ignored by the M2 scorer.
    """
    if metric == "m2":
        return score_m2(hypotheses, m2, **_metric_kwargs(score_m2, kwargs))
    if metric == "errant":
        return score_errant(
            hypotheses,
            m2,
            reextract_gold=reextract_gold,
            **_metric_kwargs(score_errant, kwargs),
        )
    raise ValueError(f"Unknown metric {metric!r}. Choose from {', '.join(METRICS)}")
