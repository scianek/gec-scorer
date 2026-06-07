"""Corpus comparison of hypothesis and reference edits.

This follows ERRANT's `compare_m2` at the span-based correction level: an
edit is identified by its source span and correction string, and greedy
matching is performed for every hypothesis/reference annotator pair.

Adapted from ERRANT's `commands/compare_m2.py`
(https://github.com/chrisjbryant/errant), MIT licensed, Copyright (c) 2023
Christopher Bryant and Mariano Felice. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

from collections.abc import Sequence

from errant.commands.compare_m2 import computeFScore as compute_f_score

from .errant import BATCH_SIZE, extract_edits_batch
from .io import GoldEdit, GoldEdits
from .result import Counts

SpanKey = tuple[int, int, str]
Group = tuple[tuple[SpanKey, ...], int]


class CoderEdits(dict[SpanKey, list[str]]):
    """Edits keyed by `(start, end, correction)`.

    `groups` keeps the keys that are acceptable matches for each source edit,
    together with the edit's occurrence count. An edit with alternative
    corrections registers one key per alternative, so comparison counts it
    once whichever alternative matched.
    """

    def __init__(self) -> None:
        super().__init__()
        self.groups: list[Group] = []


def process_edits(edits: Sequence[GoldEdit]) -> CoderEdits:
    """Turn parsed edits into the keyed form used for comparison."""
    processed = CoderEdits()
    if not edits:
        processed[(-1, -1, "")] = ["noop"]
        processed.groups.append((((-1, -1, ""),), 1))
        return processed

    for start, end, _, corrections, category in edits:
        # ERRANT does not score unclassified edits.
        if category == "UNK":
            continue

        corrections = list(dict.fromkeys(corrections)) or [""]
        keys = tuple((start, end, alternative) for alternative in corrections)
        for key in keys:
            processed.setdefault(key, []).append(category)
        processed.groups.append((keys, 1))

    return processed


def compare_edits(hypothesis: CoderEdits, reference: CoderEdits) -> Counts:
    """Count matching, spurious and missed edits for one annotator pair."""
    tp = 0
    fp = 0
    fn = 0

    for keys, occurrences in hypothesis.groups:
        if hypothesis[keys[0]][0] == "noop":
            continue
        if not any(key in reference for key in keys):
            fp += occurrences

    for keys, occurrences in reference.groups:
        if reference[keys[0]][0] == "noop":
            continue
        if any(key in hypothesis for key in keys):
            tp += occurrences
        else:
            fn += occurrences

    return Counts(tp=tp, fp=fp, fn=fn)


def evaluate(
    hypotheses: Sequence[str],
    sources: Sequence[str],
    gold_edits: Sequence[GoldEdits],
    beta: float = 0.5,
    batch_size: int = BATCH_SIZE,
) -> Counts:
    """Score all sentences, choosing the best annotation set per sentence."""
    if not (len(hypotheses) == len(sources) == len(gold_edits)):
        raise ValueError(
            "Hypothesis, source and gold counts differ: "
            f"{len(hypotheses)}, {len(sources)}, {len(gold_edits)}"
        )

    extracted = extract_edits_batch(zip(sources, hypotheses), batch_size)

    total = Counts(tp=0, fp=0, fn=0)
    for edits, edit_sets in zip(extracted, gold_edits):
        hypothesis = process_edits(
            [
                (start, end, original, corrections, "NA")
                for start, end, original, corrections in edits
            ]
        )
        ref_dict = {
            annotator: process_edits(annotator_edits)
            for annotator, annotator_edits in edit_sets.items()
        }

        best_tp = 0
        best_fp = 0
        best_fn = 0
        best_f = -1.0

        for reference in ref_dict.values():
            counts = compare_edits(hypothesis, reference)
            _, _, f_value = compute_f_score(
                counts.tp + total.tp,
                counts.fp + total.fp,
                counts.fn + total.fn,
                beta,
            )
            if (
                f_value > best_f
                or (f_value == best_f and counts.tp > best_tp)
                or (f_value == best_f and counts.tp == best_tp and counts.fp < best_fp)
                or (
                    f_value == best_f
                    and counts.tp == best_tp
                    and counts.fp == best_fp
                    and counts.fn < best_fn
                )
            ):
                best_tp = counts.tp
                best_fp = counts.fp
                best_fn = counts.fn
                best_f = f_value

        total = Counts(
            tp=total.tp + best_tp,
            fp=total.fp + best_fp,
            fn=total.fn + best_fn,
        )

    return total
