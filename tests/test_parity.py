"""Exact reference scores, run when the shared-task corpora are present.

The expected counts come from the M2 scorer that ships with the official
CoNLL-2014 evaluation and from the ERRANT command-line tool. Recording them
here turns a change in alignment or merging into a visible failure instead of
a small metric drift.
"""

from conftest import (
    BEA_GOLD,
    BEA_HYPOTHESES,
    CONLL_GOLD,
    CONLL_HYPOTHESES,
    requires_corpora,
)

from gec_scorer import ScoreResult, count_edits
from gec_scorer.result import result_from_counts


def _rounded(result: ScoreResult) -> tuple[float, float, float]:
    return (
        round(result.precision, 4),
        round(result.recall, 4),
        round(result.f_beta, 4),
    )


@requires_corpora
def test_conll_m2_matches_the_official_scorer():
    counts = count_edits(CONLL_HYPOTHESES, CONLL_GOLD)

    assert (counts.tp, counts.fp, counts.fn) == (1074, 354, 1574)
    assert _rounded(result_from_counts(counts, 0.5)) == (0.7521, 0.4056, 0.6423)


@requires_corpora
def test_conll_errant_matches_the_reference_tool():
    counts = count_edits(CONLL_HYPOTHESES, CONLL_GOLD, metric="errant")

    assert (counts.tp, counts.fp, counts.fn) == (1027, 431, 1615)
    assert _rounded(result_from_counts(counts, 0.5)) == (0.7044, 0.3887, 0.6060)


@requires_corpora
def test_bea_errant_matches_the_reference_tool():
    counts = count_edits(BEA_HYPOTHESES, BEA_GOLD, metric="errant")

    assert (counts.tp, counts.fp, counts.fn) == (2644, 1411, 4817)
    assert _rounded(result_from_counts(counts, 0.5)) == (0.6520, 0.3544, 0.5583)
