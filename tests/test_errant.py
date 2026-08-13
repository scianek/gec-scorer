import pytest

from gec_scorer import score_errant
from gec_scorer.errant import (
    extract_edits,
    extract_edits_batch,
)
from gec_scorer.errant_compare import compare_edits, compute_f_score, process_edits


def test_rule_merger_splits_adjacent_substitutions():
    edits = extract_edits("This are wrong .", "This is right .")
    assert edits == [(1, 2, "are", ["is"]), (2, 3, "wrong", ["right"])]


def test_identical_sentences_have_no_edits():
    assert extract_edits("A simple sentence .", "A simple sentence .") == []


def test_compare_counts_match_fp_and_fn():
    hypothesis = process_edits([(1, 2, "go", ["goes"], "NA")])
    reference = process_edits(
        [(1, 2, "go", ["goes"], "R:VERB"), (4, 5, "a", [""], "U:DET")]
    )
    counts = compare_edits(hypothesis, reference)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 1)


def test_unk_edits_are_ignored():
    reference = process_edits([(1, 2, "go", ["goes"], "UNK")])
    assert reference == {}

    hypothesis = process_edits([(1, 2, "go", ["goes"], "NA")])
    counts = compare_edits(hypothesis, reference)
    assert (counts.tp, counts.fp, counts.fn) == (0, 1, 0)


def test_compute_f_score_rounds_like_errant():
    assert compute_f_score(2644, 1411, 4817, 0.5) == (0.652, 0.3544, 0.5583)


def test_alternative_gold_corrections_are_accepted():
    reference = process_edits([(1, 2, "go", ["goes", "went"], "R:VERB")])
    for correction in ("goes", "went"):
        hypothesis = process_edits([(1, 2, "go", [correction], "NA")])
        counts = compare_edits(hypothesis, reference)
        assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)


def test_alternative_corrections_are_counted_once():
    reference = process_edits([(1, 2, "go", ["goes", "went"], "R:VERB")])
    hypothesis = process_edits(
        [(1, 2, "go", ["goes"], "NA"), (1, 2, "go", ["went"], "NA")]
    )
    counts = compare_edits(hypothesis, reference)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)


def test_unmatched_alternative_counts_one_false_negative():
    reference = process_edits([(1, 2, "go", ["goes", "went"], "R:VERB")])
    hypothesis = process_edits([(2, 3, "to", ["too"], "NA")])
    counts = compare_edits(hypothesis, reference)
    assert (counts.tp, counts.fp, counts.fn) == (0, 1, 1)


def test_score_errant_accepts_alternative_gold_corrections():
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes||went|||REQUIRED|||-NONE-|||0
"""
    for hypothesis in ("He goes to school .\n", "He went to school .\n"):
        result = score_errant(hypothesis, m2)
        assert (result.precision, result.recall, result.f_beta) == (1.0, 1.0, 1.0)


def test_extraction_minimises_shared_prefix_and_suffix():
    assert extract_edits("He go to school .", "He goes to school .") == [
        (1, 2, "go", ["goes"])
    ]


def test_batched_parsing_matches_sequential_extraction():
    pairs = [
        ("He go to school .", "He goes to school ."),
        ("A simple sentence .", "A simple sentence ."),
        ("The cat sat on the mat .", "The cat sat on a mat ."),
        ("She do n't like it .", "She does n't like it ."),
    ]

    sequential = [extract_edits(source, hypothesis) for source, hypothesis in pairs]
    assert extract_edits_batch(pairs, batch_size=2) == sequential
    assert extract_edits_batch(pairs, batch_size=3) == sequential


def test_score_errant_batch_size_is_configurable():
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0

S She have a cat .
A 1 2|||R:VERB|||has|||REQUIRED|||-NONE-|||0
"""
    hypotheses = ["He goes to school .", "She has a cat ."]
    assert score_errant(hypotheses, m2, batch_size=1).f_beta == 1.0
    assert score_errant(hypotheses, m2, batch_size=256).f_beta == 1.0


def test_score_errant_in_memory():
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
"""
    result = score_errant("He goes to school .\n", m2)
    assert (result.precision, result.recall, result.f_beta) == (1.0, 1.0, 1.0)


def test_mismatched_counts_raise():
    m2 = "S He go to school .\nA 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0\n"
    with pytest.raises(ValueError, match="Sentence count mismatch"):
        score_errant(["one", "two"], m2)


def test_alignment_detects_transposition():
    source = "The cat sat on the mat ."
    hypothesis = "The cat sat the on mat ."

    assert extract_edits(source, hypothesis) == [(3, 5, "on the", ["the on"])]


def test_rule_merger_treats_contraction_as_one_substitution():
    assert extract_edits("He do n't like it .", "He does n't like it .") == [
        (1, 2, "do", ["does"])
    ]


def test_noop_edits_compare_as_empty():
    counts = compare_edits(process_edits([]), process_edits([]))
    assert (counts.tp, counts.fp, counts.fn) == (0, 0, 0)
