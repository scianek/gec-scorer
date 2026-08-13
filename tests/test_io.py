"""Tests for M2 parsing and hypothesis loading.

Paragraph-style M2 blocks (several `S` lines followed by one `A` list) use
token offsets that are cumulative over the whole block. Every edit must be
re-indexed against its own sentence, and `noop` annotations must survive.
"""

import gzip
from pathlib import Path

import pytest

from gec_scorer import count_edits, score_errant, score_m2
from gec_scorer.io import load_hypotheses, load_m2, parse_m2

MULTI_SENTENCE_M2 = """\
S He go to school .
S She have a cat .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
A 6 7|||R:VERB|||has|||REQUIRED|||-NONE-|||0
"""


def test_multi_sentence_block_reindexes_each_sentence():
    sources, edits = parse_m2(MULTI_SENTENCE_M2)

    assert sources == ["He go to school .", "She have a cat ."]
    assert edits[0][0] == [(1, 2, "go", ["goes"], "R:VERB")]
    assert edits[1][0] == [(1, 2, "have", ["has"], "R:VERB")]


def test_multi_sentence_block_returns_original_tokens_of_the_right_sentence():
    _, edits = parse_m2(MULTI_SENTENCE_M2)
    assert edits[1][0][0][2] == "have"


def test_paragraph_edits_do_not_leak_across_sentences():
    m2 = """\
S a b .
S c d .
S e f .
A 1 2|||R:NOUN|||B|||REQUIRED|||-NONE-|||0
A 4 5|||R:NOUN|||D|||REQUIRED|||-NONE-|||0
A 7 8|||R:NOUN|||F|||REQUIRED|||-NONE-|||0
"""
    _, edits = parse_m2(m2)

    assert edits[0][0] == [(1, 2, "b", ["B"], "R:NOUN")]
    assert edits[1][0] == [(1, 2, "d", ["D"], "R:NOUN")]
    assert edits[2][0] == [(1, 2, "f", ["F"], "R:NOUN")]


def test_edits_outside_every_sentence_window_are_dropped():
    m2 = """\
S a b .
S c d .
A 1 2|||R:NOUN|||B|||REQUIRED|||-NONE-|||0
A 40 41|||R:NOUN|||Z|||REQUIRED|||-NONE-|||0
"""
    sources, edits = parse_m2(m2)

    assert sources == ["a b .", "c d ."]
    assert edits[0][0] == [(1, 2, "b", ["B"], "R:NOUN")]
    assert edits[1][0] == []


def test_boundary_insertion_belongs_to_the_following_sentence():
    m2 = """\
S a b .
S c d .
A 3 3|||M:DET|||the|||REQUIRED|||-NONE-|||0
"""
    _, edits = parse_m2(m2)

    assert edits[0][0] == []
    assert edits[1][0] == [(0, 0, "", ["the"], "M:DET")]

    counts = count_edits(["a b .", "the c d ."], m2)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)


def test_boundary_insertion_in_the_final_sentence_is_kept():
    m2 = """\
S a b .
S c d .
A 6 6|||M:DET|||the|||REQUIRED|||-NONE-|||0
"""
    _, edits = parse_m2(m2)

    assert edits[0][0] == []
    assert edits[1][0] == [(3, 3, "", ["the"], "M:DET")]

    counts = count_edits(["a b .", "c d . the"], m2)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)


def test_sentence_without_edits_keeps_an_empty_annotation_list():
    m2 = """\
S a b .
S c d .
A 1 2|||R:NOUN|||B|||REQUIRED|||-NONE-|||0
"""
    _, edits = parse_m2(m2)

    assert 0 in edits[1]
    assert edits[1][0] == []


def test_noop_annotations_are_preserved_per_sentence():
    m2 = MULTI_SENTENCE_M2 + ("A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||1\n")
    sources, edits = parse_m2(m2)

    assert len(sources) == 2
    assert edits[0][1] == [(-1, -1, "", [""], "noop")]
    assert edits[1][1] == [(-1, -1, "", [""], "noop")]


def test_minus_one_span_is_preserved_with_its_category():
    m2 = """\
S He goes to school .
A -1 -1|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
"""
    _, edits = parse_m2(m2)

    assert edits[0][0] == [(-1, -1, "", ["goes"], "R:VERB")]


def test_block_without_annotations_defaults_to_empty_edits():
    sources, edits = parse_m2("S He goes to school .\n")

    assert sources == ["He goes to school ."]
    assert edits == [{0: []}]


def test_multi_sentence_block_scores_both_sentences():
    counts = count_edits(["He goes to school .", "She have a cat ."], MULTI_SENTENCE_M2)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 1)

    perfect = score_m2(["He goes to school .", "She has a cat ."], MULTI_SENTENCE_M2)
    assert perfect.precision == perfect.recall == perfect.f_beta == 1.0


def test_multi_sentence_block_is_scored_by_errant_too():
    counts = count_edits(
        ["He goes to school .", "She have a cat ."],
        MULTI_SENTENCE_M2,
        metric="errant",
    )
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 1)

    assert (
        score_errant(
            ["He went to school .", "She has a cat ."],
            MULTI_SENTENCE_M2.replace(
                "A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0",
                "A 1 2|||R:VERB|||went|||REQUIRED|||-NONE-|||0",
            ),
        ).f_beta
        == 1.0
    )


def test_multi_sentence_block_loads_from_file(tmp_path: Path):
    path = tmp_path / "paragraph.m2"
    path.write_text(MULTI_SENTENCE_M2, encoding="utf-8")

    sources, edits = load_m2(path)
    assert sources == ["He go to school .", "She have a cat ."]
    assert edits[1][0] == [(1, 2, "have", ["has"], "R:VERB")]


def test_gzip_hypothesis_file(tmp_path: Path):
    path = tmp_path / "hypotheses.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("He goes to school .\n")
    assert load_hypotheses(path) == ["He goes to school ."]


def test_gold_edit_spanning_two_sentences_raises():
    m2 = (
        "S He go to school .\n"
        "S She have a cat .\n"
        "A 3 7|||R:VERB|||goes|||REQUIRED|||-NONE-|||0\n"
    )

    with pytest.raises(ValueError, match="spans more than one sentence"):
        parse_m2(m2)
