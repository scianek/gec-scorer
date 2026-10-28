import gzip
from pathlib import Path

import pytest

from gec_scorer import ScoreResult, count_edits, score_m2
from gec_scorer.io import load_m2
from gec_scorer.m2 import _edit_graph, _levenshtein_matrix, _merge_graph


def test_perfect_hypothesis_without_edits():
    m2 = """\
S He goes to school .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["He goes to school ."], m2)
    assert isinstance(result, ScoreResult)
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f_beta == 1.0


def test_insertion_edit():
    m2 = """\
S He goes to school .
A 3 3|||M:DET|||the|||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["He goes to the school ."], m2)
    assert (result.precision, result.recall, result.f_beta) == (1.0, 1.0, 1.0)


def test_multi_token_insertion_at_sentence_start():
    m2 = """\
S sat .
A 0 0|||M:DET|||The big cat|||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["The big cat sat ."], m2)
    assert (result.precision, result.recall, result.f_beta) == (1.0, 1.0, 1.0)


def test_duplicate_gold_edit_is_counted_per_occurrence():
    m2 = """\
S a b .
A 1 2|||R:NOUN|||c|||REQUIRED|||-NONE-|||0
A 1 2|||R:NOUN|||c|||REQUIRED|||-NONE-|||0
"""
    counts = count_edits(["a c ."], m2)
    assert (counts.tp, counts.fn) == (2, 0)


def test_merge_graph_keeps_m2scorer_duplicate_edges():
    source = ["He", "go", "to", "school", "."]
    hypothesis = ["He", "goes", "to", "school", "."]
    matrix1, backpointers1 = _levenshtein_matrix(source, hypothesis, 1, 1, 1)
    matrix2, backpointers2 = _levenshtein_matrix(source, hypothesis, 1, 1, 2)
    vertices1, edges1, distances1, edits1 = _edit_graph(matrix1, backpointers1)
    vertices2, edges2, distances2, edits2 = _edit_graph(matrix2, backpointers2)

    _, edges, _, _ = _merge_graph(
        vertices1,
        vertices2,
        edges1,
        edges2,
        distances1,
        distances2,
        edits1,
        edits2,
    )

    assert len(edges) == 14
    assert len(set(edges)) == 9


def test_deletion_edit():
    m2 = """\
S He is very happy .
A 2 3|||U:ADV||||||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["He is happy ."], m2)
    assert (result.precision, result.recall, result.f_beta) == (1.0, 1.0, 1.0)


def test_partial_correction():
    m2 = """\
S He go to a school yesterday .
A 1 2|||R:VERB:TENSE|||went|||REQUIRED|||-NONE-|||0
A 3 4|||U:DET||||||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["He went to a school yesterday ."], m2)
    assert result.precision == 1.0
    assert result.recall == pytest.approx(0.5)
    assert result.f_beta == pytest.approx(0.8333333333)


def test_alternative_corrections():
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes||went|||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["He went to school ."], m2)
    assert result.precision == 1.0
    assert result.recall == 1.0


def test_multiple_annotators_pick_best():
    m2 = """\
S The cat sat at mat .
A 3 4|||Prep|||on|||REQUIRED|||-NONE-|||0
A 4 4|||ArtOrDet|||the||a|||REQUIRED|||-NONE-|||0

S The dog .
A 1 2|||NN|||dogs|||REQUIRED|||-NONE-|||0
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||1

S Giant otters is an apex predator .
A 2 3|||SVA|||are|||REQUIRED|||-NONE-|||0
A 3 4|||ArtOrDet|||-NONE-|||REQUIRED|||-NONE-|||0
A 5 6|||NN|||predators|||REQUIRED|||-NONE-|||0
A 1 2|||NN|||otter|||REQUIRED|||-NONE-|||1
"""
    hypotheses = [
        "A cat sat on the mat .",
        "The dog .",
        "Giant otters are apex predator .",
    ]
    counts = count_edits(hypotheses, m2)
    assert counts.tp == 4
    assert counts.fp == 1
    assert counts.fn == 1

    result = score_m2(hypotheses, m2)
    assert result.precision == pytest.approx(0.8)
    assert result.recall == pytest.approx(0.8)
    assert result.f_beta == pytest.approx(0.8)


def test_ignore_whitespace_casing():
    m2 = """\
S He goes to school .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""
    hypothesis = ["he goes to school ."]
    strict = score_m2(hypothesis, m2)
    assert strict.precision == 0.0
    assert strict.recall == 1.0

    lenient = score_m2(hypothesis, m2, ignore_whitespace_casing=True)
    assert lenient.precision == 1.0
    assert lenient.recall == 1.0
    assert lenient.f_beta == 1.0


def test_ignore_whitespace_casing_skips_gold_casing_edits():
    m2 = """\
S the cat
A 0 1|||R:CASE|||The|||REQUIRED|||-NONE-|||0
"""
    counts = count_edits(["The cat"], m2, ignore_whitespace_casing=True)
    assert (counts.tp, counts.fp, counts.fn) == (0, 0, 0)

    result = score_m2(["The cat"], m2, ignore_whitespace_casing=True)
    assert (result.precision, result.recall, result.f_beta) == (1.0, 1.0, 1.0)


def test_ignore_whitespace_casing_does_not_penalise_unfixed_casing():
    m2 = """\
S the cat
A 0 1|||R:CASE|||The|||REQUIRED|||-NONE-|||0
A 1 2|||R:NOUN|||dog|||REQUIRED|||-NONE-|||0
"""
    counts = count_edits(["the dog"], m2, ignore_whitespace_casing=True)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)

    assert count_edits(["the dog"], m2).fn == 1


def test_in_memory_inputs():
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
"""
    result = score_m2("He goes to school .\n", m2)
    assert result.f_beta == 1.0


def test_path_objects(simple_m2: Path, simple_hypotheses: Path):
    result = score_m2(simple_hypotheses, simple_m2)
    assert result.precision == 1.0


def test_sentence_count_mismatch(simple_m2: Path):
    with pytest.raises(ValueError, match="Sentence count mismatch"):
        score_m2(["He goes to school .", "Another sentence ."], simple_m2)


def test_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError) as error:
        score_m2(["x"], tmp_path / "missing.m2")
    assert "missing.m2" in str(error.value)


def test_multi_sentence_paragraph_block_scores():
    m2 = """\
S He go to school .
S She have a cat .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
A 6 7|||R:VERB|||has|||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["He goes to school .", "She has a cat ."], m2)
    assert (result.precision, result.recall, result.f_beta) == (1.0, 1.0, 1.0)


def test_noop_only_gold_scores_perfectly():
    m2 = """\
S He goes to school .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""
    counts = count_edits(["He goes to school ."], m2)
    assert (counts.tp, counts.fp, counts.fn) == (0, 0, 0)
    assert score_m2(["He goes to school ."], m2).f_beta == 1.0


def test_empty_hypothesis_line_is_scored():
    m2 = """\
S He goes to school .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0

S She runs .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""
    counts = count_edits(["He goes to school .", ""], m2)
    assert (counts.tp, counts.fp, counts.fn) == (0, 1, 0)

    result = score_m2(["He goes to school .", ""], m2)
    assert result.precision == 0.0
    assert result.recall == 1.0


def test_multi_annotator_tie_prefers_more_correct_edits():
    source = " ".join(str(index) for index in range(14)) + " ."
    hypothesis = "X Y " + " ".join(str(index) for index in range(2, 14)) + " ."

    lines = [f"S {source}"]
    lines.append("A 0 1|||R:NOUN|||X|||REQUIRED|||-NONE-|||0")
    lines.append("A 2 3|||R:NOUN|||Z|||REQUIRED|||-NONE-|||0")
    lines.append("A 0 1|||R:NOUN|||X|||REQUIRED|||-NONE-|||1")
    lines.append("A 1 2|||R:NOUN|||Y|||REQUIRED|||-NONE-|||1")
    for index in range(2, 12):
        lines.append(
            f"A {index} {index + 1}|||R:NOUN|||W{index}|||REQUIRED|||-NONE-|||1"
        )
    m2 = "\n".join(lines) + "\n"

    counts = count_edits([hypothesis], m2)
    assert (counts.tp, counts.fp, counts.fn) == (2, 0, 10)


def test_gzip_gold_file(tmp_path: Path):
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
"""
    path = tmp_path / "gold.m2.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(m2)
    assert score_m2(["He goes to school ."], path).f_beta == 1.0


def test_parser_retains_annotator_and_category(tmp_path: Path):
    path = tmp_path / "gold.m2"
    path.write_text(
        "S A b .\n"
        "A 1 2|||R:NOUN|||B|||REQUIRED|||-NONE-|||0\n"
        "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||1\n",
        encoding="utf-8",
    )
    sources, edits = load_m2(path)
    assert sources == ["A b ."]
    assert set(edits[0]) == {0, 1}
    assert edits[0][0][0][4] == "R:NOUN"
    assert edits[0][1] == [(-1, -1, "", [""], "noop")]


def test_max_unchanged_words_controls_edit_bridging():
    m2 = """\
S a b c .
A 0 3|||R:NOUN|||A b C|||REQUIRED|||-NONE-|||0
"""
    strict = count_edits(["A b C ."], m2, max_unchanged_words=0)
    assert (strict.tp, strict.fp, strict.fn) == (0, 2, 1)

    default = count_edits(["A b C ."], m2, max_unchanged_words=2)
    assert (default.tp, default.fp, default.fn) == (1, 0, 0)


def test_beta_weights_recall():
    m2 = """\
S He go to a school yesterday .
A 1 2|||R:VERB:TENSE|||went|||REQUIRED|||-NONE-|||0
A 3 4|||U:DET||||||REQUIRED|||-NONE-|||0
"""
    result = score_m2(["He went to a school yesterday ."], m2, beta=2.0)
    assert result.beta == 2.0
    assert (result.precision, result.recall) == (1.0, 0.5)
    assert result.f_beta == pytest.approx(5 / 9)
