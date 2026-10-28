from pathlib import Path
from typing import Any, cast

import pytest

from gec_scorer import ScoreResult, count_edits, score, score_errant, score_m2
from gec_scorer.api import resolve_hypotheses, resolve_m2
from gec_scorer.result import Counts, f_beta


def test_score_result_access_patterns():
    result = ScoreResult(precision=0.75, recall=0.5, f_beta=0.7, beta=0.5)
    assert result["precision"] == 0.75
    assert result["recall"] == 0.5
    assert result["f_0.5"] == 0.7
    assert result["f_beta"] == 0.7
    assert result["f1"] == 0.7

    precision, recall, f_score = result
    assert (precision, recall, f_score) == (0.75, 0.5, 0.7)

    assert result.as_dict() == {
        "precision": 0.75,
        "recall": 0.5,
        "f_0.5": 0.7,
    }
    assert "f_0.5=0.7000" in repr(result)


def test_score_result_supports_f_score_aliases():
    result = ScoreResult(precision=0.75, recall=0.5, f_beta=0.7, beta=0.5)
    for key in ("f_0.5", "f0.5", "f_score", "f_beta", "f1"):
        assert result[key] == 0.7

    beta_one = ScoreResult(precision=0.75, recall=0.5, f_beta=0.7, beta=1.0)
    for key in ("f_1.0", "f1.0", "f_score", "f1"):
        assert beta_one[key] == 0.7


def test_score_result_unknown_key():
    result = ScoreResult(precision=1.0, recall=1.0, f_beta=1.0, beta=1.0)
    with pytest.raises(KeyError):
        _ = result["accuracy"]


def test_dispatcher_selects_m2(simple_m2: Path, simple_hypotheses: Path):
    result = score(simple_hypotheses, simple_m2, metric="m2")
    assert result.f_beta == 1.0


def test_score_requires_keyword_metric(simple_m2: Path, simple_hypotheses: Path):
    dispatcher = cast(Any, score)
    with pytest.raises(TypeError, match="metric"):
        dispatcher(simple_hypotheses, simple_m2)
    with pytest.raises(TypeError, match="positional"):
        dispatcher(simple_hypotheses, simple_m2, "m2")


def test_specialized_scorers_require_keyword_options(
    simple_m2: Path, simple_hypotheses: Path
):
    for scorer in (cast(Any, score_m2), cast(Any, score_errant)):
        with pytest.raises(TypeError, match="positional"):
            scorer(simple_hypotheses, simple_m2, 0.5)


def test_count_edits_requires_keyword_options(simple_m2: Path, simple_hypotheses: Path):
    counter = cast(Any, count_edits)
    with pytest.raises(TypeError, match="positional"):
        counter(simple_hypotheses, simple_m2, "m2")


def test_dispatcher_selects_errant(simple_m2: Path, simple_hypotheses: Path):
    assert score(simple_hypotheses, simple_m2, metric="errant").f_beta == 1.0
    assert score_errant(simple_hypotheses, simple_m2).f_beta == 1.0


def test_dispatcher_rejects_unknown_metric(simple_m2: Path, simple_hypotheses: Path):
    with pytest.raises(ValueError, match="Unknown metric"):
        score(simple_hypotheses, simple_m2, metric="bleu")


def test_m2_accepts_iterable_of_lines():
    m2 = [
        "S He go to school .",
        "A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0",
    ]
    sources, edits = resolve_m2(m2)
    assert sources == ["He go to school ."]
    assert edits[0][0][0][3] == ["goes"]


def test_m2_accepts_list_of_blocks():
    blocks = [
        "S He go to school .\nA 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0",
        "S She have a cat .\nA 1 2|||R:VERB|||has|||REQUIRED|||-NONE-|||0",
    ]
    sources, edits = resolve_m2(blocks)
    assert sources == ["He go to school .", "She have a cat ."]
    assert edits[1][0][0][3] == ["has"]

    result = score_m2(["He goes to school .", "She has a cat ."], blocks)
    assert result.f_beta == 1.0


def test_m2_accepts_generator_of_sentences_for_hypotheses(simple_m2: Path):
    result = score_m2((line for line in ["He goes to school ."]), simple_m2)
    assert result.f_beta == 1.0


def test_score_filters_m2_only_kwargs_for_errant(
    simple_m2: Path, simple_hypotheses: Path
):
    result = score(
        simple_hypotheses,
        simple_m2,
        metric="errant",
        max_unchanged_words=0,
        ignore_whitespace_casing=True,
    )
    assert result.f_beta == 1.0

    assert (
        score(simple_hypotheses, simple_m2, metric="m2", max_unchanged_words=0).f_beta
        == 1.0
    )


def test_count_edits_filters_m2_only_kwargs_for_errant(
    simple_m2: Path, simple_hypotheses: Path
):
    counts = count_edits(
        simple_hypotheses,
        simple_m2,
        metric="errant",
        max_unchanged_words=2,
        ignore_whitespace_casing=True,
    )
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)

    m2_counts = count_edits(
        simple_hypotheses, simple_m2, metric="m2", max_unchanged_words=0
    )
    assert (m2_counts.tp, m2_counts.fp, m2_counts.fn) == (1, 0, 0)


def test_score_forwards_errant_options(simple_m2: Path, simple_hypotheses: Path):
    assert (
        score(simple_hypotheses, simple_m2, metric="errant", batch_size=1).f_beta == 1.0
    )


def test_hypothesis_inputs_are_equivalent(simple_m2: Path, simple_hypotheses: Path):
    expected = ["He goes to school ."]
    assert resolve_hypotheses(simple_hypotheses) == expected
    assert resolve_hypotheses("He goes to school .\n") == expected
    assert resolve_hypotheses(["He goes to school ."]) == expected

    for hypotheses in (simple_hypotheses, "He goes to school .\n", expected):
        assert score_m2(hypotheses, simple_m2).f_beta == 1.0


def test_blank_hypothesis_lines_are_preserved(tmp_path: Path):
    text = "He goes to school .\n\nShe runs .\n"
    expected = ["He goes to school .", "", "She runs ."]

    path = tmp_path / "hypotheses.txt"
    path.write_text(text, encoding="utf-8")

    assert resolve_hypotheses(text) == expected
    assert resolve_hypotheses(path) == expected
    assert resolve_hypotheses("He goes to school .\n\n") == [
        "He goes to school .",
        "",
    ]


def test_blank_prediction_keeps_sentence_alignment():
    m2 = """\
S He goes to school .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0

S She runs .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""
    result = score_m2("He goes to school .\n\n", m2)
    assert result.precision == 0.0
    assert result.recall == 1.0

    counts = count_edits("He goes to school .\n\n", m2)
    assert (counts.tp, counts.fp, counts.fn) == (0, 1, 0)


def test_beta_is_stored_and_used(simple_m2: Path, simple_hypotheses: Path):
    result = score_m2(simple_hypotheses, simple_m2, beta=1.0)
    assert result.beta == 1.0
    assert result.as_dict()["f_1.0"] == 1.0


def test_bytes_inputs_are_rejected():
    with pytest.raises(TypeError, match="not bytes"):
        resolve_hypotheses(cast(Any, b"He goes to school ."))
    with pytest.raises(TypeError, match="not bytes"):
        resolve_m2(cast(Any, b"S He goes to school ."))


def test_missing_m2_path_raises_file_not_found():
    with pytest.raises(FileNotFoundError, match="Gold M2 file not found"):
        resolve_m2("does-not-exist.m2")


def test_count_edits_rejects_unknown_metric(simple_m2: Path, simple_hypotheses: Path):
    with pytest.raises(ValueError, match="Unknown metric"):
        count_edits(simple_hypotheses, simple_m2, metric="bleu")


def test_count_edits_rejects_unknown_metric_before_loading(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown metric"):
        count_edits([], tmp_path / "missing.m2", metric="bleu")


def test_reextract_gold_is_ignored_by_m2(simple_m2: Path, simple_hypotheses: Path):
    result = score(simple_hypotheses, simple_m2, metric="m2", reextract_gold=True)
    assert result.f_beta == 1.0


def test_score_result_aliases_follow_the_stored_beta():
    result = ScoreResult(precision=0.5, recall=0.4, f_beta=0.44, beta=2.0)
    assert result["f_2.0"] == 0.44
    assert result["f2.0"] == 0.44
    assert result.as_dict()["f_2.0"] == 0.44


def test_counts_totals_and_zero_f_beta():
    counts = Counts(tp=2, fp=3, fn=4)
    assert counts.proposed == 5
    assert counts.gold == 6
    assert f_beta(0.0, 0.0, 0.5) == 0.0


def test_missing_hypothesis_file_string_raises(simple_m2: Path):
    with pytest.raises(FileNotFoundError, match="Hypothesis file not found"):
        resolve_hypotheses("does-not-exist.txt")

    with pytest.raises(FileNotFoundError, match="Hypothesis file not found"):
        score_m2("does-not-exist.txt", simple_m2)


def test_unknown_options_are_rejected(simple_m2: Path, simple_hypotheses: Path):
    with pytest.raises(TypeError, match="betta"):
        score(simple_hypotheses, simple_m2, metric="m2", betta=1.0)

    with pytest.raises(TypeError, match="betta"):
        count_edits(simple_hypotheses, simple_m2, betta=1.0)
