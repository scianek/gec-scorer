import os
import subprocess
import sys
from pathlib import Path

import pytest

from gec_scorer import count_edits, reextract_gold_edits, score, score_errant
from gec_scorer.cli import main
from gec_scorer.errant import (
    extract_edits,
    extract_edits_batch,
    reconstruct_target,
)
from gec_scorer.errant_compare import compare_edits, compute_f_score, process_edits
from gec_scorer.io import parse_m2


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


def test_target_reconstruction_applies_all_edits():
    source = "He go to school ."
    edits = [
        (0, 0, "", ["Then"], "M:ADV"),
        (1, 2, "go", ["goes"], "R:VERB"),
        (3, 4, "school", [""], "U:NOUN"),
    ]
    assert reconstruct_target(source, edits) == "Then He goes to ."


def test_target_reconstruction_handles_multi_token_edits():
    source = "The cat sat ."
    edits = [
        (2, 2, "", ["quietly on the mat"], "M:ADV"),
        (3, 4, ".", ["!"], "R:PUNCT"),
    ]
    assert reconstruct_target(source, edits) == "The cat quietly on the mat sat !"


def test_target_reconstruction_preserves_same_offset_insertion_order():
    source = "a b ."
    edits = [
        (1, 1, "", ["X"], "M:ADV"),
        (1, 1, "", ["Y"], "M:ADV"),
    ]
    assert reconstruct_target(source, edits) == "a X Y b ."


def test_target_reconstruction_ignores_detection_only_edits():
    source = "He go to school ."
    assert reconstruct_target(source, [(1, 2, "go", ["goes"], "UNK")]) == source
    assert reconstruct_target(source, [(1, 2, "go", ["went"], "Um")]) == source


def test_target_reconstruction_keeps_noop_and_empty_annotations():
    source = "He goes to school ."
    assert reconstruct_target(source, [(-1, -1, "", [""], "noop")]) == source
    assert reconstruct_target(source, []) == source


def test_reextract_gold_edits_harmonises_reference_spans():
    m2 = """\
S He go to school .
A 1 3|||R:VERB|||goes to|||REQUIRED|||-NONE-|||0
"""
    sources, gold_edits = parse_m2(m2)
    updated = reextract_gold_edits(sources, gold_edits)

    assert updated == [{0: [(1, 2, "go", ["goes"], "NA")]}]
    assert list(process_edits(updated[0][0])) == [(1, 2, "goes")]

    assert score_errant("He goes to school .", m2).f_beta < 1.0
    assert score_errant("He goes to school .", m2, reextract_gold=True).f_beta == 1.0


def test_reextract_gold_preserves_detection_only_edits():
    m2 = """\
S He go to school .
A 1 2|||UNK|||goes|||REQUIRED|||-NONE-|||0

S He has a apple .
A 3 4|||Um|||an|||REQUIRED|||-NONE-|||0
"""
    sources, edit_sets = parse_m2(m2)
    updated = reextract_gold_edits(sources, edit_sets)

    assert updated == [
        {0: [(1, 2, "go", ["goes"], "UNK")]},
        {0: [(3, 4, "apple", ["an"], "UNK")]},
    ]
    counts = count_edits(
        ["He go to school .", "He has a apple ."],
        m2,
        metric="errant",
        reextract_gold=True,
    )
    assert (counts.tp, counts.fp, counts.fn) == (0, 0, 0)


def test_reextract_gold_edits_keeps_annotators_and_batches():
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||1

S She have a cat .
A 1 2|||R:VERB|||has|||REQUIRED|||-NONE-|||0
"""
    sources, gold_edits = parse_m2(m2)
    updated = reextract_gold_edits(sources, gold_edits, batch_size=1)

    assert len(updated) == 2
    assert set(updated[0]) == {0, 1}
    assert updated[0][0] == [(1, 2, "go", ["goes"], "NA")]
    assert updated[0][1] == []
    assert updated[1] == {0: [(1, 2, "have", ["has"], "NA")]}


def test_reextract_gold_edits_pairs_multiple_annotators_with_their_sources():
    m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
A 1 2|||R:VERB|||went|||REQUIRED|||-NONE-|||1

S She have a cat .
A 1 2|||R:VERB|||has|||REQUIRED|||-NONE-|||0
A 1 2|||R:VERB|||had|||REQUIRED|||-NONE-|||1
"""
    sources, gold_edits = parse_m2(m2)
    updated = reextract_gold_edits(sources, gold_edits, batch_size=2)

    assert updated == [
        {0: [(1, 2, "go", ["goes"], "NA")], 1: [(1, 2, "go", ["went"], "NA")]},
        {
            0: [(1, 2, "have", ["has"], "NA")],
            1: [(1, 2, "have", ["had"], "NA")],
        },
    ]


def test_reextract_gold_edits_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="Source and gold counts differ"):
        reextract_gold_edits(["He goes ."], [])


def test_score_and_count_edits_forward_reextract_gold():
    m2 = """\
S He go to school .
A 1 3|||R:VERB|||goes to|||REQUIRED|||-NONE-|||0
"""
    result = score("He goes to school .\n", m2, metric="errant", reextract_gold=True)
    assert result.f_beta == 1.0

    counts = count_edits(
        "He goes to school .\n", m2, metric="errant", reextract_gold=True
    )
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)


def test_cli_reextract_gold_flag(simple_m2: Path, simple_hypotheses: Path, capsys):
    argv = ["errant", str(simple_hypotheses), str(simple_m2), "--reextract-gold"]
    assert main(argv) == 0
    output = capsys.readouterr().out
    assert "ERRANT scoring" in output
    assert "1.0000" in output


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


def _run_with_c_locale(code: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONIOENCODING": "utf-8",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


M2_ONE_EDIT = "S He go to school .\nA 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0\n"


def test_errant_loads_under_a_c_locale():
    completed = _run_with_c_locale(
        "from gec_scorer import score_errant\n"
        f"m2 = {M2_ONE_EDIT!r}\n"
        "assert score_errant(['He goes to school .'], m2).f_beta == 1.0\n"
    )
    assert completed.returncode == 0, completed.stderr


def test_errant_loads_without_a_utf8_locale_to_switch_to():
    completed = _run_with_c_locale(
        "import locale\n"
        "def no_utf8(*args, **kwargs):\n"
        "    raise locale.Error('no UTF-8 locale installed')\n"
        "locale.setlocale = no_utf8\n"
        "from gec_scorer import score_errant\n"
        f"m2 = {M2_ONE_EDIT!r}\n"
        "assert score_errant(['He goes to school .'], m2).f_beta == 1.0\n"
    )
    assert completed.returncode == 0, completed.stderr


def test_utf8_open_default_preserves_explicit_encoding(tmp_path):
    from gec_scorer.errant import _utf8_open_default

    path = tmp_path / "latin1.txt"
    path.write_bytes("café".encode("latin-1"))

    with _utf8_open_default():
        with open(path, "r", -1, "latin-1") as handle:
            assert handle.read() == "café"
        with open(path, encoding="latin-1") as handle:
            assert handle.read() == "café"
