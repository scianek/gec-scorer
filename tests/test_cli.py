import json
from pathlib import Path

import pytest

from gec_scorer.cli import main


def test_m2_cli_prints_table(simple_m2: Path, simple_hypotheses: Path, capsys):
    assert main(["m2", str(simple_hypotheses), str(simple_m2)]) == 0
    output = capsys.readouterr().out

    assert "M2 scoring" in output
    for label in ("TP", "FP", "FN", "Precision", "Recall", "F_0.5"):
        assert label in output
    assert "1.0000" in output


def test_errant_cli_prints_table(simple_m2: Path, simple_hypotheses: Path, capsys):
    assert main(["errant", str(simple_hypotheses), str(simple_m2)]) == 0
    output = capsys.readouterr().out
    assert "ERRANT scoring" in output
    assert "F_0.5" in output


def test_errant_cli_accepts_batch_size(
    simple_m2: Path, simple_hypotheses: Path, capsys
):
    argv = [
        "errant",
        str(simple_hypotheses),
        str(simple_m2),
        "--batch-size",
        "8",
        "--reextract-gold",
    ]
    assert main(argv) == 0
    assert "ERRANT scoring" in capsys.readouterr().out


def test_cli_json_output(simple_m2: Path, simple_hypotheses: Path, capsys):
    assert main(["m2", str(simple_hypotheses), str(simple_m2), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tp"] == 1
    assert payload["fp"] == 0
    assert payload["fn"] == 0
    assert payload["precision"] == 1.0
    assert payload["f_0.5"] == 1.0


def test_cli_custom_beta_label(simple_m2: Path, simple_hypotheses: Path, capsys):
    assert main(["m2", str(simple_hypotheses), str(simple_m2), "-b", "1.0"]) == 0
    assert "F_1.0" in capsys.readouterr().out


def test_cli_missing_hypotheses_file(simple_m2: Path, tmp_path: Path, capsys):
    missing = tmp_path / "missing.txt"
    assert main(["m2", str(missing), str(simple_m2)]) == 2
    assert "hypothesis file not found" in capsys.readouterr().err


def test_cli_sentence_mismatch(simple_m2: Path, tmp_path: Path, capsys):
    hypotheses = tmp_path / "two.txt"
    hypotheses.write_text("He goes to school .\nAnother one .\n", encoding="utf-8")
    assert main(["m2", str(hypotheses), str(simple_m2)]) == 1
    assert "Sentence count mismatch" in capsys.readouterr().err


def test_errant_cli_json_output(simple_m2: Path, simple_hypotheses: Path, capsys):
    assert main(["errant", str(simple_hypotheses), str(simple_m2), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tp"] == 1
    assert payload["f_0.5"] == 1.0


def test_cli_missing_gold_file(simple_hypotheses: Path, tmp_path: Path, capsys):
    missing = tmp_path / "missing.m2"
    assert main(["m2", str(simple_hypotheses), str(missing)]) == 2
    assert "gold M2 file not found" in capsys.readouterr().err


def test_cli_malformed_m2_returns_error(
    simple_hypotheses: Path, tmp_path: Path, capsys
):
    gold = tmp_path / "malformed.m2"
    gold.write_text("A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0\n", encoding="utf-8")
    assert main(["m2", str(simple_hypotheses), str(gold)]) == 1
    error = capsys.readouterr().err
    assert "error:" in error
    assert "no source sentence" in error


def test_cli_requires_a_subcommand():
    with pytest.raises(SystemExit):
        main([])


def test_cli_max_unchanged_words_flag(simple_m2: Path, simple_hypotheses: Path):
    assert main(["m2", str(simple_hypotheses), str(simple_m2), "-m", "0"]) == 0
