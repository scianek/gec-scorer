from pathlib import Path

import pytest

SIMPLE_M2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
"""

SIMPLE_HYPOTHESIS = "He goes to school ."


@pytest.fixture
def simple_m2(tmp_path: Path) -> Path:
    path = tmp_path / "gold.m2"
    path.write_text(SIMPLE_M2, encoding="utf-8")
    return path


@pytest.fixture
def simple_hypotheses(tmp_path: Path) -> Path:
    path = tmp_path / "hypotheses.txt"
    path.write_text(SIMPLE_HYPOTHESIS + "\n", encoding="utf-8")
    return path


DATA_DIR = Path(__file__).resolve().parents[1]

CONLL_GOLD = DATA_DIR / "official-2014.combined.m2"
CONLL_HYPOTHESES = DATA_DIR / "corrections-conll.txt"
BEA_GOLD = DATA_DIR / "ABCN.dev.gold.bea19.m2"
BEA_HYPOTHESES = DATA_DIR / "corrections-bea.txt"

CORPUS_FILES = (CONLL_GOLD, CONLL_HYPOTHESES, BEA_GOLD, BEA_HYPOTHESES)

requires_corpora = pytest.mark.skipif(
    not all(path.is_file() for path in CORPUS_FILES),
    reason=(
        "shared-task corpora are not distributed. Place them in the "
        "repository root to run the parity tests"
    ),
)
