# gec-scorer

`gec-scorer` scores grammatical error correction output with the MaxMatch (M2)
scorer and with ERRANT, and reproduces the reference tools on the CoNLL-2014
and BEA-2019 development data.

The M2 scorer is a port of the NUS scorer. The ERRANT side uses the upstream
`errant` package for alignment, edit spans and the English rule merger, with a
small batched adapter and a custom comparison layer. `en_core_web_sm` is a
package dependency, so `python -m spacy download` is not needed.

## Install

Requires Python 3.10+.

Install with pip, or add it as a dependency:

```bash
pip install git+https://github.com/scianek/gec-scorer.git
uv add git+https://github.com/scianek/gec-scorer.git
```

From a local checkout, `uv sync` installs the package and dependencies together.

## Command line

Hypotheses are one tokenized sentence per line. Gold data is standard M2, plain
or gzip.

```bash
gec-scorer m2 hypotheses.txt gold.m2
gec-scorer errant hypotheses.txt gold.m2
```

The same commands are available as `python -m gec_scorer`. Both subcommands
print a table with TP, FP, FN, precision, recall and F-beta.

| Option | Applies to | Description |
| --- | --- | --- |
| `-b`, `--beta` | both | Recall weight for F-beta (default `0.5`). |
| `--json` | both | Print counts and metrics as JSON instead of a table. |
| `-m`, `--max-unchanged-words` | m2 | Unchanged tokens bridged when merging edits (default `2`). |
| `--ignore-whitespace-casing` | m2 | Ignore edits that only change whitespace or casing. |
| `--reextract-gold` | errant | Rebuild the reference edits from the gold target sentences with the local pipeline, as `errant_m2 -auto` does. |
| `--batch-size` | errant | Documents per spaCy batch (default `256`). |

## Python API

`score` selects the metric by keyword and returns the same result type for
both:

```python
from gec_scorer import score

result = score("hypotheses.txt", "gold.m2", metric="m2")
print(result.precision, result.recall, result.f_beta)

result = score("hypotheses.txt", "gold.m2", metric="errant")
```

Hypotheses and gold can be file paths, raw text or lists of strings. Hypothesis
lists are tokenized sentences, and gold lists are M2 lines. When the metric is
fixed, the direct functions skip the dispatch:

```python
from gec_scorer import score_errant, score_m2

m2 = """\
S He go to school .
A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0
"""

result = score_m2(["He goes to school ."], m2)
result = score_errant(["He goes to school ."], m2, reextract_gold=True)
```

`ScoreResult` exposes the metrics as attributes, as mapping keys and as a
dict, and unpacks into precision, recall and F-beta:

```python
print(result.precision, result.recall, result.f_beta, result.beta)
print(result["f_0.5"])
print(result.as_dict())

p, r, f = result
```

`count_edits` returns the raw counts behind a score:

```python
from gec_scorer import count_edits

counts = count_edits("hypotheses.txt", "gold.m2")
print(counts.tp, counts.fp, counts.fn)
```

The Python functions take the options from the command line table as keyword
arguments, and everything after the hypotheses and gold is keyword-only.

By default ERRANT compares against the M2 annotation as written.
`reextract_gold=True` rebuilds each annotator's target, extracts reference
edits with the same pipeline used for the hypotheses and compares those
instead. `reextract_gold_edits(sources, gold_edits)` does the same for
in-memory gold.

## Accuracy

The M2 counts match the NUS scorer at full float precision. M2 scoring builds
an edit lattice from two Levenshtein alignments, adds transitive arcs across up
to `max_unchanged_words` unchanged tokens and picks the edit sequence that
agrees best with the gold. When a sentence has several annotators, the set with
the best cumulative F-beta is used.

ERRANT extraction reproduces the reference hypothesis M2 on both corpora, and
the comparison stage mirrors `errant_compare`, including `UNK` handling and
annotator selection. ERRANT's word list and POS map are decoded as UTF-8
explicitly, so scoring does not depend on a UTF-8 process locale.

## Tests

```bash
uv run pytest
```

The unit tests need no data and write their fixtures to temporary directories.

## Credits and license

`gec-scorer` is GPL-3.0-or-later.

The M2 scorer is adapted from
[nusnlp/m2scorer](https://github.com/nusnlp/m2scorer), mainly
`scripts/levenshtein.py`. The ERRANT side depends on
[chrisjbryant/errant](https://github.com/chrisjbryant/errant), MIT licensed,
Copyright (c) 2023 Christopher Bryant and Mariano Felice. Its comparator is
adapted in `errant_compare.py`, while parsing, alignment, edit merging and
target reconstruction use the package directly. Each adapted module names its
upstream file in its docstring, and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) reproduces both notices,
including the MIT text.

For academic use, cite:
- Daniel Dahlmeier and Hwee Tou Ng. 2012. Better Evaluation for Grammatical
  Error Correction. NAACL-HLT 2012.
- Christopher Bryant, Mariano Felice and Ted Briscoe. 2017. Automatic
  Annotation and Evaluation of Error Types for Grammatical Error Correction.
  ACL 2017.
