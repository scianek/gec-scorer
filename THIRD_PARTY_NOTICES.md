# Third-party notices

`gec-scorer` is distributed under GPL-3.0-or-later (see `LICENSE`). Parts of it
are adapted from two upstream projects and it depends on ERRANT at runtime.
Their notices are reproduced here, and each adapted module says so in its
docstring.

## NUS M2 scorer

- Source: <https://github.com/nusnlp/m2scorer>
- License: GNU General Public License, version 3 or later. Every script in
  `scripts/` carries the "either version 3 of the License, or (at your option)
  any later version" header. The repository's own `LICENSE.md` is the GPLv2
  text, so the per-file header is the grant relied on here.
- Adapted in:
  - `gec_scorer/m2.py`: port of `scripts/levenshtein.py`. The edit lattice,
    transitive arcs, edge weighting and edit-sequence search follow it function
    for function.
  - `gec_scorer/io.py`: `parse_m2` is a port of `load_annotation()` in
    `scripts/m2scorer.py`.
- Modified in 2026: rewritten for Python 3, typed, split into modules with a
  public API. The scoring rules and the resulting counts are unchanged.
- Citation requested by the authors:

  > Daniel Dahlmeier and Hwee Tou Ng. 2012. Better Evaluation for Grammatical
  > Error Correction. In Proceedings of NAACL-HLT 2012.

## ERRANT

- Source: <https://github.com/chrisjbryant/errant>
- License: MIT, reproduced below.
- Runtime dependency: `errant==3.0.2`. Its `Annotator`, alignment, edit and
  English merger code is imported rather than copied.
- Adapted in:
  - `gec_scorer/errant_compare.py`: the span comparison from
    `errant/commands/compare_m2.py`, extended to handle alternative
    corrections.
- Used through the dependency:
  - `gec_scorer/errant.py`: `Annotator.parse`, `align` and `merge`, plus
    `get_cor_and_edits` from `errant/commands/m2_to_m2.py` for gold target
    reconstruction.
  - Batched parsing is a local adapter around `nlp.pipe`.
- Modified in 2026: the comparator was rewritten as Python functions rather
  than a CLI loop.

```
MIT License

Copyright (c) 2023 Christopher Bryant, Mariano Felice

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
