"""Readers for M2 gold files and sentence-per-line system output.

`parse_m2` follows `load_annotation()` in the NUS M2 scorer's `scripts/m2scorer.py`
(GPL-3.0-or-later). Modified in 2026. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO, cast

# A gold edit is (start, end, original, corrections, error category).
GoldEdit = tuple[int, int, str, list[str], str]
GoldEdits = dict[int, list[GoldEdit]]


def smart_open(path: str | Path, mode: str = "r") -> TextIO:
    """Open a plain or gzip-compressed text file."""
    path = str(path)
    if path.endswith(".gz"):
        if "b" not in mode and "t" not in mode:
            mode += "t"
        return cast(TextIO, gzip.open(path, mode, encoding="utf-8"))
    return cast(TextIO, open(path, mode, encoding="utf-8"))


def read_text(path: str | Path) -> str:
    with smart_open(path, "r") as handle:
        return handle.read()


def paragraphs(text: str) -> Iterator[list[str]]:
    """Yield groups of lines separated by blank lines."""
    block: list[str] = []
    for line in text.splitlines():
        if line.strip() == "":
            if block:
                yield block
                block = []
        else:
            block.append(line)
    if block:
        yield block


def load_hypotheses(path: str | Path) -> list[str]:
    """Load one tokenized hypothesis sentence per line."""
    with smart_open(path, "r") as handle:
        return [line.strip() for line in handle]


def parse_m2(text: str) -> tuple[list[str], list[GoldEdits]]:
    """Parse M2 text into source sentences and per-sentence gold edits.

    Each block starts with one or more `S` lines and may contain `A` lines
    for any number of annotators. Token offsets are relative to the joined
    source tokens, as in the official scorer.
    """
    sources: list[str] = []
    gold_edits: list[GoldEdits] = []

    for block in paragraphs(text):
        sentences = [line[2:].strip() for line in block if line.startswith("S ")]
        if not sentences:
            raise ValueError(f"M2 block has no source sentence: {block[:2]!r}")

        tokens = " ".join(sentences).split()
        annotations: dict[int, list[GoldEdit]] = {}

        for line in block:
            if not line.startswith("A "):
                continue
            fields = line[2:].split("|||")
            if len(fields) < 6:
                raise ValueError(f"Malformed M2 annotation: {line!r}")

            start, end = (int(value) for value in fields[0].split()[:2])
            error_type = fields[1]
            if error_type == "noop":
                start = end = -1

            corrections = [
                value.strip() if value.strip() != "-NONE-" else ""
                for value in fields[2].split("||")
            ]
            annotator = int(fields[5])
            original = " ".join(tokens[start:end])
            annotations.setdefault(annotator, []).append(
                (start, end, original, corrections, error_type)
            )

        prev_offset = 0
        for index, sentence in enumerate(sentences):
            curr_offset = prev_offset + len(sentence.split())
            is_last = index == len(sentences) - 1
            sources.append(sentence)
            sentence_edits: GoldEdits = {}
            for annotator, edits in annotations.items():
                sentence_edits[annotator] = [
                    edit
                    for edit in _sentence_edits(
                        edits, prev_offset, curr_offset, len(tokens), is_last
                    )
                ]
            if not sentence_edits:
                sentence_edits[0] = []
            gold_edits.append(sentence_edits)
            prev_offset = curr_offset

    return sources, gold_edits


def _sentence_edits(
    edits: list[GoldEdit],
    prev_offset: int,
    curr_offset: int,
    total_tokens: int,
    is_last: bool,
) -> Iterator[GoldEdit]:
    """Keep the block edits that belong to one sentence, in its own offsets.

    Gold offsets are cumulative over a block. `noop` edits keep the
    placeholder span `-1 -1`, so a noop annotator still parses to a noop set
    rather than disappearing. A boundary insertion goes to the following
    sentence at offset 0, so it is not counted twice. The last sentence keeps
    one because no sentence follows it. An edit that starts in this sentence
    and ends in a later one raises ValueError, because dropping it would
    remove a gold edit from the score.
    """
    for start, end, original, corrections, category in edits:
        if category == "noop" or (start == -1 and end == -1):
            yield (-1, -1, "", corrections, category)
        elif start == end == curr_offset and not is_last:
            continue
        elif prev_offset <= start <= curr_offset and prev_offset <= end <= curr_offset:
            yield (
                start - prev_offset,
                end - prev_offset,
                original,
                corrections,
                category,
            )
        elif prev_offset <= start < curr_offset < end <= total_tokens:
            raise ValueError(
                f"Gold edit {start}-{end} spans more than one sentence: {original!r}"
            )


def load_m2(path: str | Path) -> tuple[list[str], list[GoldEdits]]:
    """Load an M2 file, compressed or not."""
    return parse_m2(read_text(path))
