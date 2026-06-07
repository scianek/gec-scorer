"""ERRANT parsing, alignment and edit extraction.

ERRANT's `Annotator` supplies the spaCy pipeline, alignment and rule merger.
This module adds batched parsing and the tuple format used by the scorer.

ERRANT is MIT licensed, Copyright (c) 2023 Christopher Bryant and Mariano
Felice. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import errant
from errant.alignment import Alignment
from errant.annotator import Annotator
from spacy.tokens import Doc

BATCH_SIZE = 256

_annotator_cache: Annotator | None = None


def _annotator() -> Annotator:
    """Load and cache ERRANT's English annotator."""
    global _annotator_cache
    if _annotator_cache is None:
        _annotator_cache = errant.load("en")
    return _annotator_cache


def _parse_batch(texts: Sequence[str], batch_size: int) -> Iterable[Doc]:
    annotator = _annotator()
    assert annotator.nlp is not None
    docs = (Doc(annotator.nlp.vocab, text.split()) for text in texts)
    return annotator.nlp.pipe(docs, batch_size=batch_size)


def _extract(alignment: Alignment) -> list[tuple[int, int, str, list[str]]]:
    """Filter and return the edits of one alignment."""
    edits: list[tuple[int, int, str, list[str]]] = []
    for edit in _annotator().merge(alignment):
        if edit.o_start == edit.o_end and not edit.c_str:
            continue
        edits.append((edit.o_start, edit.o_end, edit.o_str, [edit.c_str]))
    return edits


def extract_edits(
    source: str, hypothesis: str
) -> list[tuple[int, int, str, list[str]]]:
    """Align a source/hypothesis pair and merge edits with ERRANT's rules."""
    annotator = _annotator()
    return _extract(
        annotator.align(annotator.parse(source), annotator.parse(hypothesis))
    )


def extract_edits_batch(
    pairs: Iterable[tuple[str, str]],
    batch_size: int = BATCH_SIZE,
) -> list[list[tuple[int, int, str, list[str]]]]:
    """Extract edits for many pairs with batched spaCy parsing."""
    pairs = list(pairs)
    if not pairs:
        return []

    annotator = _annotator()
    source_docs = _parse_batch([source for source, _ in pairs], batch_size)
    hypothesis_docs = _parse_batch([hypothesis for _, hypothesis in pairs], batch_size)
    return [
        _extract(annotator.align(source_doc, hypothesis_doc))
        for source_doc, hypothesis_doc in zip(source_docs, hypothesis_docs)
    ]
