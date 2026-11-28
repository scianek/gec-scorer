"""ERRANT parsing, alignment and re-extraction.

ERRANT's `Annotator` supplies the spaCy pipeline, alignment and rule merger.
This module adds batched parsing, the tuple format used by the scorer and gold
target reconstruction.

ERRANT is MIT licensed, Copyright (c) 2023 Christopher Bryant and Mariano
Felice. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import builtins
import contextlib
from collections.abc import Generator, Iterable, Sequence
from importlib import import_module

import errant
from errant.alignment import Alignment
from errant.annotator import Annotator
from errant.commands.m2_to_m2 import get_cor_and_edits
from spacy.tokens import Doc

from .io import GoldEdit, GoldEdits

BATCH_SIZE = 256

# errant_m2 -auto keeps the source text for these and emits detection edits.
_DETECTION_CATEGORIES = {"Um", "UNK"}

_annotator_cache: Annotator | None = None


@contextlib.contextmanager
def _utf8_open_default() -> Generator[None, None, None]:
    """Open text files as UTF-8 for the duration of the block."""
    opener = builtins.open

    def open_utf8(file, mode="r", *args, encoding=None, **kwargs):
        if encoding is None and "b" not in mode and len(args) < 2:
            encoding = "utf-8"
        if encoding is None:
            return opener(file, mode, *args, **kwargs)
        return opener(file, mode, *args, encoding=encoding, **kwargs)

    builtins.open = open_utf8
    try:
        yield
    finally:
        builtins.open = opener


def load_errant_classifier() -> None:
    """Import ERRANT's classifier while its resources are decoded as UTF-8.

    ERRANT 3.0.2 reads its word list and POS map with a bare `open()`, so
    an ASCII process locale aborts the import. Those files are read once,
    when the classifier module is first imported.
    """
    with _utf8_open_default():
        import_module("errant.en.classifier")


def _annotator() -> Annotator:
    """Load and cache ERRANT's English annotator."""
    global _annotator_cache
    if _annotator_cache is None:
        load_errant_classifier()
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


def reconstruct_target(source: str, edits: Sequence[GoldEdit]) -> str:
    """Return the target sentence that a sentence's gold edits describe.

    Edits are applied with ERRANT's `get_cor_and_edits`, so detection-only
    `UNK` and `Um` edits leave the source tokens in place. A `noop`
    annotation also leaves the source untouched.
    """
    applicable = [
        [start, end, category, corrections[0] if corrections else ""]
        for start, end, _, corrections, category in edits
        if category != "noop" and start != -1
    ]
    target, _ = get_cor_and_edits(source, applicable)
    return target


def _detection_edits(source: str, edits: Sequence[GoldEdit]) -> list[GoldEdit]:
    """Return the detection-only edits that re-extraction must preserve."""
    tokens = source.split()
    detection: list[GoldEdit] = []
    for start, end, _, corrections, category in edits:
        if category in _DETECTION_CATEGORIES and start != -1:
            # errant_m2 -auto reclassifies Um as UNK.
            detection.append(
                (start, end, " ".join(tokens[start:end]), corrections, "UNK")
            )
    return detection


def reextract_gold_edits(
    sources: Sequence[str],
    gold_edits: Sequence[GoldEdits],
    batch_size: int = BATCH_SIZE,
) -> list[GoldEdits]:
    """Rebuild every annotator's gold edits with ERRANT's pipeline."""
    if len(sources) != len(gold_edits):
        raise ValueError(
            f"Source and gold counts differ: {len(sources)}, {len(gold_edits)}"
        )

    source_docs = list(_parse_batch(sources, batch_size))

    origins: list[tuple[int, int]] = []
    target_texts: list[str] = []
    detections: list[list[GoldEdit]] = []
    for index, (source, edit_sets) in enumerate(zip(sources, gold_edits)):
        for annotator, edits in edit_sets.items():
            target_texts.append(reconstruct_target(source, edits))
            origins.append((index, annotator))
            detections.append(_detection_edits(source, edits))

    annotator = _annotator()
    target_docs = _parse_batch(target_texts, batch_size)

    updated: list[GoldEdits] = [{} for _ in sources]
    for (index, annotator_id), target_doc, detection in zip(
        origins, target_docs, detections
    ):
        edits = _extract(annotator.align(source_docs[index], target_doc))
        extracted: list[GoldEdit] = [
            # Extracted edits have no error category.
            (start, end, original, corrections, "NA")
            for start, end, original, corrections in edits
        ]
        combined = detection + extracted
        combined.sort(key=lambda edit: (edit[0], edit[1]))
        updated[index][annotator_id] = combined

    for edit_sets in updated:
        if not edit_sets:
            edit_sets[0] = []

    return updated
