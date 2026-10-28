"""Command line interface for gec-scorer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import count_edits
from .errant import BATCH_SIZE
from .result import result_from_counts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gec-scorer",
        description="Score grammatical error correction output.",
    )
    subparsers = parser.add_subparsers(dest="metric", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "hypotheses",
            type=Path,
            help="System output, one tokenized sentence per line.",
        )
        subparser.add_argument(
            "gold_m2",
            type=Path,
            help="Gold M2 file (.m2 or .m2.gz).",
        )
        subparser.add_argument(
            "-b",
            "--beta",
            type=float,
            default=0.5,
            help="Beta for the F-measure (default: 0.5).",
        )
        subparser.add_argument(
            "--json",
            action="store_true",
            help="Print counts and metrics as JSON.",
        )

    m2_parser = subparsers.add_parser("m2", help="MaxMatch (M2) evaluation.")
    add_common(m2_parser)
    m2_parser.add_argument(
        "-m",
        "--max-unchanged-words",
        type=int,
        default=2,
        help="Maximum unchanged words bridged when merging edits (default: 2).",
    )
    m2_parser.add_argument(
        "--ignore-whitespace-casing",
        action="store_true",
        help="Ignore edits that only change whitespace or casing.",
    )

    errant_parser = subparsers.add_parser("errant", help="ERRANT evaluation.")
    add_common(errant_parser)
    errant_parser.add_argument(
        "--reextract-gold",
        action="store_true",
        help=(
            "Re-extract gold reference edits with the local spaCy/ERRANT "
            "pipeline, harmonizing parser boundaries with the hypothesis."
        ),
    )
    errant_parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Documents per spaCy batch (default: {BATCH_SIZE}).",
    )

    return parser


def _print_table(
    metric: str, counts, precision: float, recall: float, f_score: float, beta: float
) -> None:
    rows = [
        ("TP", str(counts.tp)),
        ("FP", str(counts.fp)),
        ("FN", str(counts.fn)),
        ("Precision", f"{precision:.4f}"),
        ("Recall", f"{recall:.4f}"),
        (f"F_{beta}", f"{f_score:.4f}"),
    ]
    label_width = max(len(label) for label, _ in rows)
    value_width = max(len(value) for _, value in rows)
    border = f"+-{'-' * label_width}-+-{'-' * value_width}-+"

    print(f"{metric} scoring")
    print(border)
    print(f"| {'Metric'.ljust(label_width)} | {'Value'.rjust(value_width)} |")
    print(border)
    for label, value in rows:
        print(f"| {label.ljust(label_width)} | {value.rjust(value_width)} |")
    print(border)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if not args.hypotheses.is_file():
        print(f"error: hypothesis file not found: {args.hypotheses}", file=sys.stderr)
        return 2
    if not args.gold_m2.is_file():
        print(f"error: gold M2 file not found: {args.gold_m2}", file=sys.stderr)
        return 2

    options = {}
    if args.metric == "m2":
        options["max_unchanged_words"] = args.max_unchanged_words
        options["ignore_whitespace_casing"] = args.ignore_whitespace_casing
    else:
        options["batch_size"] = args.batch_size
        options["reextract_gold"] = args.reextract_gold

    try:
        counts = count_edits(
            args.hypotheses,
            args.gold_m2,
            metric=args.metric,
            beta=args.beta,
            **options,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    result = result_from_counts(counts, args.beta)

    if args.json:
        payload = {
            "tp": counts.tp,
            "fp": counts.fp,
            "fn": counts.fn,
            **result.as_dict(),
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_table(
            args.metric.upper(),
            counts,
            result.precision,
            result.recall,
            result.f_beta,
            args.beta,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
