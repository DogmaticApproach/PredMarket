"""
scripts/run_parser.py
──────────────────────
CLI entry point for the Phase 1 transcript parser.

Usage
─────
From the project root:

    python scripts/run_parser.py

Override paths or settings:

    python scripts/run_parser.py \\
        --transcripts data/transcripts \\
        --words data/tracked_words/tracked_words.csv \\
        --output data/output \\
        --context 150 \\
        --no-plural \\
        --possessive

All defaults are loaded from config/settings.yaml; CLI flags override them.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

# ── Make sure the project root is on sys.path when running directly ──────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from predmarket.parser.runner import run_parser


def _load_settings(config_path: Path) -> dict:
    if config_path.exists():
        with config_path.open() as fh:
            return yaml.safe_load(fh) or {}
    return {}


def main() -> None:
    settings = _load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    parser_cfg = settings.get("parser", {})
    paths_cfg = settings.get("paths", {})

    ap = argparse.ArgumentParser(
        description="PredMarket Phase 1 – transcript parser",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--transcripts",
        default=paths_cfg.get("transcripts_dir", "data/transcripts"),
        help="Directory containing .txt transcript files.",
    )
    ap.add_argument(
        "--words",
        default=paths_cfg.get("tracked_words_file", "data/tracked_words/tracked_words.csv"),
        help="Path to tracked_words.csv.",
    )
    ap.add_argument(
        "--output",
        default=paths_cfg.get("output_dir", "data/output"),
        help="Directory where output CSVs are written.",
    )
    ap.add_argument(
        "--context",
        type=int,
        default=parser_cfg.get("context_chars", 120),
        help="Characters of context window on each side of a match.",
    )
    ap.add_argument(
        "--no-plural",
        action="store_true",
        default=not parser_cfg.get("default_match_plural", True),
        help="Disable plural matching globally.",
    )
    ap.add_argument(
        "--possessive",
        action="store_true",
        default=parser_cfg.get("default_match_possessive", False),
        help="Enable possessive matching globally.",
    )
    ap.add_argument(
        "--encoding",
        default=parser_cfg.get("file_encoding", "utf-8"),
        help="File encoding for transcript .txt files.",
    )
    ap.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show DEBUG-level log output.",
    )

    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    transcripts_dir = PROJECT_ROOT / args.transcripts
    tracked_words_file = PROJECT_ROOT / args.words
    output_dir = PROJECT_ROOT / args.output

    print(f"\n{'─'*60}")
    print("  PredMarket – Phase 1 Transcript Parser")
    print(f"{'─'*60}")
    print(f"  Transcripts  : {transcripts_dir}")
    print(f"  Tracked words: {tracked_words_file}")
    print(f"  Output dir   : {output_dir}")
    print(f"  Context chars: {args.context}")
    print(f"  Match plural : {not args.no_plural}")
    print(f"  Match possess: {args.possessive}")
    print(f"{'─'*60}\n")

    t0 = time.perf_counter()

    results = run_parser(
        transcripts_dir=transcripts_dir,
        tracked_words_file=tracked_words_file,
        output_dir=output_dir,
        context_chars=args.context,
        default_match_plural=not args.no_plural,
        default_match_possessive=args.possessive,
        file_encoding=args.encoding,
    )

    elapsed = time.perf_counter() - t0

    total_matches = sum(len(v) for v in results.values())
    print(f"\n{'─'*60}")
    print(f"  Transcripts parsed : {len(results)}")
    print(f"  Total match rows   : {total_matches}")
    print(f"  Elapsed            : {elapsed:.2f}s")
    print(f"  Output written to  : {output_dir}")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()
