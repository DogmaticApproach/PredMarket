"""
predmarket/parser/runner.py
────────────────────────────
Orchestrates the full parse pipeline for one or more transcript files.

Flow
────
1. Load tracked_words.csv  → list[TrackedWord]
2. Compile regex patterns   → list[_WordPattern]
3. For each .txt file in the transcripts directory:
   a. Read and clean text   → (cleaned_flat, turns)
   b. Find all matches      → list[MatchOccurrence]
   c. Build word summaries  → list[WordSummary]
   d. Save results to CSV   → data/output/<stem>_matches.csv
                                data/output/<stem>_summary.csv
4. Optionally write a combined all-transcripts summary.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from predmarket.schemas import MatchOccurrence, TrackedWord, WordSummary
from predmarket.parser.cleaner import clean_transcript
from predmarket.parser.matcher import build_word_patterns, find_matches

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Load tracked words
# ─────────────────────────────────────────────────────────────

def load_tracked_words(csv_path: Path) -> list[TrackedWord]:
    """
    Read tracked_words.csv and parse each row into a TrackedWord object.

    Expected columns (order doesn't matter):
        word, word_type, match_plural, match_possessive, synonyms

    Only *word* is required; all others have defaults.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"tracked_words file not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str).fillna("")

    if "word" not in df.columns:
        raise ValueError(f"tracked_words.csv must have a 'word' column. Got: {list(df.columns)}")

    words: list[TrackedWord] = []
    for _, row in df.iterrows():
        raw = row.to_dict()

        # Coerce boolean columns – accept "true"/"false"/"1"/"0"/""
        match_plural = _parse_optional_bool(raw.get("match_plural", ""))
        match_possessive = _parse_optional_bool(raw.get("match_possessive", ""))

        words.append(
            TrackedWord(
                word=raw["word"].strip(),
                word_type=raw.get("word_type", "medium").strip() or "medium",
                match_plural=match_plural,
                match_possessive=match_possessive,
                synonyms=raw.get("synonyms", ""),
            )
        )

    logger.info("Loaded %d tracked words from %s", len(words), csv_path)
    return words


# ─────────────────────────────────────────────────────────────
# Build word summaries from match list
# ─────────────────────────────────────────────────────────────

def build_summaries(matches: list[MatchOccurrence]) -> list[WordSummary]:
    """Roll up match occurrences into per-(transcript, word) summary rows."""
    # Group by (transcript_file, word)
    groups: dict[tuple[str, str], list[MatchOccurrence]] = {}
    for m in matches:
        key = (m.transcript_file, m.word)
        groups.setdefault(key, []).append(m)

    summaries: list[WordSummary] = []
    for (transcript_file, word), occ_list in sorted(groups.items()):
        summaries.append(
            WordSummary(
                transcript_file=transcript_file,
                word=word,
                total_occurrences=len(occ_list),
                unique_speakers=sorted({o.speaker for o in occ_list}),
                variant_occurrences=sum(1 for o in occ_list if o.is_variant),
            )
        )
    return summaries


# ─────────────────────────────────────────────────────────────
# Save helpers
# ─────────────────────────────────────────────────────────────

def save_matches_csv(matches: list[MatchOccurrence], out_path: Path) -> None:
    """Write match occurrences to CSV."""
    if not matches:
        logger.warning("No matches found; writing empty file: %s", out_path)

    rows = [m.model_dump() for m in matches]
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d match rows → %s", len(rows), out_path)


def save_summaries_csv(summaries: list[WordSummary], out_path: Path) -> None:
    """Write summary rows to CSV, exploding the list field into a string."""
    rows = []
    for s in summaries:
        row = s.model_dump()
        row["unique_speakers"] = "; ".join(s.unique_speakers)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d summary rows → %s", len(rows), out_path)


# ─────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────

def run_parser(
    transcripts_dir: Path,
    tracked_words_file: Path,
    output_dir: Path,
    context_chars: int = 120,
    default_match_plural: bool = True,
    default_match_possessive: bool = False,
    file_encoding: str = "utf-8",
) -> dict[str, list[MatchOccurrence]]:
    """
    Parse all .txt files in *transcripts_dir* against the tracked words list.

    Parameters
    ----------
    transcripts_dir : Path
    tracked_words_file : Path
    output_dir : Path
    context_chars : int
        Characters of context window (each side) around each match.
    default_match_plural : bool
        Global fallback for words without an explicit match_plural setting.
    default_match_possessive : bool
        Global fallback for words without an explicit match_possessive setting.
    file_encoding : str
        Encoding used when reading .txt files.

    Returns
    -------
    dict mapping transcript stem → list of MatchOccurrence (for programmatic use)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    tracked_words = load_tracked_words(tracked_words_file)
    word_patterns = build_word_patterns(tracked_words, default_match_plural, default_match_possessive)

    transcript_files = sorted(transcripts_dir.glob("*.txt"))
    if not transcript_files:
        logger.warning("No .txt files found in %s", transcripts_dir)
        return {}

    all_matches: list[MatchOccurrence] = []
    results: dict[str, list[MatchOccurrence]] = {}

    for txt_path in transcript_files:
        stem = txt_path.stem
        logger.info("Processing: %s", txt_path.name)

        try:
            raw_text = txt_path.read_text(encoding=file_encoding, errors="replace")
        except Exception as exc:
            logger.error("Could not read %s: %s", txt_path, exc)
            continue

        cleaned_text, turns = clean_transcript(raw_text)

        matches = find_matches(
            transcript_file=txt_path.name,
            cleaned_text=cleaned_text,
            turns=turns,
            word_patterns=word_patterns,
            context_chars=context_chars,
        )

        summaries = build_summaries(matches)

        save_matches_csv(matches, output_dir / f"{stem}_matches.csv")
        save_summaries_csv(summaries, output_dir / f"{stem}_summary.csv")

        results[stem] = matches
        all_matches.extend(matches)

    # Combined summary across all transcripts
    if all_matches:
        combined_summaries = build_summaries(all_matches)
        save_summaries_csv(combined_summaries, output_dir / "_all_transcripts_summary.csv")
        logger.info(
            "Done. Total matches across all transcripts: %d", len(all_matches)
        )

    return results


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _parse_optional_bool(value: str) -> Optional[bool]:
    """Convert a string cell to bool or None."""
    v = value.strip().lower()
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no"):
        return False
    return None  # blank → inherit config default
