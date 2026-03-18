"""
predmarket/schemas.py
─────────────────────
Pydantic models for all shared data structures.

Keeping schemas in one place means:
- every module imports from here, never from each other's internals,
- changes to a field are visible to all consumers at once.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────
# Tracked-word config (one row from tracked_words.csv)
# ─────────────────────────────────────────────────────────────

class TrackedWord(BaseModel):
    """A word or phrase we want to hunt for in transcripts."""

    word: str = Field(..., description="Exact word or phrase to search for.")
    word_type: str = Field(
        default="medium",
        description="broad | medium | niche – affects Phase 3 specificity penalty.",
    )
    match_plural: Optional[bool] = Field(
        default=None,
        description=(
            "If True, also match the word + 's' (e.g. tariff → tariffs). "
            "None means inherit from config default."
        ),
    )
    match_possessive: Optional[bool] = Field(
        default=None,
        description=(
            "If True, also match the word + \"'s\" (e.g. Fed → Fed's). "
            "None means inherit from config default."
        ),
    )
    synonyms: str = Field(
        default="",
        description=(
            "Comma-separated substitute words/phrases to track alongside. "
            "These inform substitute-risk scoring in Phase 3 but also get matched."
        ),
    )


# ─────────────────────────────────────────────────────────────
# One speaker segment from a transcript
# ─────────────────────────────────────────────────────────────

class SpeakerTurn(BaseModel):
    """A single speaker's uninterrupted block of cleaned text."""

    speaker: str = Field(
        default="UNKNOWN",
        description="Speaker label extracted from transcript, or 'UNKNOWN'.",
    )
    text: str = Field(..., description="Cleaned text for this turn.")
    turn_index: int = Field(
        ..., description="0-based position of this turn in the transcript."
    )


# ─────────────────────────────────────────────────────────────
# One match occurrence
# ─────────────────────────────────────────────────────────────

class MatchOccurrence(BaseModel):
    """A single occurrence of a tracked word in a transcript."""

    transcript_file: str
    speaker: str
    word: str = Field(..., description="The tracked word/phrase from tracked_words.csv.")
    matched_text: str = Field(
        ...,
        description=(
            "The exact surface form that triggered the match "
            "(may differ from word if plural/possessive variant was hit)."
        ),
    )
    char_offset: int = Field(..., description="Character position in the cleaned full text.")
    context_before: str = Field(..., description="Up to N chars before the match.")
    context_after: str = Field(..., description="Up to N chars after the match.")
    turn_index: int = Field(..., description="Which speaker turn the match sits in.")
    is_variant: bool = Field(
        default=False,
        description="True if this hit was a plural or possessive variant, not the bare word.",
    )


# ─────────────────────────────────────────────────────────────
# Per-word summary for a single transcript
# ─────────────────────────────────────────────────────────────

class WordSummary(BaseModel):
    """Rolled-up stats for one tracked word across a whole transcript."""

    transcript_file: str
    word: str
    total_occurrences: int
    unique_speakers: list[str]
    variant_occurrences: int = Field(
        default=0,
        description="How many hits were plural/possessive variants.",
    )
