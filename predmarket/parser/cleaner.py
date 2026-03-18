"""
predmarket/parser/cleaner.py
─────────────────────────────
Cleans raw transcript text and splits it into speaker turns.

Design decisions
────────────────
1.  Timestamps are stripped before matching so that digit sequences never
    accidentally anchor a word-boundary regex in the wrong place.

2.  Speaker detection is done with a best-effort heuristic, not ML.
    Real Fed / hearing transcripts share a small set of header patterns.
    We handle the most common ones and fall back to "UNKNOWN" rather than
    crashing or silently mislabeling.

3.  The cleaned full-text and the list of SpeakerTurns are both returned so
    the matcher can operate on the flat text (for char offsets) *and* the
    structured turns (to report which speaker said what).

Supported timestamp formats (stripped):
    [00:00:00]   [0:00]   (00:00:00)   (0:00)
    HH:MM:SS  and  HH:MM  when they appear at the start of a line

Supported speaker-label formats (captured):
    POWELL:                  – bare all-caps name + colon
    CHAIRMAN POWELL:         – title + name, all-caps + colon
    MR. POWELL:  MS. YELLEN: – honorific + name + colon
    SEN. WARREN:  REP. SMITH: – political title + name + colon
    [POWELL]                 – bracketed label on its own or at line start
    >> POWELL:               – prefixed with angle-bracket arrow (some formats)
"""

from __future__ import annotations

import re
from typing import Optional

from predmarket.schemas import SpeakerTurn

# ─────────────────────────────────────────────────────────────
# Regex constants
# ─────────────────────────────────────────────────────────────

# Bracketed timestamps: [00:00:00], [0:00], (00:00:00), (1:23:45)
_BRACKET_TS = re.compile(r"[\[\(]\d{1,2}:\d{2}(?::\d{2})?\s*[\]\)]")

# Bare timestamps at the very start of a line: "00:12:34  text"
_LINE_START_TS = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s+", re.MULTILINE)

# Speaker labels – order matters: try longer/more-specific patterns first.
#
# Group 1 captures the speaker name in every alternative so the caller
# can always refer to match.group(1).
#
# Explanation of each branch:
#   (?:>>|>)\s*                 – optional ">> " prefix
#   (?:MR\.|MS\.|MRS\.|DR\.|SEN\.|REP\.|CHAIRMAN|VICE\s+CHAIR)\s+
#                               – optional honorific/title
#   ([A-Z][A-Z\s\.\-]{1,40})   – the actual name (all-caps, 2..41 chars)
#   \s*:                        – colon separator
#
# The bracketed variant [SPEAKER NAME] is handled separately below.

_SPEAKER_COLON = re.compile(
    r"^\s*"                                        # start of line (allow leading whitespace)
    r"(?:>>?\s*)?"                                 # optional ">>" prefix
    r"(?:"
    r"(?:MR\.|MS\.|MRS\.|DR\.)\s+"                # honorific
    r"|(?:SEN\.|REP\.|CHAIRMAN|VICE\s+CHAIR)\s+"  # political title
    r")?"
    r"([A-Z][A-Z\s\.\-]{1,40}?)"                  # speaker name (non-greedy)
    r"\s*:",                                       # colon
    re.MULTILINE,
)

_SPEAKER_BRACKET = re.compile(
    r"^\s*\[([A-Z][A-Z\s\.\-]{1,40}?)\]\s*",
    re.MULTILINE,
)

# A line is likely a speaker header (not real text) if it has only the label
# and very little other content.
_LABEL_ONLY_LINE = re.compile(
    r"^(?:>>?\s*)?(?:[A-Z][A-Z\s\.\-]{1,40}?)\s*:\s*$",
    re.MULTILINE,
)


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def strip_timestamps(text: str) -> str:
    """Remove all timestamp patterns from *text* and collapse extra whitespace."""
    text = _BRACKET_TS.sub(" ", text)
    text = _LINE_START_TS.sub("", text)
    # Collapse multiple spaces / blank lines introduced by stripping
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_turns(text: str) -> list[SpeakerTurn]:
    """
    Split cleaned *text* into speaker turns.

    Returns a list of SpeakerTurn objects.  If no speaker labels are detected
    the whole text is returned as a single UNKNOWN turn.

    Strategy
    --------
    1. Find all speaker-label positions using both patterns.
    2. Sort by position.
    3. Slice the text between consecutive label positions to get each turn's body.
    """
    labels: list[tuple[int, int, str]] = []  # (start, end, speaker_name)

    for m in _SPEAKER_COLON.finditer(text):
        labels.append((m.start(), m.end(), _normalize_speaker(m.group(1))))

    for m in _SPEAKER_BRACKET.finditer(text):
        labels.append((m.start(), m.end(), _normalize_speaker(m.group(1))))

    if not labels:
        return [SpeakerTurn(speaker="UNKNOWN", text=text.strip(), turn_index=0)]

    labels.sort(key=lambda t: t[0])

    turns: list[SpeakerTurn] = []
    for i, (start, end, speaker) in enumerate(labels):
        # Text for this turn runs from after the label to the start of the next label
        next_start = labels[i + 1][0] if i + 1 < len(labels) else len(text)
        body = text[end:next_start].strip()
        if body:  # skip empty turns (e.g. label-only lines with no speech)
            turns.append(SpeakerTurn(speaker=speaker, text=body, turn_index=len(turns)))

    if not turns:
        return [SpeakerTurn(speaker="UNKNOWN", text=text.strip(), turn_index=0)]

    return turns


def clean_transcript(raw_text: str) -> tuple[str, list[SpeakerTurn]]:
    """
    Full cleaning pipeline.

    Parameters
    ----------
    raw_text : str
        The raw contents of a transcript file.

    Returns
    -------
    cleaned_text : str
        Timestamp-stripped, whitespace-normalised text (flat string).
        This is used by the matcher for character-offset calculations.
    turns : list[SpeakerTurn]
        Structured speaker turns for speaker-level reporting.
    """
    cleaned = strip_timestamps(raw_text)
    turns = split_into_turns(cleaned)

    # Rebuild the flat cleaned text from turns so offsets are consistent
    # with what the matcher sees (speaker labels removed).
    flat_parts: list[str] = []
    for turn in turns:
        flat_parts.append(turn.text)
    cleaned_flat = "\n\n".join(flat_parts)

    return cleaned_flat, turns


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _normalize_speaker(raw: str) -> str:
    """Trim and collapse internal whitespace in a speaker name."""
    return re.sub(r"\s+", " ", raw.strip()).upper()
