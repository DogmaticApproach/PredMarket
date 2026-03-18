r"""
predmarket/parser/matcher.py
─────────────────────────────
Builds regex patterns for tracked words and finds all occurrences
in cleaned transcript text.

Why regex + word boundaries instead of simple str.find()
─────────────────────────────────────────────────────────
str.find("cut") would match "discount", "cutting", "haircut" – all wrong
for mention markets where EXACT words matter.

\b word-boundary anchors prevent those false positives.

Edge cases explicitly handled
──────────────────────────────
1.  Multi-word phrases ("quantitative easing"):
      \b only anchors at the first and last token; the middle is joined by
      \s+ so "quantitative  easing" (extra space) still matches.

2.  Words already ending in 's' (e.g. "basis"):
      Adding another 's' would give "basiss" – clearly wrong.
      We only append the plural variant when the word does NOT already end
      in 's' (or 'x', 'z', 'ch', 'sh' where pluralisation is irregular).
      For safety we skip plural generation for those and just use the bare form.

3.  Possessive + plural simultaneously:
      We generate "tariff's" and "tariffs" as separate alternatives,
      NOT "tariffs's".

4.  Synonyms from tracked_words.csv:
      Each synonym gets its own pattern but is stored under the parent word's
      name.  The matched_text field records which surface form fired.

5.  Case insensitivity:
      All patterns are compiled with re.IGNORECASE.  The matched_text in
      MatchOccurrence reflects the actual casing in the transcript.

6.  Overlapping matches:
      re.finditer does NOT return overlapping matches by default.  For
      mention markets this is almost always correct (you wouldn't double-
      count "inflation" appearing once).  If you need overlapping, raise
      an issue and we'll add a flag.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from predmarket.schemas import MatchOccurrence, SpeakerTurn, TrackedWord


# ─────────────────────────────────────────────────────────────
# Internal: compiled pattern bundle for one tracked word
# ─────────────────────────────────────────────────────────────

@dataclass
class _WordPattern:
    tracked_word: str       # canonical key from tracked_words.csv
    pattern: re.Pattern     # compiled regex (may have multiple alternatives)
    bare_form: str          # just the base word/phrase without variants
    includes_plural: bool
    includes_possessive: bool


# ─────────────────────────────────────────────────────────────
# Pattern builder
# ─────────────────────────────────────────────────────────────

_IRREGULAR_PLURAL_ENDINGS = re.compile(r"(?:s|x|z|ch|sh|ss)$", re.IGNORECASE)


def _build_pattern(
    word: str,
    match_plural: bool,
    match_possessive: bool,
) -> re.Pattern:
    """
    Build a compiled regex for *word* with optional plural/possessive variants.

    The returned pattern has named groups so we can tell which alternative fired:
        bare       – the exact word
        plural     – word + s   (if enabled)
        possessive – word + 's  (if enabled)
    """
    # Escape all special regex chars in the word/phrase.
    # Multi-word phrases: replace the escaped-space with \s+ to handle
    # transcripts that normalise whitespace differently.
    escaped = re.escape(word)
    escaped = re.sub(r"\\ ", r"\\s+", escaped)  # allow flexible internal spaces

    alternatives: list[str] = [f"(?P<bare>{escaped})"]

    already_plural = bool(_IRREGULAR_PLURAL_ENDINGS.search(word))

    if match_plural and not already_plural:
        # "tariff" → "tariffs"  |  "quantitative easing" → "quantitative easings"
        alternatives.append(f"(?P<plural>{escaped}s)")

    if match_possessive:
        # "tariff" → "tariff's"
        alternatives.append(f"(?P<possessive>{escaped}'s)")

    # Join alternatives, wrap in word boundaries.
    # \b before and after the whole group handles both single- and multi-word forms.
    combined = "|".join(alternatives)
    pattern_str = rf"\b(?:{combined})\b"

    return re.compile(pattern_str, re.IGNORECASE)


def build_word_patterns(
    tracked_words: list[TrackedWord],
    default_match_plural: bool,
    default_match_possessive: bool,
) -> list[_WordPattern]:
    """
    Compile patterns for every tracked word and its synonyms.

    Synonyms are treated as peer patterns – they fire under the parent
    word's key so summary counts are grouped correctly.
    """
    patterns: list[_WordPattern] = []

    for tw in tracked_words:
        use_plural = tw.match_plural if tw.match_plural is not None else default_match_plural
        use_possessive = (
            tw.match_possessive if tw.match_possessive is not None else default_match_possessive
        )

        # Primary word
        patterns.append(
            _WordPattern(
                tracked_word=tw.word,
                pattern=_build_pattern(tw.word, use_plural, use_possessive),
                bare_form=tw.word,
                includes_plural=use_plural,
                includes_possessive=use_possessive,
            )
        )

        # Synonyms – each gets its own pattern, keyed to the parent word
        for synonym in _parse_synonyms(tw.synonyms):
            patterns.append(
                _WordPattern(
                    tracked_word=tw.word,   # group back to parent
                    pattern=_build_pattern(synonym, use_plural, use_possessive),
                    bare_form=synonym,
                    includes_plural=use_plural,
                    includes_possessive=use_possessive,
                )
            )

    return patterns


# ─────────────────────────────────────────────────────────────
# Speaker turn → char offset mapping
# ─────────────────────────────────────────────────────────────

def _build_offset_map(turns: list[SpeakerTurn]) -> list[tuple[int, int, str]]:
    """
    Return a list of (start_offset, end_offset, speaker_name) tuples.

    The flat cleaned text is built by joining turn texts with "\n\n".
    This function reconstructs those boundaries so we can map any char
    offset back to its speaker.
    """
    mapping: list[tuple[int, int, str]] = []
    cursor = 0
    sep = "\n\n"
    for i, turn in enumerate(turns):
        end = cursor + len(turn.text)
        mapping.append((cursor, end, turn.speaker))
        if i < len(turns) - 1:
            cursor = end + len(sep)
    return mapping


def _speaker_for_offset(
    char_offset: int, offset_map: list[tuple[int, int, str]]
) -> tuple[str, int]:
    """Return (speaker, turn_index) for a given char offset."""
    for idx, (start, end, speaker) in enumerate(offset_map):
        if start <= char_offset <= end:
            return speaker, idx
    return "UNKNOWN", -1


# ─────────────────────────────────────────────────────────────
# Main match function
# ─────────────────────────────────────────────────────────────

def find_matches(
    transcript_file: str,
    cleaned_text: str,
    turns: list[SpeakerTurn],
    word_patterns: list[_WordPattern],
    context_chars: int,
) -> list[MatchOccurrence]:
    """
    Scan *cleaned_text* for all tracked-word patterns and return a list of
    MatchOccurrence objects, each carrying context and speaker attribution.

    Parameters
    ----------
    transcript_file : str
        Used as a label in output rows – typically the file's stem/name.
    cleaned_text : str
        The flat, timestamp-stripped text from clean_transcript().
    turns : list[SpeakerTurn]
        Speaker turn list from clean_transcript(), used for attribution.
    word_patterns : list[_WordPattern]
        Compiled patterns from build_word_patterns().
    context_chars : int
        How many characters of context to capture on each side of a match.

    Returns
    -------
    list[MatchOccurrence]
        One entry per individual match occurrence, sorted by char offset.
    """
    offset_map = _build_offset_map(turns)
    results: list[MatchOccurrence] = []

    for wp in word_patterns:
        for m in wp.pattern.finditer(cleaned_text):
            matched_text = m.group(0)
            char_offset = m.start()

            # Determine if this was a variant hit (plural / possessive)
            # by checking which named group matched
            is_variant = False
            for group_name in ("plural", "possessive"):
                try:
                    if m.group(group_name) is not None:
                        is_variant = True
                        break
                except IndexError:
                    pass  # named group doesn't exist in this pattern

            # Context window
            before = cleaned_text[max(0, char_offset - context_chars) : char_offset]
            after_end = m.end() + context_chars
            after = cleaned_text[m.end() : min(len(cleaned_text), after_end)]

            # Strip newlines from context for cleaner CSV output
            before = before.replace("\n", " ").strip()
            after = after.replace("\n", " ").strip()

            speaker, turn_idx = _speaker_for_offset(char_offset, offset_map)

            results.append(
                MatchOccurrence(
                    transcript_file=transcript_file,
                    speaker=speaker,
                    word=wp.tracked_word,
                    matched_text=matched_text,
                    char_offset=char_offset,
                    context_before=before,
                    context_after=after,
                    turn_index=turn_idx,
                    is_variant=is_variant,
                )
            )

    results.sort(key=lambda r: r.char_offset)
    return results


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _parse_synonyms(raw: str) -> list[str]:
    """Parse a comma-separated synonym string into a list of stripped tokens."""
    if not raw or not raw.strip():
        return []
    return [s.strip() for s in raw.split(",") if s.strip()]
