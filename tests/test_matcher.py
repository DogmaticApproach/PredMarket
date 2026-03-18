"""
tests/test_matcher.py
──────────────────────
Unit tests for predmarket.parser.matcher.

Run with:  pytest tests/test_matcher.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from predmarket.schemas import TrackedWord, SpeakerTurn
from predmarket.parser.matcher import (
    build_word_patterns,
    find_matches,
    _build_pattern,
    _parse_synonyms,
)


# ─────────────────────────────────────────────────────────────
# _build_pattern
# ─────────────────────────────────────────────────────────────

class TestBuildPattern:
    def test_exact_match(self):
        pat = _build_pattern("tariff", match_plural=False, match_possessive=False)
        assert pat.search("The tariff was raised")
        assert not pat.search("tariffs")  # plural NOT matched
        assert not pat.search("discount")

    def test_word_boundary_prevents_substring(self):
        pat = _build_pattern("cut", match_plural=False, match_possessive=False)
        assert not pat.search("haircut")   # 'cut' inside a word → should not match
        assert not pat.search("cutting")   # suffix → should not match
        assert pat.search("a cut in rates")

    def test_plural_matching(self):
        pat = _build_pattern("tariff", match_plural=True, match_possessive=False)
        assert pat.search("tariffs rose sharply")
        assert pat.search("a tariff on steel")

    def test_no_double_plural_for_s_ending(self):
        # "basis" already ends in 's'; we should not match "basiss"
        pat = _build_pattern("basis", match_plural=True, match_possessive=False)
        assert not pat.search("basiss")  # must not exist
        assert pat.search("on a basis of")

    def test_possessive_matching(self):
        pat = _build_pattern("Fed", match_plural=False, match_possessive=True)
        assert pat.search("the Fed's balance sheet")
        assert pat.search("the Fed meets today")

    def test_case_insensitive(self):
        pat = _build_pattern("inflation", match_plural=False, match_possessive=False)
        assert pat.search("INFLATION rose")
        assert pat.search("Inflation rose")

    def test_multi_word_phrase(self):
        pat = _build_pattern("quantitative easing", match_plural=False, match_possessive=False)
        assert pat.search("discussed quantitative easing last week")
        assert not pat.search("quantitative reasoning")  # different second word


# ─────────────────────────────────────────────────────────────
# _parse_synonyms
# ─────────────────────────────────────────────────────────────

class TestParseSynonyms:
    def test_empty_string(self):
        assert _parse_synonyms("") == []

    def test_single_synonym(self):
        assert _parse_synonyms("QE") == ["QE"]

    def test_multiple_synonyms(self):
        result = _parse_synonyms("duty, trade barrier, import tax")
        assert result == ["duty", "trade barrier", "import tax"]

    def test_strips_whitespace(self):
        result = _parse_synonyms("  QE  ,  asset purchases  ")
        assert result == ["QE", "asset purchases"]


# ─────────────────────────────────────────────────────────────
# find_matches (integration)
# ─────────────────────────────────────────────────────────────

def _make_single_turn(text: str) -> tuple[str, list[SpeakerTurn]]:
    """Helper: wrap text in a single UNKNOWN turn."""
    return text, [SpeakerTurn(speaker="UNKNOWN", text=text, turn_index=0)]


class TestFindMatches:
    def test_basic_hit(self):
        words = [TrackedWord(word="inflation")]
        patterns = build_word_patterns(words, default_match_plural=True, default_match_possessive=False)
        text, turns = _make_single_turn("Inflation remains above target.")
        matches = find_matches("test.txt", text, turns, patterns, context_chars=30)
        assert len(matches) == 1
        assert matches[0].word == "inflation"
        assert matches[0].matched_text.lower() == "inflation"

    def test_no_false_positive_substring(self):
        words = [TrackedWord(word="cut")]
        patterns = build_word_patterns(words, default_match_plural=False, default_match_possessive=False)
        text, turns = _make_single_turn("The haircut was steep.")
        matches = find_matches("test.txt", text, turns, patterns, context_chars=30)
        assert len(matches) == 0

    def test_plural_variant_flagged(self):
        words = [TrackedWord(word="tariff", match_plural=True)]
        patterns = build_word_patterns(words, default_match_plural=True, default_match_possessive=False)
        text, turns = _make_single_turn("Tariffs on steel rose 25 percent.")
        matches = find_matches("test.txt", text, turns, patterns, context_chars=30)
        assert len(matches) == 1
        assert matches[0].is_variant is True

    def test_base_word_not_flagged_as_variant(self):
        words = [TrackedWord(word="tariff", match_plural=True)]
        patterns = build_word_patterns(words, default_match_plural=True, default_match_possessive=False)
        text, turns = _make_single_turn("A tariff on steel.")
        matches = find_matches("test.txt", text, turns, patterns, context_chars=30)
        assert matches[0].is_variant is False

    def test_context_window(self):
        words = [TrackedWord(word="pivot")]
        patterns = build_word_patterns(words, default_match_plural=False, default_match_possessive=False)
        text, turns = _make_single_turn("Some analysts expect a pivot in policy soon.")
        matches = find_matches("test.txt", text, turns, patterns, context_chars=20)
        assert "expect a" in matches[0].context_before
        assert "in policy" in matches[0].context_after

    def test_synonym_match_keyed_to_parent(self):
        words = [TrackedWord(word="quantitative easing", synonyms="QE")]
        patterns = build_word_patterns(words, default_match_plural=False, default_match_possessive=False)
        text, turns = _make_single_turn("The Fed used QE during the crisis.")
        matches = find_matches("test.txt", text, turns, patterns, context_chars=30)
        assert len(matches) == 1
        assert matches[0].word == "quantitative easing"
        assert matches[0].matched_text.upper() == "QE"

    def test_speaker_attribution(self):
        words = [TrackedWord(word="inflation")]
        patterns = build_word_patterns(words, default_match_plural=False, default_match_possessive=False)
        turns = [
            SpeakerTurn(speaker="POWELL", text="Inflation is high.", turn_index=0),
            SpeakerTurn(speaker="REPORTER", text="What about growth?", turn_index=1),
        ]
        flat = "Inflation is high.\n\nWhat about growth?"
        matches = find_matches("test.txt", flat, turns, patterns, context_chars=30)
        assert matches[0].speaker == "POWELL"

    def test_multiple_occurrences_same_word(self):
        words = [TrackedWord(word="inflation")]
        patterns = build_word_patterns(words, default_match_plural=False, default_match_possessive=False)
        text, turns = _make_single_turn(
            "Inflation rose. Core inflation ticked up. Headline inflation fell."
        )
        matches = find_matches("test.txt", text, turns, patterns, context_chars=20)
        assert len(matches) == 3

    def test_sorted_by_offset(self):
        words = [TrackedWord(word="cut"), TrackedWord(word="pause")]
        patterns = build_word_patterns(words, default_match_plural=False, default_match_possessive=False)
        text, turns = _make_single_turn("A cut, then a pause, then another cut.")
        matches = find_matches("test.txt", text, turns, patterns, context_chars=10)
        offsets = [m.char_offset for m in matches]
        assert offsets == sorted(offsets)
