"""
tests/test_cleaner.py
──────────────────────
Unit tests for predmarket.parser.cleaner.

Run with:  pytest tests/test_cleaner.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from predmarket.parser.cleaner import strip_timestamps, split_into_turns, clean_transcript


# ─────────────────────────────────────────────────────────────
# strip_timestamps
# ─────────────────────────────────────────────────────────────

class TestStripTimestamps:
    def test_bracket_hms(self):
        assert "[00:01:30]" not in strip_timestamps("Hello [00:01:30] world")

    def test_bracket_ms(self):
        assert "[1:45]" not in strip_timestamps("[1:45] Some text")

    def test_paren_hms(self):
        assert "(00:00:05)" not in strip_timestamps("(00:00:05) Speaker said this")

    def test_line_start_hms(self):
        raw = "00:12:34 POWELL: Hello"
        result = strip_timestamps(raw)
        assert "00:12:34" not in result
        assert "POWELL" in result

    def test_no_false_positives_on_numbers(self):
        # "section 2.3" or "chapter 1" must not be eaten
        text = "See chapter 1 for details."
        assert strip_timestamps(text) == text

    def test_multiple_timestamps_in_one_line(self):
        raw = "[00:01:00] text [00:02:00] more text"
        result = strip_timestamps(raw)
        assert "[" not in result
        assert "text" in result
        assert "more text" in result


# ─────────────────────────────────────────────────────────────
# split_into_turns
# ─────────────────────────────────────────────────────────────

class TestSplitIntoTurns:
    def test_basic_colon_labels(self):
        text = "POWELL: Hello there.\nREPORTER: What did you say?"
        turns = split_into_turns(text)
        assert len(turns) == 2
        assert turns[0].speaker == "POWELL"
        assert turns[1].speaker == "REPORTER"

    def test_title_with_colon(self):
        text = "CHAIR POWELL: Good afternoon.\nMS. YELLEN: Thank you."
        turns = split_into_turns(text)
        speakers = [t.speaker for t in turns]
        assert "POWELL" in speakers[0] or "CHAIR POWELL" in speakers[0]
        assert "YELLEN" in speakers[1] or "MS. YELLEN" in speakers[1]

    def test_unknown_fallback(self):
        text = "This text has no speaker labels."
        turns = split_into_turns(text)
        assert len(turns) == 1
        assert turns[0].speaker == "UNKNOWN"

    def test_bracketed_speaker(self):
        text = "[POWELL] Good evening.\n[REPORTER] Thank you."
        turns = split_into_turns(text)
        assert len(turns) == 2
        assert "POWELL" in turns[0].speaker
        assert "REPORTER" in turns[1].speaker

    def test_turn_index_sequential(self):
        text = "POWELL: First.\nREPORTER: Second.\nPOWELL: Third."
        turns = split_into_turns(text)
        for i, turn in enumerate(turns):
            assert turn.turn_index == i

    def test_text_content_preserved(self):
        text = "POWELL: Inflation remains elevated."
        turns = split_into_turns(text)
        assert "Inflation remains elevated" in turns[0].text


# ─────────────────────────────────────────────────────────────
# clean_transcript (integration)
# ─────────────────────────────────────────────────────────────

class TestCleanTranscript:
    def test_timestamps_removed_from_flat_text(self):
        raw = "[00:01:30] POWELL: Inflation is high."
        flat, turns = clean_transcript(raw)
        assert "[00:01:30]" not in flat
        assert "Inflation is high" in flat

    def test_speaker_labels_removed_from_flat_text(self):
        raw = "POWELL: Inflation is high."
        flat, turns = clean_transcript(raw)
        # Speaker label should not appear in the flat text (it's in turns)
        assert "POWELL:" not in flat

    def test_returns_consistent_turns(self):
        raw = "POWELL: Hello.\nREPORTER: Hi there."
        flat, turns = clean_transcript(raw)
        assert len(turns) == 2
