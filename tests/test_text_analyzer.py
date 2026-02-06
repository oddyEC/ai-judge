"""Unit tests for the TextAnalyzer – no API key required."""

import asyncio
import pytest
from judge.analyzers.text import TextAnalyzer


@pytest.fixture
def analyzer():
    return TextAnalyzer()


def run(coro):
    return asyncio.run(coro)


class TestTextAnalyzer:
    """Tests for heuristic text feature extraction."""

    def test_basic_analysis(self, analyzer):
        result = run(analyzer.analyze("Hello world! This is a test sentence."))
        assert "raw_text" in result
        assert "metadata" in result
        assert "description" in result
        assert result["metadata"]["word_count"] == 7

    def test_empty_after_strip(self, analyzer):
        result = run(analyzer.analyze("   "))
        assert result["metadata"]["word_count"] == 0

    def test_hashtags_detected(self, analyzer):
        result = run(analyzer.analyze("Check out #AI and #ML trends today!"))
        assert result["metadata"]["has_hashtags"] is True

    def test_no_hashtags(self, analyzer):
        result = run(analyzer.analyze("A plain sentence without any tags."))
        assert result["metadata"]["has_hashtags"] is False

    def test_mentions_detected(self, analyzer):
        result = run(analyzer.analyze("Thanks @elonmusk for the inspiration!"))
        assert result["metadata"]["has_mentions"] is True

    def test_urls_detected(self, analyzer):
        result = run(analyzer.analyze("Visit https://example.com for more info."))
        assert result["metadata"]["has_urls"] is True

    def test_emoji_detected(self, analyzer):
        result = run(analyzer.analyze("Great work! 🎉🔥"))
        assert result["metadata"]["has_emoji"] is True

    def test_lexical_diversity(self, analyzer):
        # Repeated words → lower diversity
        repetitive = "the the the the the the the the the the"
        varied = "one two three four five six seven eight nine ten"

        rep_result = run(analyzer.analyze(repetitive))
        var_result = run(analyzer.analyze(varied))

        assert var_result["metadata"]["lexical_diversity"] > rep_result["metadata"]["lexical_diversity"]

    def test_sentence_count(self, analyzer):
        text = "First sentence. Second sentence! Third sentence?"
        result = run(analyzer.analyze(text))
        assert result["metadata"]["sentence_count"] == 3

    def test_description_truncation(self, analyzer):
        long_text = "word " * 200
        result = run(analyzer.analyze(long_text))
        assert len(result["description"]) <= 120

    def test_paragraph_count(self, analyzer):
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        result = run(analyzer.analyze(text))
        assert result["metadata"]["paragraph_count"] == 3

    def test_caps_ratio(self, analyzer):
        text = "THIS IS ALL CAPS"
        result = run(analyzer.analyze(text))
        # Spaces aren't uppercase, so ratio should be > 0.5
        assert result["metadata"]["caps_ratio"] > 0.5

    def test_entropy_nonzero(self, analyzer):
        text = "The quick brown fox jumps over the lazy dog"
        result = run(analyzer.analyze(text))
        assert result["metadata"]["word_entropy"] > 0
