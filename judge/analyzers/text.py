"""Text content analyzer – extracts linguistic features and metadata."""

from __future__ import annotations

import re
import math
from collections import Counter
from typing import Any

from judge.analyzers.base import BaseAnalyzer


class TextAnalyzer(BaseAnalyzer):
    """Extracts structural and statistical features from text content.

    These heuristic features are passed alongside the raw text to the LLM
    scoring modules so the model has both quantitative signals and the
    full text to reason over.
    """

    # ── public API ────────────────────────────────────────────────────────

    async def analyze(self, content: str) -> dict[str, Any]:
        text = content.strip()
        words = text.split()
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

        word_count = len(words)
        sentence_count = max(len(sentences), 1)
        avg_sentence_len = word_count / sentence_count

        vocab = set(w.lower() for w in words)
        lexical_diversity = len(vocab) / max(word_count, 1)

        # Perplexity-proxy: entropy over word frequencies
        entropy = self._word_entropy(words)

        # Structural signals
        has_hashtags = bool(re.search(r"#\w+", text))
        has_mentions = bool(re.search(r"@\w+", text))
        has_urls = bool(re.search(r"https?://\S+", text))
        has_emoji = bool(re.search(
            r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
            r"\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]",
            text,
        ))
        exclamation_ratio = text.count("!") / max(word_count, 1)
        question_ratio = text.count("?") / max(word_count, 1)
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)

        # Repetition: ratio of repeated bigrams
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        bigram_counts = Counter(bigrams)
        repeated_bigrams = sum(1 for c in bigram_counts.values() if c > 1)
        repetition_score = repeated_bigrams / max(len(bigrams), 1)

        # Paragraph structure
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        return {
            "description": self._make_description(text),
            "raw_text": text,
            "metadata": {
                "word_count": word_count,
                "sentence_count": sentence_count,
                "paragraph_count": len(paragraphs),
                "avg_sentence_length": round(avg_sentence_len, 1),
                "lexical_diversity": round(lexical_diversity, 3),
                "word_entropy": round(entropy, 3),
                "repetition_score": round(repetition_score, 3),
                "caps_ratio": round(caps_ratio, 3),
                "exclamation_ratio": round(exclamation_ratio, 3),
                "question_ratio": round(question_ratio, 3),
                "has_hashtags": has_hashtags,
                "has_mentions": has_mentions,
                "has_urls": has_urls,
                "has_emoji": has_emoji,
            },
        }

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _word_entropy(words: list[str]) -> float:
        """Shannon entropy over word frequency distribution."""
        if not words:
            return 0.0
        total = len(words)
        counts = Counter(w.lower() for w in words)
        return -sum(
            (c / total) * math.log2(c / total) for c in counts.values()
        )

    @staticmethod
    def _make_description(text: str, max_len: int = 120) -> str:
        """Create a short description by truncating the text."""
        clean = " ".join(text.split())
        if len(clean) <= max_len:
            return clean
        return clean[: max_len - 3].rsplit(" ", 1)[0] + "..."
