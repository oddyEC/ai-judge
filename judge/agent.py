"""JudgeAgent – orchestrates analysis and scoring to produce a complete evaluation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from google import genai

from judge.config import Settings, get_settings
from judge.models import ContentType, JudgeResult
from judge.analyzers.text import TextAnalyzer
from judge.analyzers.video import VideoAnalyzer
from judge.scoring.authenticity import score_authenticity
from judge.scoring.virality import score_virality
from judge.scoring.distribution import score_distribution
from judge.scoring.llm_helpers import build_text_content_parts, build_video_content_parts


class JudgeAgent:
    """Top-level agent that evaluates content end-to-end.

    Usage:
        agent = JudgeAgent()
        result = await agent.judge_text("Some social media post...")
        result = await agent.judge_video("https://example.com/video.mp4")
        result = await agent.judge_video("./local_video.mp4")

    Architecture:
        1. An *Analyzer* extracts features from the raw content (text stats,
           video frames + metadata).
        2. Three *Scoring Modules* run in parallel against the LLM:
           - Authenticity (AI vs human)
           - Virality (social performance potential)
           - Distribution (audience & platform fit)
        3. Results are assembled into a single `JudgeResult`.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = genai.Client(api_key=self._settings.google_api_key)
        self._model = self._settings.gemini_model
        self._text_analyzer = TextAnalyzer()
        self._video_analyzer = VideoAnalyzer(
            max_frames=self._settings.max_video_frames,
        )

    # ── public API ────────────────────────────────────────────────────────

    async def judge_text(self, text: str) -> JudgeResult:
        """Evaluate a piece of text content."""
        features = await self._text_analyzer.analyze(text)
        content_parts = build_text_content_parts(
            raw_text=features["raw_text"],
            metadata=features["metadata"],
        )

        authenticity, virality, distribution = await self._score_all(content_parts)

        return JudgeResult(
            content_type=ContentType.TEXT,
            summary=features["description"],
            authenticity=authenticity,
            virality=virality,
            distribution=distribution,
        )

    async def judge_video(self, source: str | Path) -> JudgeResult:
        """Evaluate video content from a URL or local file path."""
        features = await self._video_analyzer.analyze(source)
        content_parts = build_video_content_parts(
            frames=features["frames"],
            metadata=features["metadata"],
            description=features["description"],
        )

        authenticity, virality, distribution = await self._score_all(content_parts)

        return JudgeResult(
            content_type=ContentType.VIDEO,
            summary=features["description"],
            authenticity=authenticity,
            virality=virality,
            distribution=distribution,
        )

    # ── internal ──────────────────────────────────────────────────────────

    async def _score_all(self, content_parts: list[dict]):
        """Run all three scoring modules concurrently."""
        return await asyncio.gather(
            score_authenticity(self._client, self._model, content_parts),
            score_virality(self._client, self._model, content_parts),
            score_distribution(self._client, self._model, content_parts),
        )
