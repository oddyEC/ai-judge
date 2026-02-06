"""Tests for Pydantic models – validation and serialization."""

import pytest
from judge.models import (
    AuthenticityLabel,
    AuthenticityResult,
    ViralityResult,
    AudienceSegment,
    DistributionResult,
    JudgeResult,
    ContentType,
    TextRequest,
)


class TestAuthenticityResult:
    def test_valid(self):
        r = AuthenticityResult(
            label=AuthenticityLabel.AI_GENERATED,
            confidence=0.85,
            reasoning="Uniform sentence structure.",
            signals=["low lexical diversity", "hedging language"],
        )
        assert r.label == AuthenticityLabel.AI_GENERATED
        assert r.confidence == 0.85

    def test_confidence_bounds(self):
        with pytest.raises(Exception):
            AuthenticityResult(
                label=AuthenticityLabel.HUMAN_GENERATED,
                confidence=1.5,
                reasoning="Out of bounds.",
            )

    def test_confidence_lower_bound(self):
        with pytest.raises(Exception):
            AuthenticityResult(
                label=AuthenticityLabel.HUMAN_GENERATED,
                confidence=-0.1,
                reasoning="Out of bounds.",
            )


class TestViralityResult:
    def test_valid(self):
        r = ViralityResult(
            score=7.5,
            reasoning="Strong emotional hook.",
            strengths=["humor"],
            weaknesses=["niche topic"],
        )
        assert r.score == 7.5

    def test_score_bounds(self):
        with pytest.raises(Exception):
            ViralityResult(score=11.0, reasoning="Too high.")


class TestDistributionResult:
    def test_valid(self):
        r = DistributionResult(
            segments=[
                AudienceSegment(
                    name="Tech Twitter",
                    platform="X/Twitter",
                    relevance="AI content resonates here.",
                )
            ],
            recommended_platforms=["X/Twitter", "LinkedIn"],
            reasoning="Tech-focused content.",
        )
        assert len(r.segments) == 1

    def test_empty_segments_rejected(self):
        with pytest.raises(Exception):
            DistributionResult(
                segments=[],
                reasoning="No segments.",
            )


class TestJudgeResult:
    def test_serialization_roundtrip(self):
        result = JudgeResult(
            content_type=ContentType.TEXT,
            summary="A test post about AI.",
            authenticity=AuthenticityResult(
                label=AuthenticityLabel.AI_GENERATED,
                confidence=0.9,
                reasoning="Typical AI patterns.",
                signals=["uniform structure"],
            ),
            virality=ViralityResult(
                score=5.0,
                reasoning="Average engagement potential.",
                strengths=["timely topic"],
                weaknesses=["long form"],
            ),
            distribution=DistributionResult(
                segments=[
                    AudienceSegment(
                        name="AI enthusiasts",
                        platform="Reddit",
                        relevance="Core topic match.",
                    )
                ],
                recommended_platforms=["Reddit"],
                reasoning="Niche but engaged audience.",
            ),
        )
        json_str = result.model_dump_json()
        restored = JudgeResult.model_validate_json(json_str)
        assert restored.authenticity.label == AuthenticityLabel.AI_GENERATED
        assert restored.virality.score == 5.0


class TestTextRequest:
    def test_empty_rejected(self):
        with pytest.raises(Exception):
            TextRequest(text="")
