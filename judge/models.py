"""Pydantic models for request/response schemas used throughout the judge agent."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────


class ContentType(str, Enum):
    """The type of content being evaluated."""

    TEXT = "text"
    VIDEO = "video"


class AuthenticityLabel(str, Enum):
    """Prediction label for AI vs human origin."""

    AI_GENERATED = "ai-generated"
    HUMAN_GENERATED = "human-generated"
    MIXED = "mixed"  # e.g. human script + AI voice-over


# ── Sub-scores ───────────────────────────────────────────────────────────────


class AuthenticityResult(BaseModel):
    """Whether the content is AI-generated or human-generated."""

    label: AuthenticityLabel = Field(
        ..., description="Predicted origin of the content."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence in the prediction (0-1).",
    )
    reasoning: str = Field(
        ...,
        description="Concise explanation of why this label was chosen.",
    )
    signals: list[str] = Field(
        default_factory=list,
        description="Specific signals that informed the prediction.",
    )


class ViralityResult(BaseModel):
    """How likely the content is to perform well on social platforms."""

    score: float = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Virality potential on a 0-10 scale.",
    )
    reasoning: str = Field(
        ...,
        description="Why this score was assigned.",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Factors that boost virality.",
    )
    weaknesses: list[str] = Field(
        default_factory=list,
        description="Factors that limit virality.",
    )


class AudienceSegment(BaseModel):
    """A single audience or community segment."""

    name: str = Field(..., description="Audience or community name.")
    platform: str = Field(
        ...,
        description="Primary platform (e.g. TikTok, X/Twitter, Reddit, LinkedIn).",
    )
    relevance: str = Field(
        ...,
        description="Why this content would resonate with this audience.",
    )


class DistributionResult(BaseModel):
    """Which audiences or communities the content might resonate with."""

    segments: list[AudienceSegment] = Field(
        ...,
        min_length=1,
        description="Audience segments and why they'd engage.",
    )
    recommended_platforms: list[str] = Field(
        default_factory=list,
        description="Best platforms to distribute this content.",
    )
    reasoning: str = Field(
        ...,
        description="Overall distribution strategy rationale.",
    )


# ── Top-level result ─────────────────────────────────────────────────────────


class JudgeResult(BaseModel):
    """Complete evaluation produced by the judge agent."""

    content_type: ContentType
    summary: str = Field(
        ...,
        description="Brief description of what the content is about.",
    )
    authenticity: AuthenticityResult
    virality: ViralityResult
    distribution: DistributionResult


# ── API request models ────────────────────────────────────────────────────────


class TextRequest(BaseModel):
    """Request body for text evaluation."""

    text: str = Field(..., min_length=1, description="The text content to evaluate.")


class VideoURLRequest(BaseModel):
    """Request body for evaluating a video via URL."""

    url: str = Field(..., description="Public URL of the video to evaluate.")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str = "1.0.0"
