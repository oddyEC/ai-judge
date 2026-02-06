"""Tests for the FastAPI endpoints (mocked agent)."""

import pytest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from judge.models import (
    AuthenticityLabel,
    AuthenticityResult,
    ViralityResult,
    AudienceSegment,
    DistributionResult,
    JudgeResult,
    ContentType,
)


def _make_mock_result(content_type: ContentType = ContentType.TEXT) -> JudgeResult:
    return JudgeResult(
        content_type=content_type,
        summary="Test content",
        authenticity=AuthenticityResult(
            label=AuthenticityLabel.AI_GENERATED,
            confidence=0.8,
            reasoning="Mock reasoning.",
            signals=["signal1"],
        ),
        virality=ViralityResult(
            score=6.0,
            reasoning="Mock virality.",
            strengths=["strength1"],
            weaknesses=["weakness1"],
        ),
        distribution=DistributionResult(
            segments=[
                AudienceSegment(
                    name="Mock audience",
                    platform="Reddit",
                    relevance="Mock relevance.",
                )
            ],
            recommended_platforms=["Reddit"],
            reasoning="Mock distribution.",
        ),
    )


@pytest.fixture
def client():
    """Create a test client with the agent mocked out."""
    # Reset cached agent
    import api.app as app_module
    app_module._agent = None

    with patch("api.app._get_agent") as mock_get:
        mock_agent = AsyncMock()
        mock_agent.judge_text = AsyncMock(return_value=_make_mock_result(ContentType.TEXT))
        mock_agent.judge_video = AsyncMock(return_value=_make_mock_result(ContentType.VIDEO))
        mock_get.return_value = mock_agent

        from api.app import app
        with TestClient(app) as c:
            yield c


class TestHealthEndpoint:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


class TestTextEndpoint:
    def test_judge_text(self, client):
        resp = client.post("/judge/text", json={"text": "Hello, world!"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["content_type"] == "text"
        assert "authenticity" in data
        assert "virality" in data
        assert "distribution" in data

    def test_empty_text_rejected(self, client):
        resp = client.post("/judge/text", json={"text": ""})
        assert resp.status_code == 422  # Validation error


class TestVideoURLEndpoint:
    def test_judge_video_url(self, client):
        resp = client.post(
            "/judge/video/url",
            json={"url": "https://example.com/video.mp4"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["content_type"] == "video"
