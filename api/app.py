"""FastAPI application for the Judge Agent."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from judge.agent import JudgeAgent
from judge.models import (
    HealthResponse,
    JudgeResult,
    TextRequest,
    VideoURLRequest,
)

app = FastAPI(
    title="AI Judge Agent",
    description=(
        "Evaluate text and video content for authenticity (AI vs human), "
        "virality potential, and audience distribution."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazily initialized so settings are loaded at request time, not import time.
_agent: JudgeAgent | None = None


def _get_agent() -> JudgeAgent:
    global _agent
    if _agent is None:
        _agent = JudgeAgent()
    return _agent


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health():
    """Health check endpoint."""
    return HealthResponse()


@app.post("/judge/text", response_model=JudgeResult, tags=["judge"])
async def judge_text(body: TextRequest):
    """Evaluate a text content submission."""
    try:
        agent = _get_agent()
        return await agent.judge_text(body.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/judge/video/url", response_model=JudgeResult, tags=["judge"])
async def judge_video_url(body: VideoURLRequest):
    """Evaluate a video by its public URL."""
    try:
        agent = _get_agent()
        return await agent.judge_video(body.url)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/judge/video/upload", response_model=JudgeResult, tags=["judge"])
async def judge_video_upload(file: UploadFile = File(...)):
    """Evaluate an uploaded video file."""
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    try:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        content = await file.read()
        tmp.write(content)
        tmp.close()

        agent = _get_agent()
        result = await agent.judge_video(tmp.name)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        try:
            Path(tmp.name).unlink(missing_ok=True)
        except Exception:
            pass
