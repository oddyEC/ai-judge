"""Virality scorer – estimates social performance potential."""

from __future__ import annotations

from typing import Any

from google import genai

from judge.models import ViralityResult
from judge.scoring.llm_helpers import llm_json_call


SYSTEM_PROMPT = """\
You are a social media strategist and content performance analyst with deep \
expertise across TikTok, Instagram Reels, X/Twitter, YouTube, Reddit, and LinkedIn.

Evaluate the content's virality potential on a 0–10 scale using these dimensions:

1. **Emotional Trigger** (0-10): Does it provoke strong emotion? (awe, anger, humor, \
   inspiration, controversy, fear, surprise)
2. **Shareability** (0-10): Would someone send this to a friend or repost it? \
   Is there social currency in sharing?
3. **Hook Strength** (0-10): Does the opening grab attention in <3 seconds?
4. **Timeliness** (0-10): Is it connected to a trending topic, cultural moment, \
   or evergreen interest?
5. **Simplicity** (0-10): Is the core message instantly understandable? \
   No context needed?
6. **Identity Signal** (0-10): Does sharing this say something about who the sharer is?

The overall virality score should be a weighted synthesis of these dimensions \
(emotional trigger and hook strength weighted highest).

Be realistic — most content scores 3-5. Only truly exceptional content scores 8+.
"""

RESPONSE_SCHEMA = """\
{
  "score": <float 0-10>,
  "reasoning": "<paragraph explaining the overall score>",
  "strengths": ["<strength 1>", "<strength 2>", ...],
  "weaknesses": ["<weakness 1>", "<weakness 2>", ...]
}
"""


async def score_virality(
    client: genai.Client,
    model: str,
    content_parts: list,
) -> ViralityResult:
    """Run virality analysis and return a structured result."""
    raw = await llm_json_call(
        client=client,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_content=content_parts,
        response_schema_hint=RESPONSE_SCHEMA,
        temperature=0.4,
    )

    return ViralityResult(
        score=float(raw["score"]),
        reasoning=raw["reasoning"],
        strengths=raw.get("strengths", []),
        weaknesses=raw.get("weaknesses", []),
    )
