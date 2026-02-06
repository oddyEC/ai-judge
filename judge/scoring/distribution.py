"""Distribution analyzer – identifies target audiences and platforms."""

from __future__ import annotations

from typing import Any

from google import genai

from judge.models import AudienceSegment, DistributionResult
from judge.scoring.llm_helpers import llm_json_call


SYSTEM_PROMPT = """\
You are an expert content distribution strategist. Given a piece of content, \
identify which specific audiences and online communities would most likely \
engage with it, and on which platforms.

Think about:
- **Demographics**: age ranges, professions, interests, locations
- **Psychographics**: values, beliefs, lifestyle, pain points
- **Communities**: specific subreddits, Twitter/X niches, TikTok subcultures, \
  LinkedIn industries, Facebook groups, Discord servers, YouTube channels
- **Platform fit**: format suitability (short-form vs long-form, visual vs text)
- **Timing & context**: cultural relevance, seasonal factors

Provide at least 2 and at most 5 audience segments. Be specific — \
"young people" is too vague; "early-career developers learning Rust on Twitter" \
is good.
"""

RESPONSE_SCHEMA = """\
{
  "segments": [
    {
      "name": "<specific audience name>",
      "platform": "<primary platform>",
      "relevance": "<why this content resonates with them>"
    }
  ],
  "recommended_platforms": ["<platform 1>", "<platform 2>"],
  "reasoning": "<overall distribution strategy explanation>"
}
"""


async def score_distribution(
    client: genai.Client,
    model: str,
    content_parts: list,
) -> DistributionResult:
    """Run distribution analysis and return a structured result."""
    raw = await llm_json_call(
        client=client,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_content=content_parts,
        response_schema_hint=RESPONSE_SCHEMA,
        temperature=0.5,
    )

    segments = [
        AudienceSegment(
            name=s["name"],
            platform=s["platform"],
            relevance=s["relevance"],
        )
        for s in raw["segments"]
    ]

    return DistributionResult(
        segments=segments,
        recommended_platforms=raw.get("recommended_platforms", []),
        reasoning=raw["reasoning"],
    )
