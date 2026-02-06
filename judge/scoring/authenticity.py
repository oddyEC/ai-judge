"""Authenticity scorer – predicts AI-generated vs human-generated content."""

from __future__ import annotations

from typing import Any

from google import genai

from judge.models import AuthenticityLabel, AuthenticityResult
from judge.scoring.llm_helpers import llm_json_call


SYSTEM_PROMPT = """\
You are an expert content forensics analyst specializing in detecting \
AI-generated content. You analyze both text and visual content.

For TEXT, consider these signals:
- Uniformity of sentence length and structure (AI tends to be very even)
- Vocabulary diversity and word choice patterns
- Presence of hedging language, filler, and "AI-isms" (e.g. "delve", "landscape", "crucial")
- Repetitive transitional phrases
- Emotional flatness or artificially inserted emotion
- Factual specificity vs vague generalities
- Formatting patterns (AI often over-uses bullet points and headers)
- Entropy and information density

For VIDEO, consider these visual signals:
- Consistency of lighting and shadows across frames
- Temporal coherence (do objects/faces morph between frames?)
- Texture and detail quality (AI struggles with hands, text, fine patterns)
- Visual artifacts: warping, blurring at edges, strange reflections
- Production style: does it look like phone footage, professional, or synthetic?
- Text overlays: clean and consistent (human editor) vs oddly placed

Be calibrated: real-world content varies hugely. Lean toward honest uncertainty \
when signals are mixed.
"""

RESPONSE_SCHEMA = """\
{
  "label": "ai-generated" | "human-generated" | "mixed",
  "confidence": <float 0-1>,
  "reasoning": "<concise paragraph explaining the decision>",
  "signals": ["<signal 1>", "<signal 2>", ...]
}
"""


async def score_authenticity(
    client: genai.Client,
    model: str,
    content_parts: list,
) -> AuthenticityResult:
    """Run authenticity analysis and return a structured result."""
    raw = await llm_json_call(
        client=client,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_content=content_parts,
        response_schema_hint=RESPONSE_SCHEMA,
        temperature=0.2,
    )

    return AuthenticityResult(
        label=AuthenticityLabel(raw["label"]),
        confidence=float(raw["confidence"]),
        reasoning=raw["reasoning"],
        signals=raw.get("signals", []),
    )
