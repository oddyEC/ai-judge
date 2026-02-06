"""Shared LLM interaction helpers used by all scoring modules."""

from __future__ import annotations

import base64
import json
from typing import Any

from google import genai
from google.genai import types


async def llm_json_call(
    client: genai.Client,
    model: str,
    system_prompt: str,
    user_content: list[types.Part],
    response_schema_hint: str,
    temperature: float = 0.3,
) -> dict:
    """Call Google Gemini and parse a JSON response.

    Args:
        client: Google GenAI client.
        model: Model name (e.g. "gemini-2.0-flash").
        system_prompt: System-level instruction.
        user_content: List of genai Part objects (text / inline images).
        response_schema_hint: A description of the expected JSON shape appended
            to the system prompt so the model knows what to produce.
        temperature: Sampling temperature.

    Returns:
        Parsed JSON dict from the model's response.
    """
    full_system = (
        f"{system_prompt}\n\n"
        f"You MUST respond with valid JSON and nothing else.\n"
        f"Expected JSON schema:\n{response_schema_hint}"
    )

    response = await client.aio.models.generate_content(
        model=model,
        contents=user_content,
        config=types.GenerateContentConfig(
            system_instruction=full_system,
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )

    text = response.text.strip()
    return json.loads(text)


def build_text_content_parts(
    raw_text: str,
    metadata: dict[str, Any],
) -> list[types.Part]:
    """Build a content-parts list for text analysis."""
    meta_str = json.dumps(metadata, indent=2)
    return [
        types.Part.from_text(
            text=(
                f"=== CONTENT TO EVALUATE ===\n{raw_text}\n\n"
                f"=== EXTRACTED METADATA ===\n{meta_str}"
            ),
        )
    ]


def build_video_content_parts(
    frames: list[dict],
    metadata: dict[str, Any],
    description: str,
) -> list[types.Part]:
    """Build a content-parts list for video analysis (text + inline images)."""
    parts: list[types.Part] = [
        types.Part.from_text(
            text=(
                f"=== VIDEO DESCRIPTION ===\n{description}\n\n"
                f"=== VIDEO METADATA ===\n{json.dumps(metadata, indent=2)}\n\n"
                f"Below are {len(frames)} evenly-sampled frames from the video. "
                f"Analyze the visual content, style, text overlays, production quality, "
                f"and any other observable signals."
            ),
        )
    ]

    for i, frame in enumerate(frames):
        parts.append(
            types.Part.from_text(
                text=f"Frame {i+1} (t={frame['timestamp_sec']}s):",
            )
        )
        parts.append(
            types.Part.from_bytes(
                data=base64.b64decode(frame["base64_jpeg"]),
                mime_type="image/jpeg",
            )
        )

    return parts
