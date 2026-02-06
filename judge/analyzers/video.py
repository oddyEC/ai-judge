"""Video content analyzer – extracts frames and visual metadata."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from judge.analyzers.base import BaseAnalyzer
from judge.utils.video import download_video, extract_frames, get_video_metadata


class VideoAnalyzer(BaseAnalyzer):
    """Extracts visual frames and metadata from video content.

    Supports two input modes:
      • A local file path (str or Path)
      • A public URL (str starting with http)
    """

    def __init__(self, max_frames: int = 8) -> None:
        self.max_frames = max_frames

    async def analyze(self, content: str | Path) -> dict[str, Any]:
        """Analyze a video file or URL.

        Returns:
            dict with keys: description, frames, metadata
        """
        video_path = await self._resolve_path(content)

        try:
            metadata = get_video_metadata(video_path)
            frames = extract_frames(video_path, max_frames=self.max_frames)
        finally:
            # Clean up downloaded temp files
            if self._is_url(content):
                try:
                    os.unlink(video_path)
                except OSError:
                    pass

        return {
            "description": (
                f"Video ({metadata['duration_sec']}s, {metadata['width']}x{metadata['height']}, "
                f"{metadata['fps']} fps, {len(frames)} sampled frames)"
            ),
            "frames": frames,
            "metadata": metadata,
        }

    # ── helpers ────────────────────────────────────────────────────────────

    async def _resolve_path(self, content: str | Path) -> Path:
        if self._is_url(content):
            return await download_video(str(content))
        path = Path(content)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")
        return path

    @staticmethod
    def _is_url(content: Any) -> bool:
        return isinstance(content, str) and content.startswith(("http://", "https://"))
