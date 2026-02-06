"""Video processing utilities – frame extraction, thumbnailing, etc."""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import httpx


async def download_video(url: str, timeout: float = 120.0) -> Path:
    """Download a video from *url* to a temp file and return its path."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    suffix = _guess_extension(url, resp.headers.get("content-type", ""))
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(resp.content)
    tmp.close()
    return Path(tmp.name)


def extract_frames(
    video_path: str | Path,
    max_frames: int = 8,
) -> list[dict]:
    """Sample up to *max_frames* evenly-spaced frames from a video file.

    Returns a list of dicts, each containing:
      - "index": int              – frame position
      - "timestamp_sec": float    – timestamp in seconds
      - "base64_jpeg": str        – base64-encoded JPEG of the frame
      - "width": int
      - "height": int
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration_sec = total_frames / fps

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video has no frames.")

    # Pick evenly-spaced frame indices
    step = max(total_frames // max_frames, 1)
    indices = list(range(0, total_frames, step))[:max_frames]

    frames: list[dict] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue

        # Resize to max 512px on longest side for token efficiency
        frame = _resize(frame, max_side=512)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(buf.tobytes()).decode()
        h, w = frame.shape[:2]

        frames.append(
            {
                "index": idx,
                "timestamp_sec": round(idx / fps, 2),
                "base64_jpeg": b64,
                "width": w,
                "height": h,
            }
        )

    cap.release()
    return frames


def get_video_metadata(video_path: str | Path) -> dict:
    """Return basic metadata about a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps
    cap.release()

    return {
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "duration_sec": round(duration_sec, 2),
        "width": width,
        "height": height,
        "aspect_ratio": f"{width}:{height}",
    }


# ── internal helpers ──────────────────────────────────────────────────────────


def _resize(frame, max_side: int = 512):
    """Resize frame so its longest side is at most *max_side* pixels."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame
    scale = max_side / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _guess_extension(url: str, content_type: str) -> str:
    ct_map = {
        "video/mp4": ".mp4",
        "video/webm": ".webm",
        "video/quicktime": ".mov",
        "video/x-msvideo": ".avi",
    }
    for ct, ext in ct_map.items():
        if ct in content_type:
            return ext
    # Fallback: try to pull from URL
    path = url.split("?")[0]
    for ext in (".mp4", ".webm", ".mov", ".avi", ".mkv"):
        if path.endswith(ext):
            return ext
    return ".mp4"
