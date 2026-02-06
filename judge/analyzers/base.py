"""Base interface for content analyzers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseAnalyzer(ABC):
    """Every analyzer converts raw content into a structured feature dict
    that downstream scoring modules can consume."""

    @abstractmethod
    async def analyze(self, content: Any) -> dict:
        """Return a dict of extracted features.

        The exact keys depend on the content type, but at minimum should include:
          - "description": str   – what the content is about
          - "raw_text": str      – textual representation (transcript / body)
          - "metadata": dict     – any extra structural metadata
        """
        ...
