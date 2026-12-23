"""Optional lightweight CRNN tie-breaker adapter for tight ROI crops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class CRNNResult:
    available: bool
    text: str | None = None
    confidence: float = 0.0


class CRNNCrossChecker:
    """Cleanly degrades to available=False if no CRNN checkpoint is present."""

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.available = bool(self.checkpoint_path and self.checkpoint_path.exists())

    def predict_crop(self, crop_png_bytes: bytes) -> CRNNResult:
        if not self.available:
            return CRNNResult(available=False, text=None, confidence=0.0)
        # Placeholder for actual CRNN inference when checkpoint is provided
        return CRNNResult(available=True, text="", confidence=0.0)
