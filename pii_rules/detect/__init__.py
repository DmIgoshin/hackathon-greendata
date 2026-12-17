"""Level-1 detectors of personal data and secrets."""
from ..spans import Span
from .engine import detect

__all__ = ["Span", "detect"]
