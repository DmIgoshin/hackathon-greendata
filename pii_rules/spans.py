"""Span: a detected fragment of the original string."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Span:
    """Half-open range ``text[start:end]`` with a type and the detector that found it.

    ``meta`` is excluded from comparison and hashing so the dataclass stays hashable.
    """

    start: int
    end: int
    type: str
    text: str
    source: str
    score: float = 1.0
    meta: dict | None = field(default=None, compare=False, hash=False)
