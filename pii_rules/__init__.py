"""Правила уровня 1: ПДн и секреты по формату, контрольным суммам и подписям полей, ФИО и адреса через Natasha."""
from .detect import detect
from .spans import Span

__all__ = ["detect", "Span"]
