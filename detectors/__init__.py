"""Детекторы ПДн в тексте: справочник регулярок, правила уровня 1 (pii_rules), GLiNER и их каскад."""
from .cascade import find

__all__ = ["find"]
