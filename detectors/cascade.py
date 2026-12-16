"""Каскад детекторов текста: справочник регулярок → правила уровня 1 → GLiNER на свободные места.

Спан следующего источника добавляется, только если он не пересекается с уже принятыми спанами
того же класса. Для ФИО строже: спан GLiNER с фамилией, именем или отчеством отбрасывается, если
он пересекается с любой частью ФИО, найденной раньше. Иначе одно слово получает два класса,
например ИМЯ от правил и ФАМИЛИЯ от GLiNER. Это правило дало +0,005 на val и +0,006 на test.
Замер на test датасета v2 вживую (bench/eval_cascade.py): 0,843 по метрике заказчика.
"""
from __future__ import annotations

from . import regex_reference

SOURCES = ("regex", "rules", "gliner")


FIO = {"ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"}


def _merge(acc, new, source, fio_strict=False):
    for s, e, c, p in new:
        if any(c == a[2] and s < a[1] and a[0] < e for a in acc):
            continue
        if fio_strict and c in FIO and any(a[2] in FIO and s < a[1] and a[0] < e for a in acc):
            continue
        acc.append((s, e, c, p, source))


def find(text: str, use=SOURCES, adapter=None) -> list[dict]:
    """Сущности текста: [{start, end, type, confidence, source}], отсортированы по start."""
    acc: list[tuple] = []
    if "regex" in use:
        _merge(acc, [(s, e, c, 1.0) for s, e, c in regex_reference.find(text)], "regex")
    if "rules" in use:
        from pii_rules.greendata import find as rules_find
        _merge(acc, [(s, e, c, 1.0) for s, e, c in rules_find(text)], "rules")
    if "gliner" in use:
        from .gliner import find as gliner_find
        _merge(acc, gliner_find(text, adapter=adapter), "gliner", fio_strict=True)
    acc.sort()
    return [{"start": s, "end": e, "type": c, "confidence": p, "source": src} for s, e, c, p, src in acc]
