"""Каскад детекторов текста: справочник регулярок → правила уровня 1 → GLiNER на свободные места.

Спан следующего источника добавляется, только если он не пересекается с уже принятыми спанами
того же класса. Для ФИО строже: спан GLiNER с фамилией, именем или отчеством отбрасывается, если
он пересекается с любой частью ФИО, найденной раньше. Иначе одно слово получает два класса,
например ИМЯ от правил и ФАМИЛИЯ от GLiNER.
"""
from __future__ import annotations

import re

from . import regex_reference
from . import field_rules

SOURCES = ("regex", "rules", "gliner", "mentions", "fields")

BIRTH_CONTEXT = re.compile(
    r'(?i)(?:дата|дату|датой|дате|даты|день|дня|дню|днём)\s+'
    r'(?:моего\s+|своего\s+|вашего\s+|твоего\s+)?рождения|'
    r'год[а]?\s+рождения|родил(?:ся|ась|ись)|родивш\w*|'
    r'появил(?:ся|ась)\s+на\s+свет|date_?of_?birth|birth_?date|birthday|\bdob\b')

FIO = {"ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"}


def _merge(acc, new, source, fio_strict=False):
    for s, e, c, p in new:
        if any(c == a[2] and s < a[1] and a[0] < e for a in acc):
            continue
        if fio_strict and c in FIO and any(a[2] in FIO and s < a[1] and a[0] < e for a in acc):
            continue
        acc.append((s, e, c, p, source))


def _merge_fields(acc, new):
    for s, e, c, p in new:
        acc[:] = [a for a in acc if not (s < a[1] and a[0] < e)]
        acc.append((s, e, c, p, 'fields'))


def _merge_mentions(acc, new):
    """Принять кандидатов сплошного текста, заменив более короткие рамки того же класса."""
    for s, e, c, p in new:
        acc[:] = [a for a in acc if not (a[2] == c and s <= a[0] and a[1] <= e)]
    _merge(acc, new, 'mentions')


def _only_field_headers(value):
    parts = [part for part in re.split(r'[\r\n]+', value) if part.strip()]
    return bool(parts) and all(
        field_rules._norm(part) in field_rules.HEADERS for part in parts
    )


def _context_ok(text, s, e, cls, source=None):
    value = text[s:e]
    if field_rules._norm(value) in field_rules.HEADERS:
        return False
    if _only_field_headers(value):
        return False
    if cls == 'ЛОГИН':
        if '@' in value or '://' in value or any(ch.isspace() for ch in value):
            return False
        if not regex_reference.LOGIN_RE.fullmatch(value):
            return False
        return value.lower() not in regex_reference.LOGIN_STOP
    if cls == 'ДАТА_РОЖДЕНИЯ':
        if source == 'fields':
            return True
        return bool(BIRTH_CONTEXT.search(text[max(0, s - 80):s]))
    if cls == 'ОГРН':
        digits = regex_reference.digits(value)
        if len(digits) == 13:
            return regex_reference.ogrn13_ok(digits)
        return False
    return True


def find(text: str, use=SOURCES, adapter=None, page=None) -> list[dict]:
    """Сущности текста со смещениями и источником. page включает источник fields."""
    acc: list[tuple] = []
    if "regex" in use:
        _merge(acc, [(s, e, c, 1.0) for s, e, c in regex_reference.find(text)], "regex")
    if "rules" in use:
        from pii_rules.greendata import find as rules_find
        _merge(acc, [(s, e, c, 1.0) for s, e, c in rules_find(text)], "rules")
    if "gliner" in use:
        from .gliner import find as gliner_find
        _merge(acc, gliner_find(text, adapter=adapter), "gliner", fio_strict=True)
    if "mentions" in use and page is not None:
        from .mention_rules import find as mention_find
        _merge_mentions(acc, mention_find(text, page))
    if "fields" in use and page is not None:
        _merge_fields(acc, field_rules.find(text, page))
    acc = [ent for ent in acc if _context_ok(text, ent[0], ent[1], ent[2], ent[4])]
    acc.sort()
    return [{"start": s, "end": e, "type": c, "confidence": p, "source": src} for s, e, c, p, src in acc]
