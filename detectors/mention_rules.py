"""Кандидаты из сплошного текста страницы по словарям и морфологии.

Источник дополняет `fields` и ищет не пары подпись-значение, а упоминания
в тексте: организационно-правовые формы с названием в кавычках, страны, города,
муниципальные образования, элементы адреса и должности в начале строки. Словари
собраны из ОКОПФ, ОКСМ, ГАР и ОКПДТР, формы слов строятся через
pymorphy3. Совпадение ищется по нормализованным токенам, смещения и координаты
берутся из исходного текста.

Для OCR латинские двойники заменяются кириллицей только в копии строки. Длина
строки сохраняется, поэтому найденные смещения применимы к исходному тексту.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pymorphy3

from . import field_rules

HERE = Path(__file__).resolve().parent
DATA = HERE / 'mention_lexicon.json'

WORD_RE = re.compile(r'[A-Za-zА-Яа-яЁё]+')

# Двойники, которые часто встречаются в OCR-выводе Tesseract. Замена не меняет длину строки.
LOOKALIKE = str.maketrans({
    'A': 'А', 'B': 'В', 'C': 'С', 'E': 'Е', 'H': 'Н', 'K': 'К', 'M': 'М',
    'O': 'О', 'P': 'Р', 'T': 'Т', 'X': 'Х', 'Y': 'У',
    'a': 'а', 'c': 'с', 'e': 'е', 'h': 'н', 'k': 'к', 'm': 'м',
    'o': 'о', 'p': 'р', 't': 'т', 'x': 'х', 'y': 'у',
})

ADDRESS_ANCHOR = re.compile(
    r'(?i)(?:\bул\.?|улиц\w*|пр-т|проспект\w*|переул\w*|проезд\w*|шоссе|'
    r'набережн\w*|бульвар\w*|площад\w*|помещени\w*|квартир\w*|'
    r'дом\b|д\.\s*\d|кв\.\s*\d|адрес\w*|почтов\w*\s+индекс|индекс\b)'
)
INDEX_RE = re.compile(r'(?<!\d)\d{6}(?!\d)')
HOUSE_WORDS = ('дом', 'д', 'корпус', 'корп', 'кор', 'строение', 'стр', 'квартира',
               'кв', 'помещение', 'помещ', 'пом', 'офис', 'оф', 'комната', 'комн',
               'литера', 'лит')
HOUSE_UNIT = '(?:' + '|'.join(HOUSE_WORDS) + ')'
HOUSE_TAIL_UNIT = '(?:' + '|'.join(HOUSE_WORDS + ('к',)) + ')'
HOUSE_RE = re.compile(
    r'(?i)(?<![А-Яа-яA-Za-zЁё])' + HOUSE_UNIT
    + r'\s*\.?\s*\d+[А-Яа-яA-Za-zЁё]?(?:/\d+[А-Яа-яA-Za-zЁё]?)?'
    + r'(?:[ \t]*[,;]?[ \t\r\n]*' + HOUSE_TAIL_UNIT
    + r'\s*\.?\s*\d+[А-Яа-яA-Za-zЁё]?(?:/\d+[А-Яа-яA-Za-zЁё]?)?){0,5}'
)
MUNICIPAL_RE = re.compile(
    r'(?i)(?:(?:вн\s*\.?\s*тер\s*\.?\s*г\s*\.?\s+)?'
    r'(?:муниципальн\w+\s+(?:округ\w*|район\w*)|'
    r'городск\w+\s+округ\w*|сельск\w+\s+поселени\w*|'
    r'городск\w+\s+поселени\w*))'
)
MUNICIPAL_NAME_RE = re.compile(r'[А-ЯЁ][а-яёА-ЯЁ-]+(?:\s+[А-ЯЁ][а-яёА-ЯЁ-]+){0,2}')
ORG_TAIL = ('организация', 'предприятие', 'учреждение', 'компания', 'общество',
            'фирма', 'филиал', 'подразделение')
CONTEXT_COUNTRY = re.compile(
    r'(?i)(?:гражданств\w*|страна проживания|страна|государств\w*|место рождения)'
)
ADJECTIVE_END = re.compile(r'(?:ой|ый|ий|ая|ое|ие|ых|им)$')
FIO_LINE = re.compile(
    r'^\s*(?:[А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+){2}|'
    r'[А-ЯЁ][а-яё-]+\s+[А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ]\.\s*[А-ЯЁ]\.)?|'
    r'[А-ЯЁ][а-яё-]+\s+[А-ЯЁ]\.\s*[А-ЯЁ]\.)\s*$'
)


def _is_russia_entry(forms_set):
    first = forms_set[0]
    return bool(
        {'российская', 'российской', 'российскую', 'российское', 'российские'} & set(first)
        and len(forms_set) == 2
        and {'федерация', 'федерации', 'федерацию', 'федерацией'} & set(forms_set[1])
    )


def _index(entries):
    out = defaultdict(list)
    for sets, cls in entries:
        for form in sets[0]:
            out[form].append((sets, cls))
    return out


@lru_cache(maxsize=1)
def _lexicon():
    raw = json.loads(DATA.read_text(encoding='utf-8'))
    morph = pymorphy3.MorphAnalyzer()

    def forms(word):
        out = {word}
        for parsed in morph.parse(word)[:2]:
            for item in parsed.lexeme:
                out.add(item.word.lower().replace('ё', 'е'))
        return frozenset(out)

    def tokens(text):
        return WORD_RE.findall(text.lower().replace('ё', 'е'))

    def entries(phrases, cls):
        out = []
        for phrase in phrases:
            words = tokens(phrase)
            if words:
                out.append((tuple(forms(word) for word in words), cls))
        return out

    countries = entries(raw['countries'], 'СТРАНА')
    russia_full = [item for item in countries if _is_russia_entry(item[0])]
    others = [item for item in countries if item not in russia_full]
    others.append(((frozenset({'рф'}),), 'СТРАНА'))
    head_forms = set()
    for head in raw['position_heads']:
        head_forms.update(forms(head))
    tail_forms = set()
    for word in ORG_TAIL:
        tail_forms.update(forms(word))
    return {
        'legal': _index(entries(raw['legal_forms'], 'ОРГАНИЗАЦИЯ')),
        'city': _index(entries(raw['cities'], 'ГОРОД')),
        'region': _index(entries(raw['regions'], 'МЕСТОПОЛОЖЕНИЕ')),
        'country_any': _index(russia_full),
        'country_context': _index(others),
        'position_heads': frozenset(head_forms),
        'org_tail': frozenset(tail_forms),
    }


def _tokens(text, ocr):
    result = []
    for match in WORD_RE.finditer(text):
        value = match.group(0).translate(LOOKALIKE) if ocr else match.group(0)
        result.append({
            'start': match.start(), 'end': match.end(),
            'low': value.lower().replace('ё', 'е'),
        })
    return result


def _match(tokens, index):
    out = []
    n = len(tokens)
    for i, token in enumerate(tokens):
        for sets, cls in index.get(token['low'], ()):
            length = len(sets)
            if i + length > n:
                continue
            if all(tokens[i + j]['low'] in sets[j] for j in range(1, length)):
                out.append((tokens[i]['start'], tokens[i + length - 1]['end'], cls))
    return out


def _match_range(tokens, index, start, end):
    subset = [token for token in tokens if start <= token['start'] < end]
    return _match(subset, index)


def _address_line_ids(lines):
    anchors = []
    for idx, line in enumerate(lines):
        text = line['text'].lower().replace('ё', 'е')
        if ADDRESS_ANCHOR.search(text) or INDEX_RE.search(text):
            anchors.append(idx)
    result = set()
    for idx in anchors:
        for j in range(max(0, idx - 5), min(len(lines), idx + 6)):
            if len(lines[j]['text']) <= 140:
                result.add(j)
    return result


def _line_at(lines, pos):
    for idx, line in enumerate(lines):
        if line['start'] <= pos < line['end']:
            return idx
    return None


def _has_street_prefix(text, start):
    before = text[max(0, start - 24):start].lower()
    return bool(re.search(
        r'(?:ул\.?|улиц\w*|пр-т|проспект\w*|переул\w*|пер\.?|проезд\w*|'
        r'шоссе|набережн\w*|бульвар\w*|б-р|площад\w*|пл\.?)\s*$', before))


def _org_candidates(text, tokens, index):
    out = []
    for start, end, cls in _match(tokens, index):
        pos = end
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text) and text[pos] in '«"“„':
            close = {'«': '»', '"': '"', '“': '”', '„': '“'}[text[pos]]
            stop = text.find(close, pos + 1)
            if stop != -1:
                out.append((start, stop + 1, cls))
    return out


def _position_candidates(line, heads, tail_forms):
    chunk = line['text']
    if not chunk or len(chunk) > 120:
        return []
    lead = re.match(r'[^,.;:()]+', chunk)
    if lead is None:
        return []
    phrase = lead.group(0).strip()
    words = WORD_RE.findall(phrase)
    if not words:
        return []
    low = [word.lower().replace('ё', 'е') for word in words]
    if low[0] not in heads and (len(low) < 2 or low[1] not in heads):
        return []
    cut = min(len(words), 5)
    for i in range(1, cut):
        if low[i] in tail_forms:
            cut = i
            if cut > 1 and ADJECTIVE_END.search(low[cut - 1]):
                cut -= 1
            break
    if cut <= 0:
        return []
    matches = list(WORD_RE.finditer(phrase))
    start = line['start'] + matches[0].start()
    end = line['start'] + matches[cut - 1].end()
    return [(start, end, 'ДОЛЖНОСТЬ')]


def find(text, page):
    """Вернуть кандидатов сплошного текста как (start, end, класс, уверенность)."""
    if not page:
        return []
    lex = _lexicon()
    ocr = 'ocr' in str(page.get('route', ''))
    tokens = _tokens(text, ocr)
    lines = field_rules._lines(page, text)
    addr_ids = _address_line_ids(lines)
    structured = bool(field_rules.find(text, page))
    found = []

    for start, end, cls in _org_candidates(text, tokens, lex['legal']):
        found.append((start, end, cls, 0.95))

    # Полное название Российской Федерации принимается в основном тексте.
    # Короткие формы и другие страны проверяются в адресном блоке или рядом
    # с явным словом «гражданство».
    for start, end, cls in _match(tokens, lex['country_any']):
        found.append((start, end, cls, 0.95))
    for start, end, cls in _match(tokens, lex['country_context']):
        if CONTEXT_COUNTRY.search(text[max(0, start - 60):start]):
            found.append((start, end, cls, 0.9))

    # Адресные правила нужны там, где источник fields не нашел размеченных
    # полей. На анкетах он уже покрывает индекс, город, улицу и дом, а словарь
    # поверх формы давал бы ложные совпадения с фамилиями и названиями улиц.
    if not structured:
        for idx in addr_ids:
            line = lines[idx]
            for start, end, cls in _match_range(
                    tokens, lex['country_context'], line['start'], line['end']):
                found.append((start, end, cls, 0.9))

        core_ids = set()
        for idx in addr_ids:
            line = lines[idx]
            if ADDRESS_ANCHOR.search(line['text'].lower().replace('ё', 'е')):
                core_ids.add(idx)
            for index in (lex['city'], lex['region']):
                if _match_range(tokens, index, line['start'], line['end']):
                    core_ids.add(idx)
                    break

        for idx in addr_ids:
            line = lines[idx]
            for index in (lex['city'], lex['region']):
                for start, end, cls in _match_range(
                        tokens, index, line['start'], line['end']):
                    if cls == 'ГОРОД' and _has_street_prefix(text, start):
                        continue
                    found.append((start, end, cls, 0.9))
            if not (idx in core_ids or idx - 1 in core_ids or idx + 1 in core_ids):
                continue
            for match in INDEX_RE.finditer(text[line['start']:line['end']]):
                found.append((line['start'] + match.start(), line['start'] + match.end(),
                              'ИНДЕКС', 0.9))

        for match in MUNICIPAL_RE.finditer(text):
            line_idx = _line_at(lines, match.start())
            if line_idx is None or line_idx not in addr_ids:
                continue
            found.append((match.start(), match.end(), 'МЕСТОПОЛОЖЕНИЕ', 0.9))
            pos = match.end()
            while pos < len(text) and (text[pos].isspace() or text[pos] == ','):
                pos += 1
            name = MUNICIPAL_NAME_RE.match(text, pos)
            if name and _line_at(lines, name.start()) in addr_ids:
                found.append((name.start(), name.end(), 'МЕСТОПОЛОЖЕНИЕ', 0.85))

        house_text = text.translate(LOOKALIKE) if ocr else text
        for match in HOUSE_RE.finditer(house_text):
            found.append((match.start(), match.end(), 'ДОМ_КВАРТИРА', 0.9))

    signature_ids = set()
    for idx, line in enumerate(lines):
        if FIO_LINE.match(line['text']):
            for j in range(max(0, idx - 1), min(len(lines), idx + 4)):
                signature_ids.add(j)
    for idx in signature_ids:
        line = lines[idx]
        for start, end, cls in _position_candidates(
                line, lex['position_heads'], lex['org_tail']):
            found.append((start, end, cls, 0.8))

    dedup = {}
    for start, end, cls, conf in found:
        key = (start, end, cls)
        dedup[key] = max(dedup.get(key, 0.0), conf)
    items = sorted(((s, e, c, p) for (s, e, c), p in dedup.items()),
                   key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    result = []
    for s, e, cls, conf in items:
        if any(c2 == cls and s2 <= s and e <= e2 and (s2, e2) != (s, e)
               for s2, e2, c2, _ in items):
            continue
        result.append((s, e, cls, conf))
    return result
