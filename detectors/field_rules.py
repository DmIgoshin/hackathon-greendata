"""Значения полей форм, которые не удается взять локальным контекстом строки."""
from __future__ import annotations

import re
from collections import defaultdict


MONTHS = (
    'января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря'
)

DATE = re.compile(
    r'(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{4}|'
    rf'\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})'
)
SERIES = re.compile(r'\d{2}\s*[-‐‑–]?\s*\d{2}')
PASSPORT_NUMBER = re.compile(r'\d{3}\s*[-‐‑–]?\s*\d{3}')
PIN = re.compile(r'\d{4}')
CVV = re.compile(r'\d{3}')
CARD_EXPIRY = re.compile(r'(?:0[1-9]|1[0-2])\s*/\s*\d{2,4}')
VU_SERIES = re.compile(r'\d{2}\s*[А-ЯЁ]{2}')
VU_NUMBER = re.compile(r'\d{6}')
SNILS_NUMBER = re.compile(r'\d{3}\s?\d{3}\s?\d{3}\s?\d{2}')
BIK_NUMBER = re.compile(r'\d{9}')
ACCOUNT_NUMBER = re.compile(r'\d{20}')
PTS_NUMBER = re.compile(r'(?:\d{2}\s*[A-Za-zА-Яа-яЁё]{2}\s*\d{6}|\d{15})')
SWIFT_CODE = re.compile(r'[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?')
ESP_NUMBER = re.compile(r'\d{3}\s*[-‐‑–]\s*\d{10}')
SHORT_TEXT = re.compile(r'[А-Яа-яЁё][А-Яа-яЁё \-]{2,60}')
WIDE_TEXT = re.compile(r'.{3,80}')
ISSUER_TEXT = re.compile(r'.{5,150}')
HOUSE_TEXT = re.compile(r'.*\d.*')
LOGIN_VALUE = re.compile(r'[A-Za-z0-9_.-]{2,64}')
SECRET_VALUE = re.compile(r'.{4,100}')
URL_VALUE = re.compile(r'(?:https?://|www\.).+')
STREET = re.compile(
    r'(?i).*(?:ул\.|улица\b|пр-т|проспект\b|ш\.|шоссе\b|пер\.|переулок\b|'
    r'наб\.|набережная\b|бул\.|бульвар\b|проезд\b|площадь\b|пл\.|б-р|алл\.|туп\.).*'
)
REGION = re.compile(
    r'(?i)(?:[А-ЯЁ][а-яё-]+\s+(?:область|край)|'
    r'(?:Республика|Респ\.)\s+[А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+)?|'
    r'Санкт-Петербург|Москва|Севастополь)'
)

_DATE_LABELS = (r'дата\s+рождения', r'родил(?:ся|ась)\s*/\s*родил(?:ся|ась)')
_PASSPORT_SERIES_LABELS = (r'серия\s+паспорта',)
_PASSPORT_NUMBER_LABELS = (r'номер\s+паспорта',)
_PIN_LABELS = (r'пин(?:\s+[-‐‑–]?\s*код|\s+карты)?',)
_CVV_LABELS = (r'код\s+безопасности(?:\s+карты)?', r'CVV(?:\s*/\s*CVC)?')
_CARD_EXPIRY_LABELS = (
    r'срок\s+действия(?:\s+карты)?', r'действительна\s+до', r'expiry',
)
_VU_SERIES_LABELS = (
    r'серия\s+ВУ', r'водительское\s+удостоверение\s*,\s*серия',
)
_VU_NUMBER_LABELS = (
    r'номер\s+ВУ', r'водительское\s+удостоверение\s*,\s*номер',
)
_CITY_LABELS = (r'насел[её]нный\s+пункт(?!\s+рождения)',)
_REGION_LABELS = (r'регион', r'субъект\s*/\s*район')
_BIRTH_PLACE_LABELS = (
    r'место\s+рождения', r'насел[её]нный\s+пункт\s+рождения',
)
_STREET_LABELS = (r'улица(?:\s*/\s*проезд)?',)

LABEL_RULES = (
    ('ДАТА_РОЖДЕНИЯ', _DATE_LABELS, DATE),
    ('ПАСПОРТ_СЕРИЯ', _PASSPORT_SERIES_LABELS, SERIES),
    ('ПАСПОРТ_НОМЕР', _PASSPORT_NUMBER_LABELS, PASSPORT_NUMBER),
    ('КАРТА_PIN', _PIN_LABELS, PIN),
    ('КАРТА_CVV', _CVV_LABELS, CVV),
    ('КАРТА_СРОК', _CARD_EXPIRY_LABELS, CARD_EXPIRY),
    ('ВУ_СЕРИЯ', _VU_SERIES_LABELS, VU_SERIES),
    ('ВУ_НОМЕР', _VU_NUMBER_LABELS, VU_NUMBER),
    ('ГОРОД', _CITY_LABELS, None),
    ('МЕСТОПОЛОЖЕНИЕ', _REGION_LABELS, REGION),
    ('МЕСТО_РОЖДЕНИЯ', _BIRTH_PLACE_LABELS, None),
    ('УЛИЦА', _STREET_LABELS, STREET),
    ('СНИЛС', (r'снилс', r'страховой\s+номер'), SNILS_NUMBER),
    ('ДОЛЖНОСТЬ', (r'должность(?:\s+по\s+договору)?',), SHORT_TEXT),
    ('ОТРАСЛЬ', (r'отрасль', r'сфера\s+деятельности'), SHORT_TEXT),
    ('БАНК', (r'банк', r'кредитная\s+организация'), WIDE_TEXT),
    ('БИК', (r'бик',), BIK_NUMBER),
    ('КОРР_СЧЕТ', (
        r'корсч[её]т', r'корреспондентский\s+сч[её]т', r'корр\.\s*сч[её]т',
    ), ACCOUNT_NUMBER),
    ('РАСЧЕТНЫЙ_СЧЕТ', (
        r'расч[её]тный\s+сч[её]т', r'р\s*/\s*с',
    ), ACCOUNT_NUMBER),
    ('СЧЕТ', (
        r'сч[её]т\s+физического\s+лица', r'сч[её]т\s+физлица',
        r'личный\s+банковский\s+сч[её]т',
    ), ACCOUNT_NUMBER),
    ('SWIFT', (r'код\s+swift', r'swift', r'bic'), SWIFT_CODE),
    ('ЭСП', (r'номер\s+эсп', r'эсп'), ESP_NUMBER),
    ('ПТС', (r'номер\s+птс', r'птс'), PTS_NUMBER),
    ('ПАСПОРТ_КЕМ_ВЫДАН', (r'паспорт\s+выдан', r'кем\s+выдан'), ISSUER_TEXT),
    ('ДОМ_КВАРТИРА', (
        r'дом\s+и\s+квартира', r'дом\s*,\s*корпус\s*,\s*помещение',
    ), HOUSE_TEXT),
    ('ЛОГИН', (r'логин', r'уч[её]тная\s+запись'), LOGIN_VALUE),
    ('ПАРОЛЬ', (r'пароль',), SECRET_VALUE),
    ('URL', (r'сайт',), URL_VALUE),
)

TEXT_RULES = (
    ('ВУ_НОМЕР', re.compile(
        r'(?i)водительское\s+удостоверение\s*,\s*номер\s*[—–:-]?\s*(?P<v>\d{6})(?!\d)'
    )),
    ('ВУ_СЕРИЯ', re.compile(
        r'(?i)водительское\s+удостоверение\s*,\s*серия\s*:\s*(?P<v>\d{2}\s*[А-ЯЁ]{2})'
    )),
    ('ГЕОЛОКАЦИЯ', re.compile(
        r'(?<![\d.])(?P<v>\d{1,2}[.,]\d{3,}\s*[,;]\s*\d{1,3}[.,]\d{3,})(?![\d.])'
    )),
)

HEADER_TEXTS = (
    'Фамилия', 'Имя', 'Отчество', 'Дата рождения', 'Родился', 'Родилась',
    'Родился / родилась',
    'Место рождения', 'СНИЛС', 'Страховой номер', 'ИНН', 'ИНН физического лица',
    'ИНН юрлица', 'ОГРН', 'Гражданство', 'Страна', 'Регион', 'Субъект / район',
    'Индекс', 'Почтовый индекс', 'Город', 'Населённый пункт',
    'Населённый пункт рождения', 'Улица', 'Улица / проезд', 'Дом и квартира',
    'Дом, корпус, помещение', 'Серия паспорта', 'Номер паспорта', 'Кем выдан',
    'Код подразделения', 'Серия ВУ', 'Номер ВУ', 'Водительское удостоверение, номер',
    'Водительское удостоверение, серия', 'Номер карты', 'Срок действия',
    'Срок действия карты', 'Действительна до', 'CVC', 'CVV/CVC',
    'Код безопасности карты', 'ПИН-код', 'ПИН карты', 'Счет физлица',
    'Личный банковский счёт', 'Личный банковский счет', 'Расчетный счет',
    'Корреспондентский счет', 'Корсчёт', 'БИК', 'Банк', 'Кредитная организация',
    'IBAN', 'SWIFT', 'Код SWIFT', 'Номер ЭСП', 'Организация',
    'Наименование организации', 'Наименованиеорганизации', 'Отрасль',
    'Сфера деятельности', 'Должность', 'Должность по договору', 'Зарплата',
    'Заработная плата', 'Оплата труда', 'Телефон', 'Тел.', 'Номер для связи',
    'Электронная почта', 'Электроннаяпочта', 'Email', 'Логин', 'Пароль', 'Токен',
    'IP-адрес', 'MAC-адрес', 'МАС-адрес', 'Сайт', 'Cookie', 'Геолокация',
    'Документы', 'Сведения о человеке', 'Адрес и регистрация',
    'Банковские реквизиты', 'Контактные данные', 'Трудовые сведения',
    'Сведения об организации', 'Параметры учётной записи',
    'Дата', 'Номер', 'Населённый', 'Адрес', 'Место', 'Телефон', 'Тел.', 'Просьба',
    'Сверено', 'Анкета', 'Проверить', 'Учётная', 'Расчётный', 'Дом', 'Карта',
    'Карта, PAN', 'Корсчёт', 'Электроннаяпочта', 'Карточка', 'Шо', 'МАС-адрес',
    'Внутренняя', 'Столовая', 'Черёмуха', 'Госномер', 'Учётная запись',
)


def _norm(value):
    value = re.sub(r'[^\w\s-]+', ' ', value.lower().replace('ё', 'е'))
    return re.sub(r'\s+', ' ', value).strip()


HEADERS = frozenset(_norm(value) for value in HEADER_TEXTS)


def _label_re(patterns, suffix):
    alt = '|'.join(f'(?:{pattern})' for pattern in patterns)
    return re.compile(r'(?i)^\s*(?:' + alt + r')' + suffix)


def _value_ok(cls, value):
    value = value.strip(' \t\r\n.,;:')
    if cls == 'ГОРОД':
        if len(value) > 60 or re.search(r'\d|[;:,!?]', value):
            return False
        return bool(re.match(
            r'(?i)(?:(?:г\.|город|село|с\.|деревня|пос\.|пгт\.)\s*)?'
            r'[А-ЯЁ][А-Яа-яЁё-]+(?:[ -][А-ЯЁ][А-Яа-яЁё-]+){0,4}$', value
        ))
    if cls == 'МЕСТО_РОЖДЕНИЯ':
        if len(value) > 80 or re.search(r'\d', value):
            return False
        return bool(re.fullmatch(r'[А-Яа-яЁё][А-Яа-яЁё\s.,-]+', value))
    rule = next(item[2] for item in LABEL_RULES if item[0] == cls)
    return bool(rule and rule.fullmatch(value))


def _geo_value_ok(value):
    numbers = [float(part.replace(',', '.')) for part in re.findall(r'\d+[.,]\d+', value)]
    return len(numbers) == 2 and 0 <= numbers[0] <= 90 and 0 <= numbers[1] <= 180


def _lines(page, text):
    rows = []
    raw = page.get('lines')
    if raw:
        for line in raw:
            start, end = line['start'], line['end']
            bbox = line.get('bbox')
            if not bbox:
                continue
            rows.append({
                'text': text[start:end].strip(),
                'start': start,
                'end': end,
                'x1': bbox[0],
                'x2': bbox[2],
                'y1': bbox[1],
                'y2': bbox[3],
                'cy': (bbox[1] + bbox[3]) / 2,
            })
        return rows

    groups = defaultdict(list)
    for word in page.get('words', []):
        groups[word.get('line')].append(word)
    for words in groups.values():
        if not words:
            continue
        start = min(word['start'] for word in words)
        end = max(word['end'] for word in words)
        boxes = [word['bbox'] for word in words if 'bbox' in word]
        if not boxes:
            continue
        x1 = min(box[0] for box in boxes)
        x2 = max(box[2] for box in boxes)
        y1 = min(box[1] for box in boxes)
        y2 = max(box[3] for box in boxes)
        rows.append({
            'text': text[start:end].strip(),
            'start': start,
            'end': end,
            'x1': x1,
            'x2': x2,
            'y1': y1,
            'y2': y2,
            'cy': (y1 + y2) / 2,
        })
    return rows


def _pick_value(label, candidates):
    same_column = [
        candidate for candidate in candidates
        if candidate['x1'] < label['x2'] and candidate['x2'] > label['x1']
        and candidate['y1'] >= label['y1'] - 5
    ]
    if same_column:
        return min(same_column, key=lambda candidate: candidate['y1'])
    return min(candidates, key=lambda candidate: abs(candidate['cy'] - label['cy']))


def find(text, page):
    """Возвращает поля страницы, найденные по подписи и положению значения."""
    found = {}
    lines = _lines(page, text)
    full_rules = [(cls, _label_re(patterns, r'\s*[:.]?\s*$'))
                  for cls, patterns, _ in LABEL_RULES]
    prefix_rules = [(cls, patterns, _label_re(patterns, r'(?=\s|[:.=]|$)'))
                    for cls, patterns, _ in LABEL_RULES]

    for line in lines:
        for cls, regex in full_rules:
            if not regex.match(line['text']):
                continue
            candidates = []
            for number, other in enumerate(lines):
                if other is line:
                    continue
                value = other['text'].strip(' \t\r\n.,;:')
                if _norm(value) in HEADERS or other['x1'] < line['x1'] - 20:
                    continue
                if abs(other['cy'] - line['cy']) > 180 or not _value_ok(cls, value):
                    continue
                candidates.append(dict(other, value=value, order=number))
            if candidates:
                value = _pick_value(line, candidates)
                found[(value['start'], value['end'], cls)] = 0.99
            break

    for cls, patterns, regex in prefix_rules:
        for line in lines:
            match = regex.match(line['text'])
            if not match:
                continue
            raw_tail = line['text'][match.end():]
            lead = raw_tail.lstrip(' \t:=№—–-')
            tail = lead.split(';', 1)[0].rstrip()
            offset = match.end() + len(raw_tail) - len(lead)
            rule = next(item[2] for item in LABEL_RULES if item[0] == cls)
            if rule is None:
                value = tail.split(';')[0].strip()
                if not _value_ok(cls, value):
                    continue
                start = line['start'] + offset
                end = start + len(value)
            else:
                value_match = rule.match(tail)
                if value_match is None or not _value_ok(cls, value_match.group(0)):
                    continue
                start = line['start'] + offset + value_match.start()
                end = start + value_match.end()
            found[(start, end, cls)] = 0.99

    for cls, regex in TEXT_RULES:
        for match in regex.finditer(text):
            value = match.group('v')
            if cls == 'ГЕОЛОКАЦИЯ' and not _geo_value_ok(value):
                continue
            found[(match.start('v'), match.end('v'), cls)] = 0.99

    return [(start, end, cls, confidence)
            for (start, end, cls), confidence in sorted(found.items())]
