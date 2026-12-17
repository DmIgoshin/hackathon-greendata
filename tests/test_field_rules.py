"""Тесты контекстных полей и фильтров заголовков."""
from detectors import cascade, field_rules


def make_page(rows):
    text = ''
    lines = []
    for value, x, y in rows:
        start = len(text)
        text += value + '\n'
        lines.append({
            'start': start,
            'end': start + len(value),
            'bbox': [x, y, x + max(30, 12 * len(value)), y + 30],
        })
    return {'text': text, 'lines': lines}


def test_field_rules_finds_value_in_other_column():
    page = make_page([
        ('Населённый пункт', 10, 100),
        ('г. Омск', 250, 95),
        ('Номер паспорта', 10, 200),
        ('157889', 250, 190),
    ])
    found = field_rules.find(page['text'], page)
    values = {(cls, page['text'][start:end]) for start, end, cls, _ in found}
    assert ('ГОРОД', 'г. Омск') in values
    assert ('ПАСПОРТ_НОМЕР', '157889') in values


def test_field_rules_ignores_labels_as_values():
    page = make_page([
        ('Населённый пункт', 10, 100),
        ('Улица', 250, 100),
        ('г. Омск', 10, 150),
    ])
    found = field_rules.find(page['text'], page)
    assert [page['text'][start:end] for start, end, _, _ in found] == ['г. Омск']


def test_header_filter_and_ogrn_check():
    assert not cascade._context_ok('Фамилия', 0, 7, 'ФАМИЛИЯ')
    assert cascade._context_ok('Иванов', 0, 6, 'ФАМИЛИЯ')
    assert cascade._context_ok('1267780200313', 0, 13, 'ОГРН')
    assert not cascade._context_ok('30101825163859181147', 0, 20, 'ОГРН')
