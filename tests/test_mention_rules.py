"""Тесты источника кандидатов сплошного текста страницы."""
from detectors import field_rules, mention_rules


def make_page(rows, route='text_layer'):
    text = ''
    lines = []
    for value, x, y in rows:
        start = len(text)
        text += value + '\n'
        lines.append({
            'start': start,
            'end': start + len(value),
            'bbox': [x, y, x + max(40, 12 * len(value)), y + 30],
        })
    return {'text': text, 'lines': lines, 'words': [], 'route': route}


def texts(found, page):
    return [page['text'][start:end] for start, end, _, _ in found]


def test_org_form_with_quoted_name_across_lines():
    page = make_page([
        ('Публичное акционерное общество', 0, 0),
        ('«Ромашка»', 0, 30),
    ])
    found = mention_rules.find(page['text'], page)
    orgs = [value for item, value in zip(found, texts(found, page))
            if item[2] == 'ОРГАНИЗАЦИЯ']
    assert orgs == ['Публичное акционерное общество\n«Ромашка»']


def test_address_ocr_lookalike_and_parts():
    page = make_page(
        [('115573, Москва, Ореховый проезд, дом 43 Kop.2 кв. 36', 0, 0)], route='ocr'
    )
    found = mention_rules.find(page['text'], page)
    pairs = {(item[2], value) for item, value in zip(found, texts(found, page))}
    assert ('ИНДЕКС', '115573') in pairs
    assert ('ГОРОД', 'Москва') in pairs
    assert ('ДОМ_КВАРТИРА', 'дом 43 Kop.2 кв. 36') in pairs


def test_inflected_country_in_body():
    page = make_page([('Правила установлены в Российской Федерации.', 0, 0)])
    found = mention_rules.find(page['text'], page)
    assert ('СТРАНА', 'Российской Федерации') in {
        (item[2], value) for item, value in zip(found, texts(found, page))
    }


def test_cities_from_gar_lexicon():
    page = make_page([
        ('Адрес: г. Гатчина', 0, 0),
        ('Адрес: г. Королёв', 0, 40),
    ])
    found = mention_rules.find(page['text'], page)
    assert ('ГОРОД', 'Гатчина') in {
        (item[2], value) for item, value in zip(found, texts(found, page))
    }
    assert ('ГОРОД', 'Королёв') in {
        (item[2], value) for item, value in zip(found, texts(found, page))
    }


def test_position_titles_drop_organization_tail():
    page = make_page([
        ('Иванов Иван Иванович', 0, 0),
        ('Директор аудиторской организации,', 0, 30),
        ('руководитель аудита, по результатам которого', 0, 60),
    ])
    found = mention_rules.find(page['text'], page)
    positions = [value for item, value in zip(found, texts(found, page))
                 if item[2] == 'ДОЛЖНОСТЬ']
    assert positions == ['Директор', 'руководитель аудита']


def test_address_dictionary_not_used_when_fields_found():
    page = make_page([
        ('Город', 10, 0),
        ('Москва', 250, 0),
        ('Улица', 10, 40),
        ('ул. Мира, д. 1', 250, 40),
    ])
    assert field_rules.find(page['text'], page)
    found = mention_rules.find(page['text'], page)
    assert all(item[2] != 'ГОРОД' for item in found)
