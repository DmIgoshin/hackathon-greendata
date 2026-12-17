"""Проверки интерфейса predict_text из бейзлайна заказчика."""
from pathlib import Path

import predict


DATA = Path(__file__).parent / 'data'


def test_predict_text_returns_customer_entities(monkeypatch):
    def fake_find(text, use=None, adapter=None, page=None):
        assert text == 'Иванов Иван'
        return [{'start': 0, 'end': 6, 'type': 'ФАМИЛИЯ', 'confidence': 0.9}]

    monkeypatch.setattr(predict.cascade, 'find', fake_find)
    assert predict.predict_text('Иванов Иван') == [{
        'start': 0,
        'end': 6,
        'type': 'ФАМИЛИЯ',
        'category': 'Иные',
        'confidence': 0.9,
    }]


def test_pdf_page_count():
    assert predict.pdf_page_count(DATA / 'pdf_text_0001.pdf') >= 1
