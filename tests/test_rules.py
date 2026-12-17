"""Правила уровня 1 и регулярки: даты, части дома, страна. Модели не нужны, Natasha ставится с pii_rules.

pytest -q tests/test_rules.py
"""
import pytest

from detectors import regex_reference
from pii_rules.greendata import find as rules_find


def found(find, text):
    return {(text[s:e], c) for s, e, c in find(text)}


@pytest.mark.parametrize("text, date", [
    ("Дата рождения: 12.03.1985, паспорт выдан 15.04.2005.", "12.03.1985"),
    ("Иванов И. И., 05.06.1990 г.р., проживает по адресу", "05.06.1990"),
])
def test_birth_date_with_context(text, date):
    got = found(rules_find, text)
    assert (date, "ДАТА_РОЖДЕНИЯ") in got
    assert sum(c == "ДАТА_РОЖДЕНИЯ" for _, c in got) == 1


@pytest.mark.parametrize("text", [
    "Договор от 12.03.2021 действует до 01.01.2025.",
    "Платёж за 03.2024 принят 15.04.2024, срок по 30.04.2024.",
])
def test_business_dates_are_not_birth_dates(text):
    assert not [c for _, c in found(rules_find, text) if c == "ДАТА_РОЖДЕНИЯ"]


@pytest.mark.parametrize("text, house", [
    ("Адрес: г. Москва, ул. Ленина, дом 12 кор.2 кв. 48.", "дом 12 кор.2 кв. 48"),
    ("Адрес: г. Казань, ул. Баумана, д. 7, к. 3, кв 336", "д. 7, к. 3, кв 336"),
    ("Офис: г. Самара, ул. Мира, д. 5, стр. 1, пом. 5/1", "д. 5, стр. 1, пом. 5/1"),
])
@pytest.mark.parametrize("find", [rules_find, regex_reference.find], ids=["rules", "regex"])
def test_house_parts_stay_in_one_span(find, text, house):
    assert (house, "ДОМ_КВАРТИРА") in found(find, text)


def test_country():
    text = "Гражданство: Российская Федерация. Выдан УФМС России по г. Москве. Статья 12.8 КоАП РФ."
    countries = [v for v, c in found(rules_find, text) if c == "СТРАНА"]
    assert countries == ["Российская Федерация"]
    assert not [c for _, c in found(rules_find, "Место рождения: г. Курск, Россия") if c == "СТРАНА"]
