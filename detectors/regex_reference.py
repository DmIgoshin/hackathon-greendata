#!/usr/bin/env python3
"""Регулярные выражения из справочника команды (greendata-regex-reference.md), перенесённые в Python как есть.

Цель: измерить справочник в том виде, как он написан. Шаблоны взяты из документа дословно
(в Markdown-таблице `\\|` заменён на `|`), ни один шаблон не менялся: все 51 правило компилируются
в Python 3.12 `re` без правок синтаксиса. Каждый шаблон помечен разделом и номером правила документа.

Правила документа ("Границы и замена" и примечания к правилам), которые реализованы кодом:
  * span берётся из именованной группы: `v`; для паспорта/ВУ (Д4, Д7) группы `series` и `number`
    дают две сущности разных классов; для СНИЛС (Д12) `v` или `visible`; для пароля (Л5) `dq`/`sq`/`v`;
  * значение формата email получает класс EMAIL, в том числе в поле логина (К1; в Л4 есть отрицательный
    lookahead на email, поэтому ЛОГИН для адреса не срабатывает);
  * URL (С4/С5): отрезать конечную пунктуацию и только непарные закрывающие скобки, проверить host
    через urlsplit; URL сильнее вложенных EMAIL/IP/COOKIE/ГЕОЛОКАЦИЯ внутри него;
  * IPv6 (С2): обязательная проверка ipaddress.IPv6Address, при вложенном IPv4 внешний IPv6 (длиннее);
  * IBAN (Б12): конец пересчитывается по длине страны, затем mod 97;
  * ДАТА_РОЖДЕНИЯ (А1): проверка календаря; ГЕОЛОКАЦИЯ (А5-А8): диапазоны широты/долготы;
  * ТОКЕН (Л1): отрезается точка предложения в конце;
  * для одинаковых цифр приоритет у класса с контекстом (подписью поля) перед формой без контекста;
  * прочие пересечения (в документе правила нет): сначала более длинный span, затем порядок правил в документе.
Контрольные суммы (Luhn для PAN, СНИЛС, ИНН, ОГРН) документ описывает как отдельный, измеряемый отдельно
режим: включаются флагом --checksums (по умолчанию выключены). IPv6 и IBAN mod 97 включены всегда.
"""
import argparse
import csv
import datetime
import ipaddress
import json
import re
from urllib.parse import urlsplit

# Каждая запись: id правила документа, группы (имя группы -> класс из classes.csv),
# ctx = правило с подписью поля (контекстом), post = имя постобработки/валидатора.
RULES = [
    # Контакты / правило К1 (строка 27 документа)
    dict(id='К1', groups=[('v', 'EMAIL')], ctx=False, post=None,
         pattern=r'''(?<![\w@.!#$%&'*+/?^_{}~\-])(?P<v>[A-Za-z0-9!#$%&'*+/?^_{}~\-]+(?:\.[A-Za-z0-9!#$%&'*+/?^_{}~\-]+)*@(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63})(?![\w@-]|\.[\w-])'''),
    # Контакты / правило К2 (строка 28 документа)
    dict(id='К2', groups=[('v', 'ТЕЛЕФОН')], ctx=False, post=None,
         pattern=r'''(?<![\w+])(?P<v>(?:\+7|8)[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*(?:\([ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*\)|[0-9]{3})[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2})(?!\w|[ \t\u00A0\u2009\u202F]*[-‐‑–][ \t\u00A0\u2009\u202F]*[0-9])'''),
    # Контакты / правило К3 (строка 29 документа)
    dict(id='К3', groups=[('v', 'ТЕЛЕФОН')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:тел(?:ефон)?\.?|мобильный(?:[ \t]+телефон)?|контактный[ \t]+номер|phone(?:_number)?|mobile)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:(?:\+7|8)[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*(?:\([ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*\)|[0-9]{3})[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2}|\+[1-9](?:[ \t\u00A0\u2009\u202F().‐‑–-]{0,4}[0-9]){7,14}|(?:\([ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*\)|[0-9]{3})[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2}|[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–][ \t\u00A0\u2009\u202F]*[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–][ \t\u00A0\u2009\u202F]*[0-9]{2}))(?!\w|[ \t\u00A0\u2009\u202F]*[-‐‑–][ \t\u00A0\u2009\u202F]*[0-9])'''),
    # Сеть и ссылки / правило С1 (строка 37 документа)
    dict(id='С1', groups=[('v', 'IP')], ctx=False, post='ipv4',
         pattern=r'''(?<![\w.])(?P<v>(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9]))(?!\w|\.[0-9])'''),
    # Сеть и ссылки / правило С2 (строка 38 документа)
    dict(id='С2', groups=[('v', 'IP')], ctx=False, post='ipv6',
         pattern=r'''(?<![\w:])(?P<v>[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?:(?<=:)(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9]))?)(?![\w:]|\.[0-9])'''),
    # Сеть и ссылки / правило С3 (строка 39 документа)
    dict(id='С3', groups=[('v', 'MAC')], ctx=False, post=None,
         pattern=r'''(?:(?<![\w:])(?<![0-9A-Fa-f]{2}-)|(?i:(?<=MAC:)))(?P<v>[0-9A-Fa-f]{2}(?P<sep>[:-])[0-9A-Fa-f]{2}(?:(?P=sep)[0-9A-Fa-f]{2}){4})(?![\w:]|-[0-9A-Fa-f]{2})'''),
    # Сеть и ссылки / правило С4 (строка 40 документа)
    dict(id='С4', groups=[('v', 'URL')], ctx=False, post='url',
         pattern=r'''(?<![\w@.])(?P<v>(?i:https?://|www\.)[^\s<>"'«»]+)'''),
    # Сеть и ссылки / правило С5 (строка 41 документа)
    dict(id='С5', groups=[('v', 'URL')], ctx=True, post='url',
         pattern=r'''(?<!\w)(?i:url|src|href|ссылка)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}(?:[/:?#][^\s<>\"']*)?)(?![\w@-])'''),
    # Документы и реквизиты транспорта / правило Д1 (строка 51 документа)
    dict(id='Д1', groups=[('v', 'VIN')], ctx=False, post=None,
         pattern=r'''(?<!\w)(?=[A-HJ-NPR-Za-hj-npr-z0-9]{0,16}[0-9])(?=[A-HJ-NPR-Za-hj-npr-z0-9]{0,16}[A-HJ-NPR-Za-hj-npr-z])(?P<v>(?ai:[A-HJ-NPR-Z0-9]{17}))(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д2 (строка 52 документа)
    dict(id='Д2', groups=[('v', 'ГОСНОМЕР')], ctx=False, post=None,
         pattern=r'''(?<!\w)(?P<v>(?i:[АВЕКМНОРСТУХ])[ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*(?i:[АВЕКМНОРСТУХ]){2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2,3})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д3 (строка 53 документа)
    dict(id='Д3', groups=[('v', 'ОСАГО')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:полис(?:[ \t]+ОСАГО)?|ОСАГО)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?i:[А-ЯЁ]){3}[ \t\u00A0\u2009\u202F]*[-‐‑–№]?[ \t\u00A0\u2009\u202F]*[0-9]{10})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д4 (строка 54 документа)
    dict(id='Д4', groups=[('series', 'ПАСПОРТ_СЕРИЯ'), ('number', 'ПАСПОРТ_НОМЕР')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:паспорт(?:[ \t]+РФ)?|passport)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<series>[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2})[ \t\u00A0\u2009\u202F]*[-‐‑–№/]?[ \t\u00A0\u2009\u202F]*(?P<number>[0-9]{6})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д5 (строка 56 документа)
    dict(id='Д5', groups=[('v', 'ПАСПОРТ_СЕРИЯ')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:серия[ \t]+паспорта|passport_series)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д6 (строка 57 документа)
    dict(id='Д6', groups=[('v', 'ПАСПОРТ_НОМЕР')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:номер[ \t]+паспорта|passport_number)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{3})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д7 (строка 58 документа)
    dict(id='Д7', groups=[('series', 'ВУ_СЕРИЯ'), ('number', 'ВУ_НОМЕР')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:водительское[ \t]+удостоверение|ВУ|driver_license)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<series>(?:[0-9]{2}[ \t\u00A0\u2009\u202F]*(?i:[А-ЯЁ]){2}|[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2}))[ \t\u00A0\u2009\u202F]*[-‐‑–№/]?[ \t\u00A0\u2009\u202F]*(?P<number>[0-9]{6})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д8 (строка 60 документа)
    dict(id='Д8', groups=[('v', 'ВУ_СЕРИЯ')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:серия[ \t]+ВУ|серия[ \t]+водительского[ \t]+удостоверения|driver_license_series)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9]{2}[ \t\u00A0\u2009\u202F]*(?i:[А-ЯЁ]){2}|[0-9]{2}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2}))(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д9 (строка 61 документа)
    dict(id='Д9', groups=[('v', 'ВУ_НОМЕР')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:номер[ \t]+ВУ|номер[ \t]+водительского[ \t]+удостоверения|driver_license_number)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{6})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д10 (строка 62 документа)
    dict(id='Д10', groups=[('v', 'ПТС')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:электронный[ \t]+ПТС|ЭПТС|(?:номер[ \t]+)?ПТС)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9]{2}[ \t\u00A0\u2009\u202F]*(?i:[А-ЯЁ]){2}[ \t\u00A0\u2009\u202F]*[0-9]{6}|[0-9]{15}))(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д11 (строка 63 документа)
    dict(id='Д11', groups=[('v', 'ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:код[ \t]+подразделения|division_code)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{3})(?!\w)'''),
    # Документы и реквизиты транспорта / правило Д12 (строка 64 документа)
    dict(id='Д12', groups=[('v', 'СНИЛС'), ('visible', 'СНИЛС')], ctx=True, post='snils',
         pattern=r'''(?:(?<!\w)(?i:СНИЛС|snils)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–]?[ \t\u00A0\u2009\u202F]*[0-9]{2})(?!\w)|(?<!\w)(?P<visible>[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–][ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–][ \t\u00A0\u2009\u202F]*[0-9]{3}[ \t\u00A0\u2009\u202F]+[0-9]{2})(?!\w))'''),
    # Налоговые и банковские идентификаторы / правило Б1 (строка 72 документа)
    dict(id='Б1', groups=[('v', 'ИНН_ФЛ')], ctx=True, post='inn12',
         pattern=r'''(?<!\w)(?i:ИНН(?:[ \t]+(?:ФЛ|физлица|физического[ \t]+лица))?|inn(?:_fl)?)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){11}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б2 (строка 73 документа)
    dict(id='Б2', groups=[('v', 'ИНН_ЮЛ')], ctx=True, post='inn10',
         pattern=r'''(?<!\w)(?i:ИНН(?:[ \t]+(?:ЮЛ|организации|юрлица|юридического[ \t]+лица))?|inn(?:_ul)?)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){9}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б3 (строка 74 документа)
    dict(id='Б3', groups=[('v', 'ОГРН')], ctx=True, post='ogrn',
         pattern=r'''(?<!\w)(?i:ОГРН|ogrn)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){12}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б4 (строка 75 документа)
    dict(id='Б4', groups=[('v', 'БИК')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:БИК|bank_bic|bic)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{9})(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б5 (строка 76 документа)
    dict(id='Б5', groups=[('v', 'РАСЧЕТНЫЙ_СЧЕТ')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:расч[её]тный[ \t]+сч[её]т|р[ \t]*/[ \t]*с|settlement_account)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){19}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б6 (строка 77 документа)
    dict(id='Б6', groups=[('v', 'КОРР_СЧЕТ')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:корр(?:еспондентский)?\.?[ \t]*сч[её]т|к[ \t]*/[ \t]*с|correspondent_account)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){19}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б7 (строка 78 документа)
    dict(id='Б7', groups=[('v', 'СЧЕТ')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:личный[ \t]+(?:банковский[ \t]+)?сч[её]т|сч[её]т[ \t]+(?:физлица|физического[ \t]+лица|списания)|personal_account)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){19}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б8 (строка 79 документа)
    dict(id='Б8', groups=[('v', 'КАРТА_PAN')], ctx=False, post='luhn',
         pattern=r'''(?<!\w)(?<![0-9][ \u00A0\u2009\u202F\-‐‑–])(?P<v>(?:[0-9][ \u00A0\u2009\u202F\-‐‑–]?){12,18}[0-9])(?!\w|[ \u00A0\u2009\u202F\-‐‑–][0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б9 (строка 80 документа)
    dict(id='Б9', groups=[('v', 'КАРТА_CVV')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:CVV2?|CVC2?|код[ \t]+безопасности[ \t]+карты)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){2,3}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б10 (строка 81 документа)
    dict(id='Б10', groups=[('v', 'КАРТА_PIN')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:PIN(?:[ \t-]+код)?|пин(?:[ \t-]+код)?)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9][ \t\u00A0\u2009\u202F]?){3}[0-9])(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б11 (строка 82 документа)
    dict(id='Б11', groups=[('v', 'КАРТА_СРОК')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:срок(?:[ \t]+действия)?[ \t]+карты|действительна[ \t]+до|exp(?:iry)?|card_expiry)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:0[1-9]|1[0-2])[ \t\u00A0\u2009\u202F]*[/.-][ \t\u00A0\u2009\u202F]*(?:20[0-9]{2}|[0-9]{2}))(?!\w|[./-][0-9])'''),
    # Налоговые и банковские идентификаторы / правило Б12 (строка 83 документа)
    dict(id='Б12', groups=[('v', 'IBAN')], ctx=True, post='iban',
         pattern=r'''(?<!\w)(?i:IBAN|международный[ \t]+номер[ \t]+сч[её]та)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?ai:[A-Z]{2}[0-9]{2}(?:[ \t\u00A0\u2009\u202F]?[0-9A-Z]){11,30}))(?!\w)'''),
    # Контекстная подпись IBAN часто теряется при OCR. Для значения без подписи
    # обязательны длина страны и проверка mod 97 внутри post_iban.
    dict(id='Б12-без-подписи', groups=[('v', 'IBAN')], ctx=False, post='iban',
         pattern=r'''(?<![0-9A-Za-z])(?P<v>[A-Z]{2}[0-9]{2}[0-9A-Z]{11,30})(?![0-9A-Za-z])'''),
    # Налоговые и банковские идентификаторы / правило Б13 (строка 84 документа)
    dict(id='Б13', groups=[('v', 'SWIFT')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:SWIFT(?:[ \t]*/[ \t]*BIC)?|swift_code|BIC)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?ai:[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?))(?!\w)'''),
    # Налоговые и банковские идентификаторы / правило Б14 (строка 85 документа)
    dict(id='Б14', groups=[('v', 'ЭСП')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:(?:номер[ \t]+)?ЭСП|электронное[ \t]+средство[ \t]+платежа)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{3}[ \t\u00A0\u2009\u202F]*[-‐‑–][ \t\u00A0\u2009\u202F]*[0-9]{10})(?!\w)'''),
    # Даты, адресные поля, зарплата и координаты / правило А1 (строка 93 документа)
    dict(id='А1', groups=[('v', 'ДАТА_РОЖДЕНИЯ')], ctx=True, post='date',
         pattern=r'''(?<!\w)(?i:дата[ \t]+рождения|родил(?:ся|ась)(?:[ \t]+я)?|birthday|date_of_birth|dob)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>(?:[0-9]{4}[ \t\u00A0\u2009\u202F]*-[ \t\u00A0\u2009\u202F]*(?:0?[1-9]|1[0-2])[ \t\u00A0\u2009\u202F]*-[ \t\u00A0\u2009\u202F]*(?:0?[1-9]|[12][0-9]|3[01])|(?:0?[1-9]|[12][0-9]|3[01])[ \t\u00A0\u2009\u202F]*(?P<date_sep>[./-])[ \t\u00A0\u2009\u202F]*(?:0?[1-9]|1[0-2])[ \t\u00A0\u2009\u202F]*(?P=date_sep)[ \t\u00A0\u2009\u202F]*(?:19|20)[0-9]{2}|(?:0?[1-9]|[12][0-9]|3[01])[ \t\u00A0\u2009\u202F]+(?i:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)[ \t\u00A0\u2009\u202F]+(?:19|20)[0-9]{2}))(?!\w|[./-][0-9])'''),
    # Даты, адресные поля, зарплата и координаты / правило А2 (строка 94 документа)
    dict(id='А2', groups=[('v', 'ИНДЕКС')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:(?:почтовый[ \t]+)?индекс|postal_code|postcode|zip_code)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[0-9]{6})(?!\w|[ \t\u00A0\u2009\u202F]+[0-9])'''),
    # Даты, адресные поля, зарплата и координаты / правило А3 (строка 95 документа)
    dict(id='А3', groups=[('v', 'ДОМ_КВАРТИРА')], ctx=False, post=None,
         pattern=r'''(?<!\w)(?P<v>(?i:дом|д\.)[ \t\u00A0\u2009\u202F]*[0-9]{1,4}[А-Яа-яЁёA-Za-z]?(?:/[0-9]{1,4}[А-Яа-яЁёA-Za-z]?)?(?:[ \t\u00A0\u2009\u202F]*[,;]?[ \t\u00A0\u2009\u202F]*(?i:корпус|корп\.|стр\.|строение|квартира|кв\.|офис|оф\.|помещение|пом\.)[ \t\u00A0\u2009\u202F]*[0-9]{1,4}[А-Яа-яЁёA-Za-z]?(?:/[0-9]{1,4}[А-Яа-яЁёA-Za-z]?)?){0,4})(?!\w)'''),
    # Даты, адресные поля, зарплата и координаты / правило А4 (строка 96 документа)
    dict(id='А4', groups=[('v', 'ЗАРПЛАТА')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:зарплата|заработная[ \t]+плата|оклад|ЗП|годовой[ \t]+доход|salary)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?:(?i:составляет)[ \t\u00A0\u2009\u202F]+)?(?P<v>(?:[0-9]{1,3}(?:[ \t\u00A0\u2009\u202F]+[0-9]{3}){1,3}|[0-9]{1,12})(?:[.,][0-9]{1,2})?(?:[ \t\u00A0\u2009\u202F]+(?i:тыс\.?|млн\.?))?[ \t\u00A0\u2009\u202F]*(?i:₽|рублей|рубля|руб\.?|RUB)(?:[ \t\u00A0\u2009\u202F]*(?i:/мес\.?|/год|в[ \t\u00A0\u2009\u202F]+месяц|в[ \t\u00A0\u2009\u202F]+год|ежемесячно|ежегодно))?)(?!\w)'''),
    # Даты, адресные поля, зарплата и координаты / правило А5 (строка 97 документа)
    dict(id='А5', groups=[('v', 'ГЕОЛОКАЦИЯ')], ctx=True, post='geo_dec',
         pattern=r'''(?<!\w)(?i:координаты|геолокация|геопозиция|geo|location)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[+-]?[0-9]{1,3}[.,][0-9]{2,10}[ \t\u00A0\u2009\u202F]*[,;][ \t\u00A0\u2009\u202F]*[+-]?[0-9]{1,3}[.,][0-9]{2,10})(?![\w.,][0-9])'''),
    # Даты, адресные поля, зарплата и координаты / правило А6 (строка 98 документа)
    dict(id='А6', groups=[('v', 'ГЕОЛОКАЦИЯ')], ctx=False, post='geo_dec',
         pattern=r'''(?<!\w)(?P<v>(?i:lat)=[+-]?[0-9]{1,3}[.,][0-9]{2,10}(?:&|[ \t\u00A0\u2009\u202F]*[,;][ \t\u00A0\u2009\u202F]*)(?i:lon|lng)=[+-]?[0-9]{1,3}[.,][0-9]{2,10})(?![\w.,][0-9])'''),
    # Даты, адресные поля, зарплата и координаты / правило А7 (строка 99 документа)
    dict(id='А7', groups=[('v', 'ГЕОЛОКАЦИЯ')], ctx=False, post='geo_dms',
         pattern=r'''(?<!\w)(?P<v>[0-9]{1,3}°[ \t\u00A0\u2009\u202F]*[0-5]?[0-9][′\'][ \t\u00A0\u2009\u202F]*[0-5]?[0-9](?:[.,][0-9]{1,6})?[″"][ \t\u00A0\u2009\u202F]*[NSns][ \t\u00A0\u2009\u202F]*[,;]?[ \t\u00A0\u2009\u202F]*[0-9]{1,3}°[ \t\u00A0\u2009\u202F]*[0-5]?[0-9][′\'][ \t\u00A0\u2009\u202F]*[0-5]?[0-9](?:[.,][0-9]{1,6})?[″"][ \t\u00A0\u2009\u202F]*[EWew])(?!\w)'''),
    # Даты, адресные поля, зарплата и координаты / правило А8 (строка 100 документа)
    dict(id='А8', groups=[('v', 'ГЕОЛОКАЦИЯ')], ctx=False, post='geo_hemi',
         pattern=r'''(?<!\w)(?P<v>[NSns][ \t\u00A0\u2009\u202F]*[0-9]{1,2}[.,][0-9]{2,10}[ \t\u00A0\u2009\u202F]*[,;]?[ \t\u00A0\u2009\u202F]*[EWew][ \t\u00A0\u2009\u202F]*[0-9]{1,3}[.,][0-9]{2,10})(?!\w)'''),
    # Учётные данные и идентификаторы сессий / правило Л1 (строка 108 документа)
    dict(id='Л1', groups=[('v', 'ТОКЕН')], ctx=True, post='token_trim',
         pattern=r'''(?:(?<!\w)(?i:access_token|refresh_token|session_token|auth_token|token|api[_-]?key|токен(?:[ \t]+доступа)?|ключ[ \t]+доступа)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?|(?<!\w)(?i:Bearer)[ \t\u00A0\u2009\u202F]+)(?P<v>[A-Za-z0-9][A-Za-z0-9._~+/=-]{11,511})(?![\w._~+/=-])'''),
    # Учётные данные и идентификаторы сессий / правило Л2 (строка 109 документа)
    dict(id='Л2', groups=[('v', 'ТОКЕН')], ctx=False, post=None,
         pattern=r'''(?<![\w.-])(?P<v>eyJ[A-Za-z0-9_-]{3,1021}\.[A-Za-z0-9_-]{2,4096}\.[A-Za-z0-9_-]{8,1024})(?![\w.-])'''),
    # Учётные данные и идентификаторы сессий / правило Л3 (строка 110 документа)
    dict(id='Л3', groups=[('v', 'COOKIE')], ctx=False, post=None,
         pattern=r'''(?<![\w.-])(?P<v>(?i:sessionid|session_id|sess|sid|gd_session|phpsessid|csrftoken|_ym_uid|uid)(?:=)[^ \t\r\n;"\'<>,]{1,256})(?![^\s;"\'<>,])'''),
    # Учётные данные и идентификаторы сессий / правило Л4 (строка 111 документа)
    dict(id='Л4', groups=[('v', 'ЛОГИН')], ctx=True, post='login',
         pattern=r'''(?<!\w)(?i:логин|уч[её]тная[ \t]+запись|login|user(?:name)?)(?!\w)[ \t\u00A0\u2009\u202F]*["«]?[ \t\u00A0\u2009\u202F]*(?:[:=№：–—-][ \t\u00A0\u2009\u202F]*)?["«]?(?P<v>[A-Za-zА-Яа-яЁё0-9_][A-Za-zА-Яа-яЁё0-9_.-]{1,62})(?![\w@.-])(?![A-Za-z0-9!#$%&'*+/?^_{}~.\-]{0,63}@)'''),
    # Учётные данные и идентификаторы сессий / правило Л5 (строка 112 документа)
    dict(id='Л5', groups=[('dq', 'ПАРОЛЬ'), ('sq', 'ПАРОЛЬ'), ('v', 'ПАРОЛЬ')], ctx=True, post=None,
         pattern=r'''(?<!\w)(?i:пароль|password|passwd|pwd)(?!\w)[ \t\u00A0\u2009\u202F]*["\']?[ \t\u00A0\u2009\u202F]*[:=][ \t\u00A0\u2009\u202F]*(?:"(?P<dq>(?:[^"\\\r\n]|\\.){1,128})"|'(?P<sq>(?:[^'\\\r\n]|\\.){1,128})'|(?P<v>[^\s"'<>;,]{3,128})(?=$|[\s;,]))'''),
    # Организация в структурированной записи / правило О1 (строка 120 документа)
    dict(id='О1', groups=[('v', 'ОРГАНИЗАЦИЯ')], ctx=False, post=None,
         pattern=r'''(?<!\w)(?P<v>(?i:ООО|АО|ПАО|АНО|НКО|ЗАО|ОАО)[ \t\u00A0\u2009\u202F]+(?:«[^«»\r\n]{1,100}»|"[^"\r\n]{1,100}"))'''),
    # Отдельные поля ФИО / правило Ф1 (строка 128 документа)
    dict(id='Ф1', groups=[('v', 'ФАМИЛИЯ')], ctx=True, post=None,
         pattern=r'''(?m:^[ \t\u00A0\u2009\u202F]*["\']?(?i:фамилия|surname|last_name)["\']?[ \t\u00A0\u2009\u202F]*[:=][ \t\u00A0\u2009\u202F]*["«]?)(?P<v>(?:[А-ЯЁ][А-Яа-яЁё]{1,39}|[A-Z][A-Za-z]{1,39})(?:[-‐‑](?:[А-ЯЁ][А-Яа-яЁё]{1,39}|[A-Z][A-Za-z]{1,39}))?)(?=[ \t\u00A0\u2009\u202F]*(?:["»]|[,;}\r\n]|$))'''),
    # Отдельные поля ФИО / правило Ф2 (строка 129 документа)
    dict(id='Ф2', groups=[('v', 'ИМЯ')], ctx=True, post=None,
         pattern=r'''(?m:^[ \t\u00A0\u2009\u202F]*["\']?(?i:имя|given_name|first_name)["\']?[ \t\u00A0\u2009\u202F]*[:=][ \t\u00A0\u2009\u202F]*["«]?)(?P<v>(?:[А-ЯЁ][А-Яа-яЁё]{1,39}|[A-Z][A-Za-z]{1,39})(?:[-‐‑](?:[А-ЯЁ][А-Яа-яЁё]{1,39}|[A-Z][A-Za-z]{1,39}))?)(?=[ \t\u00A0\u2009\u202F]*(?:["»]|[,;}\r\n]|$))'''),
    # Отдельные поля ФИО / правило Ф3 (строка 130 документа)
    dict(id='Ф3', groups=[('v', 'ОТЧЕСТВО')], ctx=True, post=None,
         pattern=r'''(?m:^[ \t\u00A0\u2009\u202F]*["\']?(?i:отчество|patronymic)["\']?[ \t\u00A0\u2009\u202F]*[:=][ \t\u00A0\u2009\u202F]*["«]?)(?P<v>(?:[А-ЯЁ][А-Яа-яЁё]{1,39}|[A-Z][A-Za-z]{1,39})(?:[-‐‑](?:[А-ЯЁ][А-Яа-яЁё]{1,39}|[A-Z][A-Za-z]{1,39}))?)(?=[ \t\u00A0\u2009\u202F]*(?:["»]|[,;}\r\n]|$))'''),
]

# --------------------------------------------------------------------------- валидаторы

IBAN_LEN = {  # длины IBAN по реестру SWIFT; в документе таблицы нет (адаптация, см. отчёт)
    'AD': 24, 'AE': 23, 'AL': 28, 'AT': 20, 'AZ': 28, 'BA': 20, 'BE': 16, 'BG': 22, 'BH': 22, 'BR': 29,
    'BY': 28, 'CH': 21, 'CR': 22, 'CY': 28, 'CZ': 24, 'DE': 22, 'DK': 18, 'DO': 28, 'EE': 20, 'EG': 29,
    'ES': 24, 'FI': 18, 'FO': 18, 'FR': 27, 'GB': 22, 'GE': 22, 'GI': 23, 'GL': 18, 'GR': 27, 'GT': 28,
    'HR': 21, 'HU': 28, 'IE': 22, 'IL': 23, 'IQ': 23, 'IS': 26, 'IT': 27, 'JO': 30, 'KW': 30, 'KZ': 20,
    'LB': 28, 'LC': 32, 'LI': 21, 'LT': 20, 'LU': 20, 'LV': 21, 'MC': 27, 'MD': 24, 'ME': 22, 'MK': 19,
    'MR': 27, 'MT': 31, 'MU': 30, 'NL': 18, 'NO': 15, 'PK': 24, 'PL': 28, 'PS': 29, 'PT': 25, 'QA': 29,
    'RO': 24, 'RS': 22, 'RU': 33, 'SA': 24, 'SC': 31, 'SE': 24, 'SI': 19, 'SK': 24, 'SM': 27, 'ST': 25,
    'SV': 28, 'TL': 23, 'TN': 24, 'TR': 26, 'UA': 29, 'VA': 22, 'VG': 24, 'XK': 20,
}


def luhn_ok(d):
    s, alt = 0, False
    for ch in reversed(d):
        n = int(ch)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        s += n
        alt = not alt
    return s % 10 == 0


def inn10_ok(d):
    w = (2, 4, 10, 3, 5, 9, 4, 6, 8)
    return sum(int(a) * b for a, b in zip(d, w)) % 11 % 10 == int(d[9])


def inn12_ok(d):
    w1 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    w2 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    c1 = sum(int(a) * b for a, b in zip(d, w1)) % 11 % 10
    c2 = sum(int(a) * b for a, b in zip(d, w2)) % 11 % 10
    return c1 == int(d[10]) and c2 == int(d[11])


def ogrn13_ok(d):
    return int(d[:12]) % 11 % 10 == int(d[12])


def snils_ok(d):
    if int(d[:9]) <= 1001998:  # контрольная сумма применяется к номерам больше 001-001-998
        return True
    s = sum(int(d[i]) * (9 - i) for i in range(9))
    if s < 100:
        c = s
    elif s in (100, 101):
        c = 0
    else:
        c = s % 101
        if c in (100, 101):
            c = 0
    return c == int(d[9:])


def digits(v):
    return re.sub(r'\D', '', v)


IP_VERSION_CONTEXT = re.compile(
    r'(?i)(?:chrome|yabrowser|webkit|gecko|mozilla|firefox|safari|opera|edge|chromium|'
    r'верси\w*|релиз\w*|сборк\w*|client=web/|по\s+п\.?|пункт\w*)\s*/?\s*$')

LOGIN_STOP = frozenset({
    'http', 'https', 'agent', 'ok', 'user', 'login', 'username',
    'get', 'post', 'put', 'delete', 'true', 'false', 'null',
})

LOGIN_RE = re.compile(r'[A-Za-z0-9_.-]{2,64}')


# --------------------------------------------------------------------------- постобработка
# Каждая функция получает (text, s, e, opts) и возвращает (s, e) или None (кандидат отклонён).

def post_ipv4(text, s, e, opts):
    if IP_VERSION_CONTEXT.search(text[max(0, s - 45):s]):
        return None
    return s, e


def post_ipv6(text, s, e, opts):
    try:
        ipaddress.IPv6Address(text[s:e])
    except ValueError:
        return None
    if IP_VERSION_CONTEXT.search(text[max(0, s - 45):s]):
        return None
    return s, e


def post_login(text, s, e, opts):
    value = text[s:e]
    if not LOGIN_RE.fullmatch(value) or value.lower() in LOGIN_STOP:
        return None
    if '@' in value or '://' in value:
        return None
    return s, e


def post_url(text, s, e, opts):
    v = text[s:e]
    closers = {')': '(', ']': '[', '}': '{'}
    while v:
        c = v[-1]
        if c in '.,;:!?…':
            v = v[:-1]
        elif c in closers and v.count(c) > v.count(closers[c]):
            v = v[:-1]
        else:
            break
    if not v:
        return None
    u = v if re.match(r'(?i)https?://', v) else 'http://' + v
    try:
        host = urlsplit(u).hostname
    except ValueError:
        return None
    if not host:
        return None
    return s, s + len(v)


def post_iban(text, s, e, opts):
    v = text[s:e]
    cc = v[:2].upper()
    L = IBAN_LEN.get(cc)
    if L is None:
        return None
    n = 0
    end = None
    for i, ch in enumerate(v):
        if ch.isascii() and ch.isalnum():
            n += 1
            if n == L:
                end = i + 1
                break
    if end is None:
        return None
    if end < len(v) and re.match(r'\w', v[end]) and not v[end].isspace():
        return None  # конец по длине страны попал внутрь слова
    raw = v[:end]
    comp = re.sub(r'\s', '', raw).upper()
    rearr = comp[4:] + comp[:4]
    num = ''.join(str(int(ch, 36)) for ch in rearr)
    if int(num) % 97 != 1:
        return None
    return s, s + end


MONTHS = {'января': 1, 'февраля': 2, 'марта': 3, 'апреля': 4, 'мая': 5, 'июня': 6, 'июля': 7,
          'августа': 8, 'сентября': 9, 'октября': 10, 'ноября': 11, 'декабря': 12}


def post_date(text, s, e, opts):
    v = text[s:e]
    m = re.fullmatch(r'(\d{4})\s*-\s*(\d+)\s*-\s*(\d+)', v)
    if m:
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
    else:
        m = re.fullmatch(r'(\d+)\s*[./-]\s*(\d+)\s*[./-]\s*(\d{4})', v)
        if m:
            d, mo, y = int(m[1]), int(m[2]), int(m[3])
        else:
            m = re.fullmatch(r'(\d+)\s+(\S+)\s+(\d{4})', v)
            if not m:
                return None
            d, mo, y = int(m[1]), MONTHS.get(m[2].lower()), int(m[3])
    try:
        datetime.date(y, mo, d)
    except (ValueError, TypeError):
        return None
    return s, e


def _nums(v):
    return [float(x.replace(',', '.')) for x in re.findall(r'\d+(?:[.,]\d+)?', v)]


def post_geo_dec(text, s, e, opts):
    n = _nums(text[s:e])
    if len(n) != 2 or n[0] > 90 or n[1] > 180:
        return None
    return s, e


post_geo_hemi = post_geo_dec


def post_geo_dms(text, s, e, opts):
    n = _nums(text[s:e])
    if len(n) != 6:
        return None
    for deg, mi, sec, lim in ((n[0], n[1], n[2], 90), (n[3], n[4], n[5], 180)):
        if deg > lim or (deg == lim and (mi or sec)):
            return None
    return s, e


def post_token_trim(text, s, e, opts):
    v = text[s:e].rstrip('.')
    if len(v) < 12:
        return None
    return s, s + len(v)


def _chk(name, fn, nd):
    def post(text, s, e, opts):
        if name not in opts:
            return s, e
        d = digits(text[s:e])
        if len(d) != nd or not fn(d):
            return None
        return s, e
    return post


def post_luhn(text, s, e, opts):
    if 'luhn' not in opts:
        return s, e
    d = digits(text[s:e])
    return (s, e) if 13 <= len(d) <= 19 and luhn_ok(d) else None


POST = {
    'ipv4': post_ipv4, 'ipv6': post_ipv6, 'login': post_login,
    'url': post_url, 'iban': post_iban, 'date': post_date,
    'geo_dec': post_geo_dec, 'geo_dms': post_geo_dms, 'geo_hemi': post_geo_hemi,
    'token_trim': post_token_trim, 'luhn': post_luhn,
    'inn12': _chk('inn', inn12_ok, 12), 'inn10': _chk('inn', inn10_ok, 10),
    'ogrn': _chk('ogrn', ogrn13_ok, 13), 'snils': _chk('snils', snils_ok, 11),
}

COMPILED = [(r, re.compile(r['pattern'])) for r in RULES]


# --------------------------------------------------------------------------- извлечение и разрешение пересечений

def candidates(text, opts):
    out = []
    for order, (rule, rx) in enumerate(COMPILED):
        for m in rx.finditer(text):
            for gname, cls in rule['groups']:
                s, e = m.span(gname)
                if s < 0 or s == e:
                    continue
                if rule['post']:
                    r = POST[rule['post']](text, s, e, opts)
                    if r is None:
                        continue
                    s, e = r
                out.append(dict(s=s, e=e, cls=cls, order=order, ctx=rule['ctx'], url=rule['post'] == 'url'))
    return out


def overlap(a, b):
    return a['s'] < b['e'] and b['s'] < a['e']


def same_digits(text, a, b):
    da, db = digits(text[a['s']:a['e']]), digits(text[b['s']:b['e']])
    return bool(da) and bool(db) and (da in db or db in da)


def resolve(text, cands):
    uniq = {}
    for c in cands:  # одинаковый (span, класс) от нескольких правил - одна сущность
        k = (c['s'], c['e'], c['cls'])
        if k not in uniq or c['order'] < uniq[k]['order']:
            uniq[k] = c
    cands = list(uniq.values())
    urls = [c for c in cands if c['url']]
    # подтверждённый внешний URL поглощает вложенные EMAIL/IP/COOKIE/ГЕОЛОКАЦИЯ и т.п.
    cands = [c for c in cands if c['url'] or not any(
        u['s'] <= c['s'] and c['e'] <= u['e'] and (u['s'], u['e']) != (c['s'], c['e']) for u in urls)]
    cands.sort(key=lambda c: (-(c['e'] - c['s']), c['order'], c['s']))
    acc = []
    for c in cands:
        clash = [a for a in acc if overlap(a, c)]
        if not clash:
            acc.append(c)
        elif c['ctx'] and all(not a['ctx'] and same_digits(text, a, c) for a in clash):
            # для одинаковых цифр приоритет у класса с контекстом
            acc = [a for a in acc if a not in clash]
            acc.append(c)
    acc.sort(key=lambda c: (c['s'], c['e']))
    return acc


def find(text, checksums=()):
    """Сущности справочника регулярок в тексте: список (start, end, класс)."""
    return [(c['s'], c['e'], c['cls']) for c in resolve(text, candidates(text, set(checksums)))]


# --------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--texts', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--split', default=None)
    ap.add_argument('--checksums', default='none',
                    help='none | all | список через запятую из luhn,snils,inn,ogrn')
    ap.add_argument('-o', '--output', required=True)
    a = ap.parse_args()
    opts = set()
    if a.checksums == 'all':
        opts = {'luhn', 'snils', 'inn', 'ogrn'}
    elif a.checksums != 'none':
        opts = set(a.checksums.split(','))
    with open(a.manifest, encoding='utf-8-sig') as f:
        sp = {r['doc_id']: r['split'] for r in csv.DictReader(f)}
    n = 0
    with open(a.texts, encoding='utf-8-sig') as f, open(a.output, 'w', encoding='utf-8') as out:
        for line in f:
            r = json.loads(line)
            if a.split and sp.get(r['doc_id']) != a.split:
                continue
            text = r['text']
            for c in resolve(text, candidates(text, opts)):
                out.write(json.dumps({'doc_id': r['doc_id'], 'start': c['s'], 'end': c['e'],
                                      'type': c['cls'], 'confidence': 1.0}, ensure_ascii=False) + '\n')
                n += 1
    print(f'{n} spans -> {a.output}')


if __name__ == '__main__':
    main()
