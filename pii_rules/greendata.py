"""Правила уровня 1 в классах заказчика (51 класс датасета v2).

detect() отдаёт общие типы (PERSON, ADDRESS, PASSPORT, INN, ACCOUNT, ...). Здесь они переводятся
в классы заказчика: ФИО делится на фамилию, имя и отчество по морфологии (pymorphy3),
адрес - на индекс, регион, город, улицу и дом, паспорт - на серию и номер.

    from pii_rules.greendata import find
    find("Иванов Иван Иванович, тел. +7 999 111-22-33")  # [(start, end, класс), ...]

python -m pii_rules.greendata --texts texts.jsonl --manifest manifest.csv --split val -o pred_level1_val.jsonl
"""
import argparse
import csv
import json
import re

import pymorphy3

from .detect import detect

M = pymorphy3.MorphAnalyzer()

PATR = re.compile(r"(ович|евич|ьич|ич|овна|евна|ична|инична)$")
def split_person(text, s, e):
    out, toks = [], list(re.finditer(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-]*\.?", text[s:e]))
    for i, m in enumerate(toks):
        w = m.group(0).rstrip(".").lower(); a, b = s + m.start(), s + m.start() + len(m.group(0).rstrip("."))
        if len(w) == 1:
            cls = "ИМЯ" if not any(o[2] == "ИМЯ" for o in out) else "ОТЧЕСТВО"
        elif len(w) > 4 and PATR.search(w):
            cls = "ОТЧЕСТВО"
        else:
            cls = "ФАМИЛИЯ"
            for p in M.parse(w)[:3]:
                if "Patr" in p.tag: cls = "ОТЧЕСТВО"; break
                if "Name" in p.tag: cls = "ИМЯ"; break
                if "Surn" in p.tag: cls = "ФАМИЛИЯ"; break
        out.append((a, b, cls))
    return out

# Части дома после номера: корпус, строение, квартира, офис, помещение, литера.
HOUSE_PART = r"(?:корпус|корп\.?|кор\.|к\.|строение|стр\.|квартира|кв\.?|офис|оф\.|помещение|пом\.|литера|лит\.)"
# Номер дома без «д.» сразу после улицы: «ул. Ленина, 53», «Ореховый проезд, 29/2».
BARE_HOUSE = re.compile(r"\s*,?\s*(\d{1,4}[А-Яа-яA-Za-z]?(?:/\d{1,4}[А-Яа-яA-Za-z]?)?(?![\w/])"
                        r"(?:,?\s*" + HOUSE_PART + r"\s*[\dА-ЯA-Z][\w/]*){0,4})")

ADDR = [
    ("ИНДЕКС", r"(?<!\d)\d{6}(?!\d)"),
    ("СТРАНА", r"Российская Федерация|Россия|РФ"),
    ("МЕСТОПОЛОЖЕНИЕ", r"[А-ЯЁ][\w\-]+ (?:край|обл\.?|область)|респ\. [А-ЯЁ][\w\-]+|Республика [А-ЯЁ][\w\-]+"),
    ("ГОРОД", r"(?:г\.|город)\s*[А-ЯЁ][\w\-]+(?:[ \-][А-ЯЁ][\w\-]+)?"),
    # Дом с корпусом, строением, квартирой одним фрагментом, как в classes.md: «д. 12, корп. 3, кв. 45», «дом 43 кор.2 кв. 36».
    ("ДОМ_КВАРТИРА", r"(?:д\.|дом)\s*\d+[\w/]*(?:,?\s*" + HOUSE_PART + r"\s*[\dА-ЯA-Z][\w/]*){0,4}"
                     r"|(?:помещение|пом\.|офис|оф\.)\s*\d+[\w/]*"),
    ("УЛИЦА", r"(?:ул\.|улица|пер\.|переулок|пр-т|проспект|просп\.|ш\.|шоссе|наб\.|бул\.|бульвар|пл\.|площадь|проезд|туп\.)\s*[А-ЯЁа-яё][\w\-]*(?: [А-ЯЁа-яё][\w\-]*)?"),
]
def split_address(text, s, e):
    seg, out, used = text[s:e], [], bytearray(e - s)
    for cls, rx in ADDR:
        for m in re.finditer(rx, seg):
            if any(used[m.start():m.end()]): continue
            used[m.start():m.end()] = b"\x01" * (m.end() - m.start())
            out.append((s + m.start(), s + m.end(), cls))
            if cls == "УЛИЦА":
                h = BARE_HOUSE.match(seg, m.end())
                if h and not any(used[h.start(1):h.end(1)]):
                    used[h.start(1):h.end(1)] = b"\x01" * (h.end(1) - h.start(1))
                    out.append((s + h.start(1), s + h.end(1), "ДОМ_КВАРТИРА"))
    return out

# ДАТА_РОЖДЕНИЯ по classes.md: дата, которая по контексту является датой рождения. Без этой проверки
# даты выдачи паспорта, договоров и доставок шли как даты рождения: на test v2 29 ложных из 100,
# на примере заказчика 9 из 15 (замер 17.12.2026).
BIRTH = re.compile(r"рожд|родил|birth|dob|д\.\s?р\b|д/р", re.I)
BIRTH_AFTER = re.compile(r"\s*(?:г\.\s?р\b|года рождения)", re.I)
NOT_BIRTH = re.compile(r"выда|действ|при[её]м|начал|заключ|провед|провест|запланир|готов|перенес|назнач|срок|"
                       r"договор|поставк|оплат|сч[её]т|доставк|встреч|совещ", re.I)
NOT_BIRTH_LAST = {"до", "от", "на", "с", "со", "по", "к", "в", "за", "после", "перед", "через"}
BIRTH_MAX_YEAR = 2008


def is_birth_date(text, s, e):
    """Дата рождения: есть подпись рядом, или нет признаков другой даты и год не позже 2008."""
    near = re.sub(r"[\s:—–\-,.«»\"'()№]+$", "", text[max(0, s - 30):s])
    words = near.split()
    if (words and words[-1].lower() in NOT_BIRTH_LAST) or NOT_BIRTH.search(near[-25:]):
        return False
    if BIRTH.search(text[max(0, s - 40):s]) or BIRTH_AFTER.match(text, e):
        return True
    y = re.search(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", text[s:e])
    return bool(y) and int(y.group(1)) <= BIRTH_MAX_YEAR


# Страна вне адреса: «законодательством Российской Федерации», «гражданство: Россия», «РФ».
# Не страна: часть названия органа или кодекса («УФМС России», «МВД России», «УК РФ») и место рождения
# («место рождения г. Курск, Россия» размечено целиком как МЕСТО_РОЖДЕНИЯ).
COUNTRY_SKIP_BEFORE = re.compile(r"(?:\b[А-ЯЁ]{2,6}|КоАП|Банк|банк|Почта|почта)\s*$")
COUNTRY = re.compile(r"(?<![\w-])(?:Российск(?:ая|ой|ую|ою) Федераци(?:я|и|ю|ей)|Росси(?:я|и|ю|ей)|РФ)(?![\w-])")


def map_spans(text, spans):
    out = []
    for sp in spans:
        t, s, e = sp.type, sp.start, sp.end; v = text[s:e]; digits = re.sub(r"\D", "", v)
        before = text[max(0, s - 25):s].lower()
        if t == "PERSON": out += split_person(text, s, e)
        elif t == "ADDRESS": out += split_address(text, s, e)
        elif t == "PASSPORT":
            m = re.search(r"(\d{2}\s?\d{2})\D{0,4}(\d{6})", v)
            if m: out += [(s + m.start(1), s + m.end(1), "ПАСПОРТ_СЕРИЯ"), (s + m.start(2), s + m.end(2), "ПАСПОРТ_НОМЕР")]
        elif t == "INN": out.append((s, e, "ИНН_ФЛ" if len(digits) == 12 else "ИНН_ЮЛ"))
        elif t == "DATE":
            if is_birth_date(text, s, e): out.append((s, e, "ДАТА_РОЖДЕНИЯ"))
        elif t == "ACCOUNT":
            c = "КОРР_СЧЕТ" if digits.startswith("30101") else "РАСЧЕТНЫЙ_СЧЕТ" if digits[:5] in ("40701", "40702", "40703", "40802") else "СЧЕТ"
            out.append((s, e, c))
        elif t == "SECRET":
            c = "КАРТА_CVV" if re.search(r"cv[cv]", before) else "КАРТА_PIN" if re.search(r"пин|pin", before) else "ПАРОЛЬ"
            out.append((s, e, c))
        else:
            c = {"PHONE": "ТЕЛЕФОН", "EMAIL": "EMAIL", "SNILS": "СНИЛС", "OGRN": "ОГРН", "OGRNIP": "ОГРН", "CARD": "КАРТА_PAN",
                 "CARD_EXP": "КАРТА_СРОК", "DIVISION_CODE": "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ",
                 "TOKEN": "ТОКЕН", "JWT": "ТОКЕН", "PRIVATE_KEY": "ТОКЕН", "IPV4": "IP", "IPV6": "IP", "GEO": "ГОРОД"}.get(t)
            if c: out.append((s, e, c))
    return out



def find(text, mode="enhanced", ner=True):
    """Найти ПДн и секреты: список (start, end, класс заказчика)."""
    out = map_spans(text, detect(text, mode=mode, ner=ner))
    for m in COUNTRY.finditer(text):
        before = text[max(0, m.start() - 60):m.start()]
        if COUNTRY_SKIP_BEFORE.search(before) or re.search(r"рожд", before, re.I):
            continue
        if not any(s < m.end() and m.start() < e for s, e, _ in out):
            out.append((m.start(), m.end(), "СТРАНА"))
    return out


def main():
    ap = argparse.ArgumentParser(description="Предсказания правил уровня 1 в формате JSONL")
    ap.add_argument("--texts", required=True)
    ap.add_argument("--manifest", help="manifest.csv для отбора по split")
    ap.add_argument("--split", help="train, val или test")
    ap.add_argument("--mode", default="enhanced", choices=["baseline", "enhanced"])
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    split = {}
    if a.manifest:
        with open(a.manifest, encoding="utf-8-sig") as f:
            split = {r["doc_id"]: r["split"] for r in csv.DictReader(f)}
    n = 0
    with open(a.texts, encoding="utf-8-sig") as f, open(a.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            if a.split and split.get(r["doc_id"]) != a.split:
                continue
            for s, e, c in find(r["text"], mode=a.mode):
                out.write(json.dumps({"doc_id": r["doc_id"], "start": s, "end": e, "type": c,
                                      "confidence": 1.0}, ensure_ascii=False) + "\n")
                n += 1
    print("spans:", n)


if __name__ == "__main__":
    main()
