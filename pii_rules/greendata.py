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

BIRTH_CONTEXT = re.compile(
    r'(?i)(?:дата|дату|датой|дате|даты|день|дня|дню|днём)\s+'
    r'(?:моего\s+|своего\s+|вашего\s+|твоего\s+)?рождения|'
    r'год[а]?\s+рождения|родил(?:ся|ась|ись)|родивш\w*|'
    r'появил(?:ся|ась)\s+на\s+свет|date_?of_?birth|birth_?date|birthday|\bdob\b')

IP_VERSION_CONTEXT = re.compile(
    r'(?i)(?:chrome|yabrowser|webkit|gecko|mozilla|firefox|safari|opera|edge|chromium|'
    r'верси\w*|релиз\w*|сборк\w*|client=web/|по\s+п\.?|пункт\w*)\s*/?\s*$')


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

ADDR = [
    ("ИНДЕКС", r"(?<!\d)\d{6}(?!\d)"),
    ("СТРАНА", r"Российская Федерация|Россия|РФ"),
    ("МЕСТОПОЛОЖЕНИЕ", r"[А-ЯЁ][\w\-]+ (?:край|обл\.?|область)|респ\. [А-ЯЁ][\w\-]+|Республика [А-ЯЁ][\w\-]+"),
    ("ГОРОД", r"(?:г\.|город)\s*[А-ЯЁ][\w\-]+(?:[ \-][А-ЯЁ][\w\-]+)?"),
    ("ДОМ_КВАРТИРА", r"(?:д\.|дом)\s*\d+[\w/]*(?:,?\s*(?:корп\.|стр\.|к\.)\s*\d+)?(?:,?\s*(?:кв\.|квартира|оф\.)\s*\d+)?"),
    ("УЛИЦА", r"(?:ул\.|улица|пер\.|переулок|пр-т|проспект|просп\.|ш\.|шоссе|наб\.|бул\.|бульвар|пл\.|площадь|проезд|туп\.)\s*[А-ЯЁа-яё][\w\-]*(?: [А-ЯЁа-яё][\w\-]*)?"),
]
def split_address(text, s, e):
    seg, out, used = text[s:e], [], bytearray(e - s)
    for cls, rx in ADDR:
        for m in re.finditer(rx, seg):
            if any(used[m.start():m.end()]): continue
            used[m.start():m.end()] = b"\x01" * (m.end() - m.start())
            out.append((s + m.start(), s + m.end(), cls))
    return out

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
        elif t == "ACCOUNT":
            c = "КОРР_СЧЕТ" if digits.startswith("30101") else "РАСЧЕТНЫЙ_СЧЕТ" if digits[:5] in ("40701", "40702", "40703", "40802") else "СЧЕТ"
            out.append((s, e, c))
        elif t == "SECRET":
            c = "КАРТА_CVV" if re.search(r"cv[cv]", before) else "КАРТА_PIN" if re.search(r"пин|pin", before) else "ПАРОЛЬ"
            out.append((s, e, c))
        elif t == "DATE":
            if BIRTH_CONTEXT.search(text[max(0, s - 80):s]):
                out.append((s, e, "ДАТА_РОЖДЕНИЯ"))
        elif t in ("IPV4", "IPV6"):
            if not IP_VERSION_CONTEXT.search(text[max(0, s - 45):s]):
                out.append((s, e, "IP"))
        else:
            c = {"PHONE": "ТЕЛЕФОН", "EMAIL": "EMAIL", "SNILS": "СНИЛС", "OGRN": "ОГРН", "CARD": "КАРТА_PAN",
                 "CARD_EXP": "КАРТА_СРОК", "DIVISION_CODE": "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ",
                 "TOKEN": "ТОКЕН", "JWT": "ТОКЕН", "PRIVATE_KEY": "ТОКЕН", "GEO": "ГЕОЛОКАЦИЯ"}.get(t)
            if c: out.append((s, e, c))
    return out



def find(text, mode="enhanced", ner=True):
    """Найти ПДн и секреты: список (start, end, класс заказчика)."""
    return map_spans(text, detect(text, mode=mode, ner=ner))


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
