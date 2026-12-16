"""Сквозной пайплайн: файл → первый слой (текст и рамки) → каскад детекторов → сущности в формате заказчика.

python pipeline.py FILE [FILE ...] [-o out.jsonl] [--use regex,rules,gliner] [--debug]

Ответ, одна строка JSONL на текст или страницу:
  текст (TXT, JSON): {"doc_id", "entities": [{"start", "end", "type", "confidence"}]}
  изображение, страница PDF: {"doc_id", "page", "width", "height",
                              "entities": [{"bbox": [x1, y1, x2, y2], "type", "confidence"}]}
Рамка сущности собирается из рамок её слов (layer1.entity_boxes); если сущность переходит на
следующую строку, --boxes line даёт по рамке на строку. --debug добавляет текст значения и источник.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from detectors import cascade
from layer1 import entity_boxes, extract


def run(path, use=cascade.SOURCES, boxes="entity", debug=False, adapter=None, engine="tesseract"):
    """Разобрать файл и найти сущности. Возвращает список записей (по странице на запись)."""
    t0 = time.perf_counter()
    doc = extract(path, engine=engine)
    out = []
    for page in doc["pages"]:
        t1 = time.perf_counter()
        ents = cascade.find(page["text"], use=use, adapter=adapter)
        rec = {"doc_id": doc["doc_id"]}
        if doc["source_type"] in ("txt", "json"):
            rec["entities"] = [{k: e[k] for k in ("start", "end", "type", "confidence")} for e in ents]
        else:
            rec.update(page=page["page"], width=page["width"], height=page["height"], entities=[])
            for e in ents:
                for b in entity_boxes(page, e["start"], e["end"], mode=boxes):
                    rec["entities"].append({"bbox": b, "type": e["type"], "confidence": e["confidence"]})
                    if debug:
                        rec["entities"][-1].update(text=page["text"][e["start"]:e["end"]], source=e["source"])
        if debug:
            if doc["source_type"] in ("txt", "json"):
                for r, e in zip(rec["entities"], ents):
                    r.update(text=page["text"][e["start"]:e["end"]], source=e["source"])
            rec["route"] = page["route"]
            rec["timing_ms"] = dict(page.get("timing_ms", {}), detect=round((time.perf_counter() - t1) * 1000, 1))
        out.append(rec)
    if debug and out:
        out[0]["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", help="JSONL (по умолчанию stdout)")
    ap.add_argument("--use", default="regex,rules,gliner", help="какие детекторы включить")
    ap.add_argument("--boxes", default="entity", choices=["entity", "line"])
    ap.add_argument("--engine", default="tesseract", choices=["tesseract", "docling"])
    ap.add_argument("--adapter", help="папка адаптера GLiNER (по умолчанию ./adapter)")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args(argv)
    use = tuple(x for x in a.use.split(",") if x)
    f = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    for p in a.files:
        for rec in run(p, use=use, boxes=a.boxes, debug=a.debug, adapter=a.adapter, engine=a.engine):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if a.out:
        f.close()


if __name__ == "__main__":
    main()
