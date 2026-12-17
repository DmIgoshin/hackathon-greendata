"""Решение в формате заказчика (docs/solution_estimation.md из материалов заказчика).

    python predict.py --input /data/input --output /data/output [--use regex,rules,gliner]

Вход: <input>/text_input.jsonl и каталог <input>/images/ с PDF, PNG и JPEG. В примере заказчика
(example_dataset) каталог называется imgs/, его тоже берём, если images/ нет.

Выход в <output>:
  text_pred.jsonl  {"id", "entities": [{"start", "end", "type", "category", "confidence"}]}
  img_pred.jsonl   {"id", "page", "entities": [{"bbox", "type", "category", "confidence"}]}

Правила заказчика, которые здесь выполняются:
- id изображения - имя файла без расширения, страницы считаются с нуля, запись есть на каждую
  страницу, даже без сущностей;
- category из classes.md обязательна; классов не из списка в ответе нет;
- рамка на каждую строку сущности, высота рамки по строке, PDF в пикселях при 150 dpi;
- рамка обрезается по границе страницы, рамок нулевого размера нет.
Ошибка на одном файле не останавливает остальные: для его страниц пишутся пустые записи.
Если GLiNER падает на тексте, этот текст разбирается регулярками и правилами.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from detectors import cascade
from detectors.classes import CATEGORY
from layer1 import entity_boxes, extract

IMAGE_EXT = {".pdf", ".png", ".jpg", ".jpeg"}


def _conf(e: dict) -> float:
    return round(min(1.0, max(0.0, float(e.get("confidence", 1.0)))), 4)


def find(text: str, use=cascade.SOURCES) -> list[dict]:
    """Сущности текста только из списка заказчика.

    Если GLiNER упал (например, не хватило памяти на длинном тексте), текст разбирается
    без него: находки регулярок и правил не теряются.
    """
    if not text.strip():
        return []
    try:
        ents = cascade.find(text, use=use)
    except Exception as exc:  # noqa: BLE001
        if "gliner" not in use:
            raise
        print(f"GLiNER: {type(exc).__name__}: {exc}; текст из {len(text)} знаков разобран без него", file=sys.stderr)
        ents = cascade.find(text, use=tuple(u for u in use if u != "gliner"))
    return [e for e in ents if e["type"] in CATEGORY]


def text_record(doc_id: str, text: str, use=cascade.SOURCES) -> dict:
    ents = [{"start": e["start"], "end": e["end"], "type": e["type"], "category": CATEGORY[e["type"]],
             "confidence": _conf(e)} for e in find(text, use)]
    return {"id": doc_id, "entities": ents}


def _clip(b, w, h):
    if not w or not h:
        return b if b[2] > b[0] and b[3] > b[1] else None
    x1, x2 = max(0, min(b[0], w)), max(0, min(b[2], w))
    y1, y2 = max(0, min(b[1], h)), max(0, min(b[3], h))
    return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None


def image_records(path: Path, use=cascade.SOURCES, ocr=None) -> list[dict]:
    """Записи по страницам файла из images/. ocr - своя функция OCR (в тестах и замерах)."""
    doc = extract(path, ocr=ocr, box_style="customer")
    recs = []
    for page in doc["pages"]:
        ents = []
        for e in find(page["text"], use):
            for b in entity_boxes(page, e["start"], e["end"], mode="line", height="line"):
                b = _clip(b, page["width"], page["height"])
                if b:
                    ents.append({"bbox": b, "type": e["type"], "category": CATEGORY[e["type"]],
                                 "confidence": _conf(e)})
        recs.append({"id": path.stem, "page": page["page"] - 1, "entities": ents})
    return recs


def page_count(path: Path) -> int:
    if path.suffix.lower() != ".pdf":
        return 1
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


def predict_texts(src: Path, dst: Path, use=cascade.SOURCES) -> int:
    n = 0
    with open(dst, "w", encoding="utf-8", newline="\n") as out:
        if src.exists():
            with open(src, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    doc = json.loads(line)
                    try:
                        rec = text_record(doc["id"], doc["text"], use)
                    except Exception:  # noqa: BLE001 - один текст не должен ронять весь ответ
                        traceback.print_exc()
                        rec = {"id": doc["id"], "entities": []}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    return n


def predict_images(img_dir: Path | None, dst: Path, use=cascade.SOURCES, ocr=None) -> int:
    n = 0
    with open(dst, "w", encoding="utf-8", newline="\n") as out:
        if img_dir is None or not img_dir.is_dir():
            return 0
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXT:
                continue
            try:
                recs = image_records(p, use, ocr)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                try:
                    pages = page_count(p)
                except Exception:  # noqa: BLE001
                    pages = 1
                recs = [{"id": p.stem, "page": i, "entities": []} for i in range(pages)]
            for r in recs:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    return n


def image_dir(inp: Path) -> Path | None:
    for name in ("images", "imgs"):
        if (inp / name).is_dir():
            return inp / name
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--use", default=",".join(cascade.SOURCES), help="детекторы каскада через запятую")
    a = ap.parse_args(argv)
    use = tuple(x for x in a.use.split(",") if x)
    inp, out = Path(a.input), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    nt = predict_texts(inp / "text_input.jsonl", out / "text_pred.jsonl", use)
    ni = predict_images(image_dir(inp), out / "img_pred.jsonl", use)
    print(f"texts: {nt}, image pages: {ni}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
