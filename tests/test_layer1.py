"""Тесты первого слоя. Tesseract не нужен: OCR подменяется сохранённым TSV из tests/data.

pytest -q
"""
import json
from pathlib import Path

import pytest

from layer1 import detect_type, entity_boxes, extract
from layer1.assemble import assemble
from layer1.ocr import parse_tsv, tesseract_available

DATA = Path(__file__).parent / "data"
GOLD = {r["doc_id"]: r for r in map(json.loads, (DATA / "gold.jsonl").read_text(encoding="utf-8").splitlines())}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def tsv_ocr(name):
    def ocr(path, scale):
        return parse_tsv((DATA / name).read_text(encoding="utf-8"), scale=scale)
    return ocr


def check_offsets(page):
    for w in page["words"]:
        assert page["text"][w["start"]:w["end"]] == w["text"]
        if "bbox" in w:
            x1, y1, x2, y2 = w["bbox"]
            assert 0 <= x1 <= x2 <= page["width"] and 0 <= y1 <= y2 <= page["height"]


def best_iou(page, ent):
    best = 0.0
    pos = page["text"].find(ent["text"])
    while pos >= 0:
        boxes = entity_boxes(page, pos, pos + len(ent["text"]))
        if boxes:
            best = max(best, iou(boxes[0], ent["bbox"]))
        pos = page["text"].find(ent["text"], pos + 1)
    return best


def test_detect_type(tmp_path):
    assert detect_type(DATA / "pdf_text_0001.pdf") == "pdf"
    assert detect_type(DATA / "img_scan_0001.png") == "png"
    assert detect_type(DATA / "img_photo_0005.jpg") == "jpeg"
    fake = tmp_path / "scan.txt"
    fake.write_bytes((DATA / "img_scan_0001.png").read_bytes())
    assert detect_type(fake) == "png"  # сигнатура важнее расширения
    (tmp_path / "a.txt").write_text("Иванов Иван", encoding="utf-8")
    (tmp_path / "b.json").write_text('{"text": "x"}', encoding="utf-8")
    assert detect_type(tmp_path / "a.txt") == "txt"
    assert detect_type(tmp_path / "b.json") == "json"


def test_text_and_json(tmp_path):
    p = tmp_path / "msg.json"
    p.write_text(json.dumps({"doc_id": "d1", "text": "Звоните: +7 999 111-22-33\nИванов"}, ensure_ascii=False),
                 encoding="utf-8")
    r = extract(p)
    page = r["pages"][0]
    assert r["doc_id"] == "d1" and page["route"] == "text"
    for w in page["words"]:
        assert page["text"][w["start"]:w["end"]] == w["text"]
    assert [ln["line"] for ln in page["lines"]] == [0, 1]


def test_text_pdf_glyph_boxes():
    r = extract(DATA / "pdf_text_0001.pdf", ocr=tsv_ocr("missing.tsv"))
    page = r["pages"][0]
    g = GOLD["pdf_text_0001_p01"]
    assert page["route"] == "text_layer" and (page["width"], page["height"]) == (g["width"], g["height"])
    check_offsets(page)
    ious = [best_iou(page, e) for e in g["entities"]]
    assert min(ious) > 0.5 and sum(ious) / len(ious) > 0.9


def test_text_pdf_customer_boxes_cover_glyph_boxes():
    """box_style="customer": рамки слов по метрикам шрифта, выше рамок по контуру букв."""
    glyph = extract(DATA / "pdf_text_0001.pdf", ocr=tsv_ocr("missing.tsv"))["pages"][0]
    loose = extract(DATA / "pdf_text_0001.pdf", ocr=tsv_ocr("missing.tsv"), box_style="customer")["pages"][0]
    assert loose["text"] == glyph["text"]
    check_offsets(loose)
    pairs = [(g["bbox"], c["bbox"]) for g, c in zip(glyph["words"], loose["words"]) if "bbox" in g]
    assert pairs and all(c[1] <= g[1] and c[3] >= g[3] for g, c in pairs)
    assert sum(c[3] - c[1] for _, c in pairs) > sum(g[3] - g[1] for g, _ in pairs)
    with pytest.raises(ValueError):
        extract(DATA / "pdf_text_0001.pdf", box_style="tight")


def test_mixed_pdf_routes_per_page():
    r = extract(DATA / "pdf_mixed_0001.pdf", ocr=tsv_ocr("pdf_mixed_0001_p2.tsv"))
    assert [p["route"] for p in r["pages"]] == ["text_layer", "ocr"]
    p2 = r["pages"][1]
    check_offsets(p2)
    g = GOLD["pdf_mixed_0001_p02"]
    found = [e for e in g["entities"] if best_iou(p2, e) >= 0.5]
    assert len(found) / len(g["entities"]) > 0.8


def test_scan_ocr():
    r = extract(DATA / "img_scan_0001.png", ocr=tsv_ocr("img_scan_0001.tsv"))
    page = r["pages"][0]
    assert page["deskew_angle"] == 0.0
    check_offsets(page)
    g = GOLD["img_scan_0001"]
    assert sum(best_iou(page, e) >= 0.5 for e in g["entities"]) / len(g["entities"]) > 0.8


def test_photo_deskew_maps_boxes_back():
    r = extract(DATA / "img_photo_0005.jpg", ocr=tsv_ocr("img_photo_0005.rot.tsv"))
    page = r["pages"][0]
    assert abs(page["deskew_angle"]) > 3
    check_offsets(page)
    g = GOLD["img_photo_0005"]
    ious = [best_iou(page, e) for e in g["entities"]]
    assert sum(v >= 0.5 for v in ious) / len(ious) > 0.8


def test_entity_boxes_partial_word_and_lines():
    words = [{"text": "Фамилия:Фадеев", "bbox": [0, 0, 140, 10], "block": 1, "line": 1},
             {"text": "д.", "bbox": [0, 20, 20, 30], "block": 1, "line": 2},
             {"text": "2", "bbox": [0, 40, 10, 50], "block": 1, "line": 3}]
    text, w, lines = assemble(words)
    page = {"text": text, "words": w, "lines": lines}
    s = text.index("Фадеев")
    assert entity_boxes(page, s, s + 6) == [[80, 0, 140, 10]]
    s = text.index("д.")
    assert entity_boxes(page, s, len(text)) == [[0, 20, 20, 50]]
    assert entity_boxes(page, s, len(text), mode="line") == [[0, 20, 20, 30], [0, 40, 10, 50]]


def test_entity_boxes_line_height():
    """height="line": верх и низ рамки по строке, как в эталоне заказчика."""
    words = [{"text": "ул.", "bbox": [0, 4, 20, 10], "block": 1, "line": 1},
             {"text": "Лесная", "bbox": [24, 0, 70, 12], "block": 1, "line": 1}]
    text, w, lines = assemble(words)
    page = {"text": text, "words": w, "lines": lines}
    assert entity_boxes(page, 0, 3) == [[0, 4, 20, 10]]
    assert entity_boxes(page, 0, 3, mode="line", height="line") == [[0, 0, 20, 12]]


@pytest.mark.skipif(not tesseract_available(), reason="tesseract не установлен")
def test_live_tesseract_scan():
    page = extract(DATA / "img_scan_0001.png")["pages"][0]
    assert "Регистрационная" in page["text"]
