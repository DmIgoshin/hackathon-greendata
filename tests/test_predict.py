"""Ответ в формате заказчика (predict.py). OCR подменяется TSV из tests/data, GLiNER не нужен.

pytest -q tests/test_predict.py
"""
import json
import shutil
from pathlib import Path

import predict
from detectors.classes import CATEGORY
from layer1.ocr import parse_tsv

DATA = Path(__file__).parent / "data"
USE = ("regex", "rules")


def tsv_ocr(path, scale):
    # Скан из PNG и вторая страница смешанного PDF (её рендер называется p2.png).
    name = "img_scan_0001.tsv" if Path(path).stem == "img_scan_0001" else "pdf_mixed_0001_p2.tsv"
    return parse_tsv((DATA / name).read_text(encoding="utf-8"), scale=scale)


def read_jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_categories_cover_51_classes():
    assert len(CATEGORY) == 51
    assert set(CATEGORY.values()) <= {"Иные", "Общедоступные", "Специальные", "Биометрические"}


def test_text_record_format():
    rec = predict.text_record("t1", "Дата рождения: 12.03.1985, адрес: ул. Ленина, д. 7, к. 3, кв 336", USE)
    assert rec["id"] == "t1" and rec["entities"]
    for e in rec["entities"]:
        assert set(e) == {"start", "end", "type", "category", "confidence"}
        assert e["category"] == CATEGORY[e["type"]] and 0 <= e["confidence"] <= 1


def test_gliner_failure_falls_back_to_rules(monkeypatch):
    real = predict.cascade.find

    def fake(text, use=predict.cascade.SOURCES, adapter=None):
        if "gliner" in use:
            raise RuntimeError("not enough memory")
        return real(text, use=use)
    monkeypatch.setattr(predict.cascade, "find", fake)
    ents = predict.find("Дата рождения: 12.03.1985", ("regex", "rules", "gliner"))
    assert [e["type"] for e in ents] == ["ДАТА_РОЖДЕНИЯ"]


def test_images_page_from_zero_and_record_per_page(tmp_path):
    img = tmp_path / "images"
    img.mkdir()
    for name in ("pdf_mixed_0001.pdf", "img_scan_0001.png"):
        shutil.copy(DATA / name, img / name)
    out = tmp_path / "img_pred.jsonl"
    predict.predict_images(img, out, USE, ocr=tsv_ocr)
    recs = read_jsonl(out)
    assert [(r["id"], r["page"]) for r in recs] == [("img_scan_0001", 0), ("pdf_mixed_0001", 0), ("pdf_mixed_0001", 1)]
    assert any(r["entities"] for r in recs)
    for r in recs:
        for e in r["entities"]:
            x1, y1, x2, y2 = e["bbox"]
            assert x2 > x1 >= 0 and y2 > y1 >= 0
            assert e["type"] in CATEGORY and e["category"] == CATEGORY[e["type"]]


def test_failed_file_still_gets_empty_pages(tmp_path, monkeypatch):
    img = tmp_path / "images"
    img.mkdir()
    shutil.copy(DATA / "pdf_mixed_0001.pdf", img / "pdf_mixed_0001.pdf")

    def boom(*a, **k):
        raise RuntimeError("OCR недоступен")
    monkeypatch.setattr(predict, "image_records", boom)
    out = tmp_path / "img_pred.jsonl"
    predict.predict_images(img, out, USE)
    assert read_jsonl(out) == [{"id": "pdf_mixed_0001", "page": 0, "entities": []},
                               {"id": "pdf_mixed_0001", "page": 1, "entities": []}]


def test_main_reads_imgs_folder_and_writes_both_files(tmp_path, monkeypatch):
    inp, outd = tmp_path / "input", tmp_path / "output"
    (inp / "imgs").mkdir(parents=True)
    shutil.copy(DATA / "img_scan_0001.png", inp / "imgs" / "img_scan_0001.png")
    (inp / "text_input.jsonl").write_text(
        json.dumps({"id": "t1", "text": "Дата рождения: 12.03.1985"}, ensure_ascii=False) + "\n"
        + json.dumps({"id": "t2", "text": ""}) + "\n", encoding="utf-8")
    real = predict.image_records
    monkeypatch.setattr(predict, "image_records", lambda p, use, ocr=None: real(p, use, tsv_ocr))
    assert predict.main(["--input", str(inp), "--output", str(outd), "--use", ",".join(USE)]) == 0
    texts = read_jsonl(outd / "text_pred.jsonl")
    assert [t["id"] for t in texts] == ["t1", "t2"] and texts[1]["entities"] == []
    assert texts[0]["entities"][0]["type"] == "ДАТА_РОЖДЕНИЯ"
    imgs = read_jsonl(outd / "img_pred.jsonl")
    assert [(r["id"], r["page"]) for r in imgs] == [("img_scan_0001", 0)]
