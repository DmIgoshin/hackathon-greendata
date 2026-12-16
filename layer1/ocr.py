"""OCR изображения: Tesseract (основной путь) и Docling (необязательный, для сравнения).

Tesseract вызывается как программа (`tesseract`), без pytesseract: зависимостей меньше.
Нужны пакеты tesseract-ocr и tesseract-ocr-rus (Apache-2.0).
"""
from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
from pathlib import Path

TESS_LANG = os.environ.get("LAYER1_TESS_LANG", "rus+eng")
TESS_PSM = os.environ.get("LAYER1_TESS_PSM", "3")
TESS_TIMEOUT = int(os.environ.get("LAYER1_TESS_TIMEOUT", "120"))


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def run_tesseract(image: str | Path, lang: str = TESS_LANG, psm: str = TESS_PSM) -> str:
    """Вернуть TSV Tesseract для одного изображения."""
    cmd = ["tesseract", str(image), "stdout", "-l", lang, "--oem", "1", "--psm", str(psm), "tsv"]
    env = dict(os.environ, OMP_THREAD_LIMIT=os.environ.get("OMP_THREAD_LIMIT", "1"))
    res = subprocess.run(cmd, capture_output=True, timeout=TESS_TIMEOUT, env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"tesseract: {res.stderr.decode('utf-8', 'replace')[-500:]}")
    return res.stdout.decode("utf-8")


def parse_tsv(tsv: str, scale: float = 1.0, min_conf: float = -1) -> list[dict]:
    """Слова из TSV Tesseract в порядке чтения.

    block - номер блока Tesseract; line - номер строки, уникальный внутри страницы.
    scale переводит координаты (например, 0.5 для рендера PDF в 300 dpi при разметке в 150 dpi).
    """
    words = []
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        if row.get("level") != "5":
            continue
        text = (row.get("text") or "").strip()
        conf = float(row["conf"])
        if not text or conf < min_conf:
            continue
        x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        bbox = [round(x * scale), round(y * scale), round((x + w) * scale), round((y + h) * scale)]
        block = int(row["block_num"])
        line = block * 10000 + int(row["par_num"]) * 100 + int(row["line_num"])
        words.append({"text": text, "bbox": bbox, "block": block, "line": line,
                      "conf": round(conf / 100, 3)})
    return words


def tesseract_words(image: str | Path, scale: float = 1.0) -> list[dict]:
    return parse_tsv(run_tesseract(image), scale=scale)


_DOCLING = None


def _docling_converter():
    """Конвертер Docling создаём один раз: загрузка моделей занимает 5-15 с."""
    global _DOCLING
    if _DOCLING is None:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
        from docling.document_converter import DocumentConverter, ImageFormatOption

        opts = PdfPipelineOptions(do_ocr=True, do_table_structure=False,
                                  ocr_options=EasyOcrOptions(lang=["ru", "en"], force_full_page_ocr=True))
        _DOCLING = DocumentConverter(format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts)})
    return _DOCLING


def docling_words(image: str | Path, scale: float = 1.0) -> list[dict]:
    """Экспериментальный путь через Docling (MIT) с EasyOCR (Apache-2.0).

    Тяжёлый: PyTorch и модели, несколько гигабайт памяти, на CPU секунды на страницу.
    Docling отдаёт рамки текстовых элементов (строк и абзацев), а не слов:
    рамки слов здесь приближённые, ширина элемента делится по длине слов.
    """
    from PIL import Image

    import tempfile

    max_side = int(os.environ.get("LAYER1_DOCLING_MAX_SIDE", "1600"))
    with Image.open(image) as im:
        img_w, img_h = im.size
        k_down = min(1.0, max_side / max(img_w, img_h))
        with tempfile.TemporaryDirectory() as tmp:
            src = str(image)
            if k_down < 1.0:
                # EasyOCR внутри Docling на A4 в 300 dpi превышает 6 ГБ памяти.
                src = str(Path(tmp) / "small.png")
                im.convert("RGB").resize((round(img_w * k_down), round(img_h * k_down))).save(src)
            doc = _docling_converter().convert(src).document
    words: list[dict] = []
    for block_no, (item, _level) in enumerate(doc.iterate_items(), start=1):
        text = getattr(item, "text", "") or ""
        if not text.strip() or not getattr(item, "prov", None):
            continue
        prov = item.prov[0]
        size = doc.pages[prov.page_no].size
        k = img_w / size.width  # Docling считает в своих единицах страницы
        b = prov.bbox.to_top_left_origin(page_height=size.height)
        x1, y1, x2, y2 = b.l * k * scale, b.t * k * scale, b.r * k * scale, b.b * k * scale
        tokens = text.split()
        total = sum(len(t) for t in tokens) + max(len(tokens) - 1, 0)
        cur = 0
        for t in tokens:
            a = x1 + (x2 - x1) * cur / total
            cur += len(t)
            z = x1 + (x2 - x1) * cur / total
            cur += 1
            words.append({"text": t, "bbox": [round(a), round(y1), round(z), round(y2)],
                          "block": block_no, "line": block_no * 10000})
    return words
