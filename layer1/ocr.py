"""OCR изображения через Tesseract.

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
