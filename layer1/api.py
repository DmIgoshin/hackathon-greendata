"""Первый слой: файл -> текст страниц с координатами слов и строк.

extract(path) возвращает dict:
{
  "doc_id": str, "source_type": "pdf|png|jpeg|txt|json", "route": [шаги],
  "pages": [{
     "page": 1, "width": int|None, "height": int|None, "dpi": int|None,
     "route": "text_layer|ocr|text_layer+ocr|text", "text_layer_conf": float|None,
     "text": str, "markdown": str,
     "words": [{"text","start","end","bbox"?,"block"?,"line","conf"?}],
     "lines": [{"start","end","bbox"?,"block"?,"line"}],
     "timing_ms": {...}
  }]
}
Смещения start/end считаются по полю text страницы (end не включается).
Рамки [x1, y1, x2, y2] в пикселях: для изображений - пиксели файла, для PDF - страница при 150 dpi.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Callable

from PIL import Image

from . import pdf as pdfmod
from .assemble import assemble, text_page, to_markdown
from .detect import IMAGE_TYPES, detect_type
from .ocr import docling_words, tesseract_words
from .layout import reorder_columns
from .preprocess import MIN_ANGLE, rotate, skew_angle, unrotate_box

OcrFn = Callable[[str, float], list]
ENGINES: dict[str, OcrFn] = {"tesseract": tesseract_words, "docling": docling_words}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def _overlap(a, b) -> float:
    """Доля площади a, накрытая b."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area


def _page(words: list[dict], columns: bool = True, **meta) -> dict:
    if columns:
        words = reorder_columns(words)
    text, words, lines = assemble(words)
    return dict(meta, text=text, markdown=to_markdown(text), words=words, lines=lines)


def _ocr_image(img_path: str, ocr: OcrFn, scale: float, info: dict | None = None,
               deskew: bool = True) -> list[dict]:
    """OCR с выравниванием наклона. В info пишется найденный угол."""
    if not deskew:
        return ocr(img_path, scale)
    t0 = time.perf_counter()
    with Image.open(img_path) as im:
        im.load()
        angle = skew_angle(im)
        if abs(angle) < MIN_ANGLE:
            angle = 0.0
        if info is not None:
            info["deskew_angle"] = angle
        if not angle:
            if info is not None:
                info["deskew_ms"] = _ms(t0)
            return ocr(img_path, scale)
        rot = rotate(im.convert("RGB"), angle)
        src_size, rot_size = im.size, rot.size
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / (Path(img_path).stem + ".png")
        rot.save(tmp_path)
        if info is not None:
            info["deskew_ms"] = _ms(t0)
        words = ocr(str(tmp_path), 1.0)
    for w in words:
        b = unrotate_box(w["bbox"], angle, src_size, rot_size)
        w["bbox"] = [round(v * scale) for v in b]
    return words


def extract(path: str | Path, engine: str = "tesseract", doc_id: str | None = None,
            ocr: OcrFn | None = None, ocr_images_in_pdf: bool = True,
            deskew: bool = True, box_style: str = "glyph") -> dict:
    """Разобрать файл. ocr - своя функция OCR (path, scale) -> words, например кеш в замере.

    box_style="glyph": рамки слов текстового слоя по контуру букв (так размечен датасет v2);
    box_style="customer": по метрикам шрифта, как в эталоне заказчика. Для сканов высоту рамки
    сущности задаёт entity_boxes(..., height="line").
    """
    if box_style not in ("glyph", "customer"):
        raise ValueError(f"box_style: glyph или customer, а не {box_style!r}")
    path = Path(path)
    ocr = ocr or ENGINES[engine]
    kind = detect_type(path)
    result = {"doc_id": doc_id or path.stem, "source_type": kind, "route": [f"detect:{kind}"],
              "engine": engine, "pages": []}

    if kind in ("txt", "json"):
        t0 = time.perf_counter()
        raw = path.read_text(encoding="utf-8-sig")
        text = raw
        if kind == "json":
            obj = json.loads(raw)
            text = obj.get("text", "") if isinstance(obj, dict) else ""
            if isinstance(obj, dict) and obj.get("doc_id") and not doc_id:
                result["doc_id"] = obj["doc_id"]
        words, lines = text_page(text)
        result["route"].append("text")
        result["pages"].append({"page": 1, "width": None, "height": None, "dpi": None,
                                "route": "text", "text_layer_conf": None, "text": text,
                                "markdown": text, "words": words, "lines": lines,
                                "timing_ms": {"total": _ms(t0)}})
        return result

    if kind in IMAGE_TYPES:
        t0 = time.perf_counter()
        with Image.open(path) as im:
            width, height = im.size
            dpi = im.info.get("dpi", (None,))[0]
        info: dict = {}
        words = _ocr_image(str(path), ocr, 1.0, info, deskew)
        result["route"].append(f"ocr:{engine}")
        result["pages"].append(_page(words, page=1, width=width, height=height,
                                     dpi=round(dpi) if dpi else None, route="ocr",
                                     text_layer_conf=None, deskew_angle=info.get("deskew_angle"),
                                     timing_ms={"deskew": info.get("deskew_ms"), "total": _ms(t0)}))
        return result

    # PDF: решение по каждой странице.
    checks = pdfmod.inspect(path)
    result["route"].append("pdf:inspect")
    k = pdfmod.OUT_DPI / 72
    scale = pdfmod.OUT_DPI / pdfmod.OCR_DPI
    with tempfile.TemporaryDirectory() as tmp:
        for i, chk in enumerate(checks):
            t0 = time.perf_counter()
            width, height = round(chk["width_pt"] * k), round(chk["height_pt"] * k)
            timing = {}
            if chk["route"] == "text_layer":
                words = pdfmod.layer_words(path, i, loose=box_style == "customer")
                timing["text_layer"] = _ms(t0)
                route = "text_layer"
                if ocr_images_in_pdf and chk["image_cover"] >= 0.05:
                    # На странице есть изображение: OCR страницы, добавляем слова вне текстового слоя.
                    t1 = time.perf_counter()
                    png = Path(tmp) / f"p{i + 1}.png"
                    pdfmod.render_page(path, i).save(png)
                    extra = [w for w in _ocr_image(str(png), ocr, scale)
                             if all(_overlap(w["bbox"], v["bbox"]) < 0.3 for v in words)]
                    base = max((w["block"] for w in words), default=0) + 1
                    for w in extra:
                        w["block"] += base * 1000
                        w["line"] += base * 10_000_000
                    words += extra
                    timing["ocr"] = _ms(t1)
                    route = "text_layer+ocr"
            else:
                png = Path(tmp) / f"p{i + 1}.png"
                pdfmod.render_page(path, i).save(png)
                timing["render"] = _ms(t0)
                t1 = time.perf_counter()
                info = {}
                words = _ocr_image(str(png), ocr, scale, info, deskew)
                timing["ocr"] = _ms(t1)
                route = "ocr"
            timing["total"] = _ms(t0)
            result["pages"].append(_page(words, page=i + 1, width=width, height=height,
                                         dpi=pdfmod.OUT_DPI, route=route,
                                         text_layer_conf=chk["confidence"],
                                         text_layer_check=chk, timing_ms=timing))
    result["route"] += sorted({f"page:{p['route']}" for p in result["pages"]})
    return result
