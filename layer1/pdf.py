"""PDF: проверка текстового слоя по страницам, слова слоя с координатами, рендер для OCR.

pypdfium2 (Apache-2.0 / BSD-3-Clause) - проверка слоя и рендер страницы.
PyMuPDF не используем: AGPL-3.0.
"""
from __future__ import annotations

import math

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw

OUT_DPI = 150          # координаты в ответе: пиксели страницы при 150 dpi, как в разметке
OCR_DPI = 300          # рендер для OCR: Tesseract лучше читает мелкий шрифт при 300 dpi
MIN_CHARS = 30         # меньше знаков на странице - слоя нет
BAD_CHAR_SHARE = 0.10  # доля неразборчивых знаков, при которой слой считаем битым


def inspect_page(page) -> dict:
    """Оценить текстовый слой страницы pypdfium2. Возвращает route и уверенность 0..1."""
    w, h = page.get_size()
    tp = page.get_textpage()
    n = tp.count_chars()
    text = tp.get_text_range() if n else ""
    tp.close()
    image_area = 0.0
    for obj in page.get_objects():
        if obj.type == pdfium_raw.FPDF_PAGEOBJ_IMAGE:
            l, b, r, t = obj.get_bounds()
            image_area += max(r - l, 0) * max(t - b, 0)
    image_cover = min(image_area / (w * h), 1.0) if w and h else 0.0
    visible = [c for c in text if not c.isspace()]
    bad = sum(1 for c in visible if c == "�" or (ord(c) < 32) or 0xE000 <= ord(c) <= 0xF8FF)
    bad_share = bad / len(visible) if visible else 0.0
    if len(visible) < MIN_CHARS:
        route, conf = "ocr", 1.0 - len(visible) / MIN_CHARS / 2
    elif bad_share > BAD_CHAR_SHARE:
        route, conf = "ocr", min(1.0, 0.5 + bad_share)
    else:
        route = "text_layer"
        # Слой под изображением на всю страницу - это скан со слоем OCR: слою верим чуть меньше.
        conf = 0.99 - 0.2 * image_cover - bad_share
    return {"route": route, "confidence": round(max(conf, 0.0), 3), "chars": len(visible),
            "image_cover": round(image_cover, 3), "bad_char_share": round(bad_share, 3),
            "width_pt": w, "height_pt": h}


def inspect(path) -> list[dict]:
    doc = pdfium.PdfDocument(str(path))
    try:
        return [inspect_page(doc[i]) for i in range(len(doc))]
    finally:
        doc.close()


CHAR_MAP = {"\u00ad": "-", "\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " "}


def layer_words(path, index: int, dpi: int = OUT_DPI, loose: bool = False) -> list[dict]:
    """Слова текстового слоя страницы с рамками знаков pypdfium2 в пикселях при dpi.

    Рамка слова - объединение плотных рамок знаков (по контуру букв), так же размечен датасет v2.
    loose=True: рамки знаков по метрикам шрифта (высота строки), так размечен эталон заказчика.
    Разбиение на строки и блоки в обоих случаях идёт по плотным рамкам.
    Строки берём из переносов, которые расставляет pdfium; новый блок - вертикальный разрыв
    больше высоты строки. Мягкий перенос и неразрывный дефис заменяем на '-'.
    """
    k = dpi / 72
    doc = pdfium.PdfDocument(str(path))
    try:
        page = doc[index]
        h = page.get_size()[1]
        tp = page.get_textpage()
        n = tp.count_chars()
        text = tp.get_text_range() if n else ""
        if len(text) != n:  # суррогатные пары: читаем по одному знаку
            text = "".join(tp.get_text_range(i, 1)[:1] or " " for i in range(n))
        boxes = [tp.get_charbox(i, loose=False) for i in range(n)]
        out_boxes = [tp.get_charbox(i, loose=True) for i in range(n)] if loose else boxes
        tp.close()
    finally:
        doc.close()

    words, cur, cur_boxes, cur_out = [], [], [], []
    line = block = 1
    prev_line_box = None
    line_box = None

    def flush():
        if cur:
            l, b, r, t = (min(x[0] for x in cur_out), min(x[1] for x in cur_out),
                          max(x[2] for x in cur_out), max(x[3] for x in cur_out))
            words.append({"text": "".join(cur),
                          "bbox": [math.floor(l * k), math.floor((h - t) * k), math.ceil(r * k), math.ceil((h - b) * k)],
                          "block": block, "line": line, "conf": 1.0})
            cur.clear()
            cur_boxes.clear()
            cur_out.clear()

    for ch, box, obox in zip(text, boxes, out_boxes):
        ch = CHAR_MAP.get(ch, ch)
        if ch in "\r\n":
            flush()
            if ch == "\n":
                prev_line_box, line_box = line_box or prev_line_box, None
                line += 1
            continue
        if ch.isspace() or box[2] <= box[0] and box[3] <= box[1]:
            flush()
            continue
        if line_box is None and words and words[-1]["line"] != line and prev_line_box:
            gap = prev_line_box[1] - box[3]          # низ прошлой строки минус верх знака
            if gap > (prev_line_box[3] - prev_line_box[1]):
                block += 1
        if line_box is None:
            line_box = list(box)
        else:
            line_box = [min(line_box[0], box[0]), min(line_box[1], box[1]),
                        max(line_box[2], box[2]), max(line_box[3], box[3])]
        cur.append(ch)
        cur_boxes.append(box)
        cur_out.append(obox)
    flush()
    return words


def render_page(path, index: int, dpi: int = OCR_DPI):
    """Страница как PIL.Image при dpi."""
    doc = pdfium.PdfDocument(str(path))
    try:
        return doc[index].render(scale=dpi / 72).to_pil()
    finally:
        doc.close()
