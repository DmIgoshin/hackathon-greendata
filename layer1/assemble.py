"""Сборка текста страницы из слов: смещения слов и строк, Markdown.

Слово: dict(text, bbox=[x1, y1, x2, y2], block, line, conf?).
Порядок слов задаёт вызывающий код (порядок чтения OCR или текстового слоя).
Слова одной строки разделяются пробелом, строки - '\n', блоки - пустой строкой.
"""
from __future__ import annotations


def union(boxes):
    xs1, ys1, xs2, ys2 = zip(*boxes)
    return [min(xs1), min(ys1), max(xs2), max(ys2)]


def assemble(words: list[dict]) -> tuple[str, list[dict], list[dict]]:
    """Вернуть (text, words, lines). У слов и строк появляются start и end в text."""
    parts: list[str] = []
    pos = 0
    out_words: list[dict] = []
    lines: list[dict] = []
    prev_block = prev_line = None
    for w in words:
        t = w["text"]
        if not t:
            continue
        key_block, key_line = w.get("block", 0), (w.get("block", 0), w.get("line", 0))
        if prev_line is None:
            sep = ""
        elif key_block != prev_block:
            sep = "\n\n"
        elif key_line != prev_line:
            sep = "\n"
        else:
            sep = " "
        if sep:
            parts.append(sep)
            pos += len(sep)
        start = pos
        parts.append(t)
        pos += len(t)
        nw = dict(w, start=start, end=pos)
        out_words.append(nw)
        if key_line != prev_line:
            lines.append({"start": start, "end": pos, "bbox": list(w["bbox"]),
                          "block": key_block, "line": len(lines)})
        else:
            ln = lines[-1]
            ln["end"] = pos
            ln["bbox"] = union([ln["bbox"], w["bbox"]])
        nw["line"] = lines[-1]["line"]
        prev_block, prev_line = key_block, key_line
    return "".join(parts), out_words, lines


def to_markdown(text: str) -> str:
    """Markdown страницы: блоки становятся абзацами, строки внутри блока сохраняются.

    Две пробельные позиции в конце строки дают перенос строки в Markdown.
    Смещения считаются по полю text, а не по Markdown: Markdown только для чтения и для LLM.
    """
    blocks = text.split("\n\n")
    return "\n\n".join("  \n".join(b.split("\n")) for b in blocks)


def text_page(text: str) -> tuple[list[dict], list[dict]]:
    """Слова и строки для чистого текста (TXT, JSON): только смещения, без рамок."""
    words, lines = [], []
    pos = 0
    for ln_no, raw in enumerate(text.split("\n")):
        line_start = pos
        i = 0
        while i < len(raw):
            if raw[i].isspace():
                i += 1
                continue
            j = i
            while j < len(raw) and not raw[j].isspace():
                j += 1
            words.append({"text": raw[i:j], "start": line_start + i, "end": line_start + j,
                          "line": ln_no})
            i = j
        lines.append({"start": line_start, "end": line_start + len(raw), "line": ln_no})
        pos += len(raw) + 1
    return words, lines


def entity_boxes(page: dict, start: int, end: int, mode: str = "entity",
                 height: str = "glyph") -> list[list[int]]:
    """Рамки сущности [start, end) по словам страницы.

    mode="entity": одна рамка на всю сущность (так размечен датасет v2);
    mode="line": по рамке на каждую строку, которую задевает сущность (так требует заказчик).
    height="glyph": верх и низ по рамкам слов; height="line": по рамке строки, в которой стоит
    слово. Эталон заказчика размечен на высоту строки, у слов Tesseract рамка ниже.
    """
    lines = {ln["line"]: ln for ln in page.get("lines", []) if ln.get("bbox")} if height == "line" else {}
    hit = []
    for w in page["words"]:
        if w["start"] >= end or w["end"] <= start or "bbox" not in w:
            continue
        x1, y1, x2, y2 = w["bbox"]
        ln = lines.get(w.get("line"))
        if ln:
            y1, y2 = min(y1, ln["bbox"][1]), max(y2, ln["bbox"][3])
        n = w["end"] - w["start"]
        if n > 0 and (start > w["start"] or end < w["end"]):
            # Сущность занимает часть слова («Фамилия:Фадеев», «Устиновым.»): рамку по X
            # сужаем пропорционально числу знаков. Точная рамка знаков есть только у PDF.
            a = max(start, w["start"]) - w["start"]
            b = min(end, w["end"]) - w["start"]
            x1, x2 = x1 + (x2 - x1) * a / n, x1 + (x2 - x1) * b / n
        hit.append((w["line"], [round(x1), y1, round(x2), y2]))
    if not hit:
        return []
    if mode == "entity":
        return [union([b for _, b in hit])]
    by_line: dict[int, list] = {}
    for ln, b in hit:
        by_line.setdefault(ln, []).append(b)
    return [union(v) for _, v in sorted(by_line.items())]
