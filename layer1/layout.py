"""Порядок чтения для анкет в несколько колонок.

OCR читает строку через всю страницу: «Фамилия    Имя» / «Фадеев    Юрий», и подпись поля
отрывается от значения. Здесь строка с большим разрывом между словами делится на ячейки.
Если следующая строка делится на ячейки в тех же колонках, две строки читаются по колонкам:
«Фамилия» / «Фадеев» / «Имя» / «Юрий». Обычный абзац не меняется: таких разрывов в нём нет.
Рамки слов не меняются, меняются только порядок и номера строк.
"""
from __future__ import annotations

from statistics import median

GAP_K = 2.0      # разрыв больше GAP_K x высота строки делит строку на ячейки
ALIGN_K = 1.5    # ячейки в одной колонке: левые края отличаются меньше ALIGN_K x высота строки
ROW_GAP_K = 2.5  # строки-пара: вертикальный зазор меньше ROW_GAP_K x высота строки


def _lines(words):
    out, cur, key = [], [], None
    for w in words:
        k = (w.get("block"), w.get("line"))
        if cur and k != key:
            out.append(cur)
            cur = []
        cur.append(w)
        key = k
    if cur:
        out.append(cur)
    return out


def _cells(line):
    h = median(w["bbox"][3] - w["bbox"][1] for w in line) or 1
    cells, cur = [], [line[0]]
    for a, b in zip(line, line[1:]):
        if b["bbox"][0] - a["bbox"][2] > GAP_K * h:
            cells.append(cur)
            cur = []
        cur.append(b)
    cells.append(cur)
    return cells, h


def _aligned(c1, c2, h):
    if len(c1) != len(c2) or len(c1) < 2:
        return False
    return all(abs(a[0]["bbox"][0] - b[0]["bbox"][0]) < ALIGN_K * h for a, b in zip(c1, c2))


def reorder_columns(words: list[dict]) -> list[dict]:
    """Вернуть слова в порядке чтения по колонкам для пар строк-сеток; номера строк и блоков обновлены."""
    if not words or any("bbox" not in w for w in words):
        return words
    lines = _lines(words)
    parsed = [_cells(ln) for ln in lines]
    out: list[dict] = []
    next_line = 1
    block = 1
    i = 0

    def emit(cell_words, new_block):
        nonlocal next_line, block
        if new_block:
            block += 1
        for w in cell_words:
            out.append(dict(w, line=next_line, block=block))
        next_line += 1

    prev_block = lines[0][0].get("block")
    while i < len(lines):
        cells, h = parsed[i]
        new_block = lines[i][0].get("block") != prev_block
        prev_block = lines[i][0].get("block")
        if i + 1 < len(lines):
            cells2, h2 = parsed[i + 1]
            hh = max(h, h2)
            gap = lines[i + 1][0]["bbox"][1] - max(w["bbox"][3] for w in lines[i])
            if gap < ROW_GAP_K * hh and _aligned(cells, cells2, hh):
                for k, (top, bottom) in enumerate(zip(cells, cells2)):
                    emit(top, new_block or k > 0)
                    emit(bottom, False)
                prev_block = lines[i + 1][0].get("block")
                i += 2
                continue
        if len(cells) > 1:
            for k, c in enumerate(cells):
                emit(c, new_block and k == 0)
        else:
            emit(cells[0], new_block)
        i += 1
    return out
