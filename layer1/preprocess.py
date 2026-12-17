"""Выравнивание наклона (deskew) перед OCR. Pillow (HPND) и numpy (BSD-3-Clause).

Фото документа под наклоном 3-10 градусов Tesseract читает плохо, часто только колонтитул.
Угол ищем по профилю строк: поворачиваем уменьшенную чёрно-белую копию и берём угол,
при котором суммы по строкам самые «полосатые» (максимум дисперсии).
Рамки слов после OCR возвращаем в координаты исходного изображения.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageOps

MAX_ANGLE = 12.0
MIN_ANGLE = 0.4      # меньше - не поворачиваем: Tesseract справляется сам
WORK_WIDTH = 800


def _score(binary: Image.Image, angle: float) -> float:
    rot = binary.rotate(angle, resample=Image.NEAREST, expand=False, fillcolor=0)
    rows = np.asarray(rot, dtype=np.float32).sum(axis=1)
    return float(np.var(np.diff(rows)))


def skew_angle(img: Image.Image) -> float:
    """Угол в градусах (против часовой стрелки), на который нужно повернуть изображение."""
    g = ImageOps.grayscale(img)
    if g.width > WORK_WIDTH:
        g = g.resize((WORK_WIDTH, round(g.height * WORK_WIDTH / g.width)), Image.BILINEAR)
    a = np.asarray(g, dtype=np.uint8)
    thr = min(110, int(np.percentile(a, 5)) + 40)
    binary = Image.fromarray(((a < thr) * 255).astype(np.uint8))
    best, best_s = 0.0, -1.0
    for ang in np.arange(-MAX_ANGLE, MAX_ANGLE + 0.01, 1.0):
        s = _score(binary, float(ang))
        if s > best_s:
            best, best_s = float(ang), s
    for ang in np.arange(best - 1.0, best + 1.01, 0.2):
        s = _score(binary, float(ang))
        if s > best_s:
            best, best_s = float(ang), s
    return round(best, 2)


def rotate(img: Image.Image, angle: float) -> Image.Image:
    fill = (255,) * len(img.getbands()) if img.mode != "L" else 255
    return img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=fill)


def unrotate_box(box, angle: float, src_size, rot_size):
    """Рамку из повёрнутого изображения перевести в исходное: ось-параллельная рамка углов."""
    t = math.radians(angle)
    c, s = math.cos(t), math.sin(t)
    cx, cy = src_size[0] / 2, src_size[1] / 2
    ncx, ncy = rot_size[0] / 2, rot_size[1] / 2
    xs, ys = [], []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])):
        dx, dy = x - ncx, y - ncy
        xs.append(cx + dx * c - dy * s)
        ys.append(cy + dx * s + dy * c)
    w, h = src_size
    return [max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
            min(w, math.ceil(max(xs))), min(h, math.ceil(max(ys)))]
