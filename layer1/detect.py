"""Определение типа входного файла по сигнатуре и расширению."""
from __future__ import annotations

from pathlib import Path

SIGNATURES = (
    (b"%PDF-", "pdf"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
)
EXTENSIONS = {
    ".pdf": "pdf",
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".txt": "txt",
    ".log": "txt",
    ".md": "txt",
    ".json": "json",
}
IMAGE_TYPES = {"png", "jpeg"}


def detect_type(path: str | Path) -> str:
    """Вернуть pdf, png, jpeg, txt или json.

    Сигнатура важнее расширения: скан с расширением .txt всё равно уйдёт на OCR.
    Файл без известной сигнатуры считается текстом, если он читается как UTF-8.
    """
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(1024)
    for magic, kind in SIGNATURES:
        if head.startswith(magic):
            return kind
    # PDF иногда начинается с мусора до %PDF- (допускается стандартом в первых 1024 байтах).
    if b"%PDF-" in head:
        return "pdf"
    ext = EXTENSIONS.get(path.suffix.lower())
    if ext in ("txt", "json"):
        return ext
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as e:
        # Обрезанный многобайтный символ на границе 1024 байт - не ошибка.
        if e.start < len(head) - 4:
            raise ValueError(f"неизвестный тип файла: {path.name}") from None
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    return "json" if stripped[:1] in (b"{", b"[") and ext != "txt" else "txt"
