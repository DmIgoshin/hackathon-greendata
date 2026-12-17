"""Бейзлайн: поиск по ключевым словам (модальность по изображениям не поддерживается).

    python predict.py --input /data/input --output /data/output

Вход и выход:
    <input>/text_input.jsonl   ->  <output>/text_pred.jsonl
    <input>/images/*           ->  <output>/img_pred.jsonl  (для каждой страницы - пустой список сущностей)
"""
import argparse
import json
import os

CONFIDENCE = 0.5

# ключевое слово -> (класс, тип ПДн из столбца «Тип» в docs/classes.md)
KEYWORDS = {
    "Россия": ("СТРАНА", "Иные"),
    "Москва": ("ГОРОД", "Иные"),
}


def predict_text(text):
    """Все вхождения ключевых слов целым словом."""
    result = []
    for word, (cls, category) in KEYWORDS.items():
        start = text.find(word)
        while start != -1:
            end = start + len(word)
            before = text[start - 1] if start > 0 else " "
            after = text[end] if end < len(text) else " "
            if not before.isalnum() and not after.isalnum():
                result.append({"start": start, "end": end, "type": cls, "category": category, "confidence": CONFIDENCE})
            start = text.find(word, end)
    return result


def pdf_page_count(path):
    """Число страниц PDF без сторонних библиотек: считаем объекты /Type /Page."""
    with open(path, "rb") as f:
        data = f.read().replace(b" ", b"")
    return max(1, data.count(b"/Type/Page") - data.count(b"/Type/Pages"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)

    text_in = os.path.join(a.input, "text_input.jsonl")
    with open(os.path.join(a.output, "text_pred.jsonl"), "w", encoding="utf-8") as out:
        if os.path.exists(text_in):
            with open(text_in, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    doc = json.loads(line)
                    out.write(json.dumps({"id": doc["id"], "entities": predict_text(doc["text"])}, ensure_ascii=False) + "\n")

    img_dir = os.path.join(a.input, "images")
    with open(os.path.join(a.output, "img_pred.jsonl"), "w", encoding="utf-8") as out:
        if os.path.isdir(img_dir):
            for name in sorted(os.listdir(img_dir)):
                doc_id, ext = os.path.splitext(name)
                if ext.lower() not in (".pdf", ".png", ".jpg", ".jpeg"):
                    continue
                pages = pdf_page_count(os.path.join(img_dir, name)) if ext.lower() == ".pdf" else 1
                for page in range(pages):
                    out.write(json.dumps({"id": doc_id, "page": page, "entities": []}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
