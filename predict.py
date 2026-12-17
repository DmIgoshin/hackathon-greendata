"""Сквозной запуск решения по контракту заказчика.

python predict.py --input /data/input --output /data/output

Вход это text_input.jsonl и каталог images, дополнительно принимается imgs из
публичного примера. Выход это text_pred.jsonl и img_pred.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from customer_classes import CATEGORY
from detectors import cascade, field_rules
from layer1 import entity_boxes, extract

IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.pdf')
BOXES_MODE = 'line'
BOX_PAD_OCR = float(os.environ.get('BOX_PAD_OCR', '0'))


def _jsonl(handle, obj):
    handle.write(json.dumps(obj, ensure_ascii=False) + '\n')


def _text_entity(ent):
    """Сущность текста в формате заказчика или None для класса вне списка."""
    cls = ent.get('type')
    category = CATEGORY.get(cls)
    if category is None:
        return None
    start, end = ent.get('start'), ent.get('end')
    confidence = ent.get('confidence')
    if not isinstance(start, int) or not isinstance(end, int) or start >= end:
        return None
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        return None
    if not 0.0 <= float(confidence) <= 1.0:
        return None
    return {'start': start, 'end': end, 'type': cls,
            'category': category, 'confidence': float(confidence)}


def predict_text(text, use=None, adapter=None):
    """Находит сущности в тексте и возвращает список в формате заказчика."""
    sources = cascade.SOURCES if use is None else use
    entities = []
    for ent in cascade.find(text, use=sources, adapter=adapter):
        item = _text_entity(ent)
        if item is None:
            continue
        if item['start'] < 0 or item['end'] > len(text):
            continue
        entities.append(item)
    entities.sort(key=lambda item: (item['start'], item['end'], item['type']))
    return entities


def pdf_page_count(path):
    """Возвращает число страниц PDF."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


def _text_rows(path, use, adapter):
    count = 0
    with path.open(encoding='utf-8-sig') as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            doc_id = obj['id']
            text = obj['text']
            count += 1
            try:
                entities = predict_text(text, use=use, adapter=adapter)
            except Exception as exc:  # одна ошибка не должна обрывать весь файл
                print(f'ERR текст {doc_id}: {type(exc).__name__}: {exc}', file=sys.stderr)
                entities = []
            yield {'id': doc_id, 'entities': entities}
            if count % 50 == 0:
                print(f'текстов обработано {count}', file=sys.stderr)


def _page_sizes(path):
    """Размеры страниц при 150 dpi для аварийного случая, когда extract не сработал."""
    if path.suffix.lower() == '.pdf':
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(path))
        try:
            sizes = []
            for i in range(len(doc)):
                w, h = doc[i].get_size()
                sizes.append((round(w * 150 / 72), round(h * 150 / 72)))
            return sizes
        finally:
            doc.close()
    from PIL import Image
    with Image.open(path) as im:
        return [im.size]


def _image_entities(page, found, box_pad=0.0):
    """Сущности страницы с рамками. На строку дается отдельная рамка."""
    out = []
    if not found:
        return out
    for ent in found:
        cls = ent.get('type')
        category = CATEGORY.get(cls)
        if category is None:
            continue
        start, end = ent.get('start'), ent.get('end')
        confidence = ent.get('confidence')
        if not isinstance(start, int) or not isinstance(end, int) or start >= end:
            continue
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            continue
        if not 0.0 <= float(confidence) <= 1.0:
            continue
        if start < 0 or end > len(page.get('text', '')):
            continue
        for box in entity_boxes(page, start, end, mode=BOXES_MODE):
            if len(box) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if box_pad:
                shift = (y2 - y1) * box_pad
                y1 -= shift
                y2 += shift
                width, height = page.get('width'), page.get('height')
                if width and height:
                    y1, y2 = max(0.0, y1), min(float(height), y2)
            box = [round(x1), round(y1), round(x2), round(y2)]
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            out.append({'bbox': box,
                        'type': cls, 'category': category,
                        'confidence': float(confidence)})
    return out


def _image_rows(images_dir, use, adapter):
    files = sorted(p for p in images_dir.iterdir()
                   if p.is_file() and not p.name.startswith('.')
                   and p.suffix.lower() in IMAGE_SUFFIXES)
    stems = {}
    pages_total = 0
    for number, path in enumerate(files, 1):
        doc_id = path.stem
        if doc_id in stems:
            print(f'WARN одинаковый id у файлов {stems[doc_id]} и {path.name}', file=sys.stderr)
        stems[doc_id] = path.name
        try:
            doc = extract(path, doc_id=doc_id)
            pages = doc.get('pages', [])
        except Exception as exc:
            print(f'ERR файл {path.name}: {type(exc).__name__}: {exc}', file=sys.stderr)
            try:
                sizes = _page_sizes(path)
            except Exception as exc2:
                print(f'ERR размеры {path.name}: {type(exc2).__name__}: {exc2}', file=sys.stderr)
                continue
            pages = []
            for width, height in sizes:
                pages.append({'text': '', 'words': [], 'width': width, 'height': height})
        for index, page in enumerate(pages):
            text = page.get('text', '') or ''
            try:
                found = cascade.find(text, use=use, adapter=adapter, page=page) if text else []
            except Exception as exc:
                print(f'ERR {doc_id} страница {index}: {type(exc).__name__}: {exc}', file=sys.stderr)
                found = []
            pad = (BOX_PAD_OCR if page.get('route') == 'ocr'
                   and not field_rules.find(text, page) else 0.0)
            entities = _image_entities(page, found, box_pad=pad)
            yield {'id': doc_id, 'page': index, 'entities': entities}
            pages_total += 1
        if number % 25 == 0 or number == len(files):
            print(f'файлов обработано {number} из {len(files)}, страниц {pages_total}',
                  file=sys.stderr)
    print(f'изображений и PDF {len(files)}, страниц {pages_total}', file=sys.stderr)


def run(input_dir, output_dir, use, adapter=None):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text_path = input_dir / 'text_input.jsonl'
    images_dir = input_dir / 'images'
    if not images_dir.is_dir():
        images_dir = input_dir / 'imgs'
    if not images_dir.is_dir():
        raise SystemExit(f'нет каталога images в {input_dir}')

    t0 = time.perf_counter()
    text_out = output_dir / 'text_pred.jsonl'
    with text_out.open('w', encoding='utf-8', newline='\n') as handle:
        if text_path.exists():
            for row in _text_rows(text_path, use, adapter):
                _jsonl(handle, row)
        else:
            print(f'WARN нет файла {text_path}', file=sys.stderr)

    img_out = output_dir / 'img_pred.jsonl'
    with img_out.open('w', encoding='utf-8', newline='\n') as handle:
        for row in _image_rows(images_dir, use, adapter):
            _jsonl(handle, row)

    print(f'готово за {time.perf_counter() - t0:.1f} с', file=sys.stderr)
    print(f'{text_out} и {img_out}', file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, help='каталог с text_input.jsonl и images')
    parser.add_argument('--output', required=True, help='каталог для двух файлов ответа')
    parser.add_argument('--use', default=','.join(cascade.SOURCES),
                        help='источники через запятую, по умолчанию '
                             + ','.join(cascade.SOURCES))
    parser.add_argument('--adapter', default=None, help='папка адаптера GLiNER')
    args = parser.parse_args(argv)
    use = tuple(item.strip() for item in args.use.split(',') if item.strip())
    unknown = [item for item in use if item not in cascade.SOURCES]
    if unknown:
        parser.error(f'неизвестные источники: {", ".join(unknown)}')
    run(args.input, args.output, use, adapter=args.adapter)


if __name__ == '__main__':
    main()
