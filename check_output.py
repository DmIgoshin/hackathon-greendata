"""Проверка ответа на контракт заказчика перед отправкой.

python check_output.py --input <каталог входа> --output <каталог ответа>

Скрипт проверяет оба файла ответа, соответствие id и page входу, поля
сущностей, category, confidence, границы и покрытие всех страниц.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from customer_classes import CATEGORY

IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.pdf')


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _read_jsonl(path, errors):
    rows = []
    try:
        handle = path.open(encoding='utf-8-sig')
    except FileNotFoundError:
        errors.append(f'нет файла {path}')
        return rows
    with handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f'{path.name}, строка {number}: не JSON, {exc}')
    return rows


def _check_entity(ent, kind, errors):
    if not isinstance(ent, dict):
        errors.append(f'{kind}: сущность не объект')
        return
    cls = ent.get('type')
    if cls not in CATEGORY:
        errors.append(f'{kind}: неизвестный тип {cls!r}')
    elif ent.get('category') != CATEGORY[cls]:
        errors.append(f'{kind}: category {ent.get("category")!r} не равен {CATEGORY[cls]!r} для {cls}')
    conf = ent.get('confidence')
    if not _is_number(conf) or not 0.0 <= float(conf) <= 1.0:
        errors.append(f'{kind}: confidence вне 0..1, {conf!r}')


def check_text(input_dir, output_dir, errors):
    text_in = input_dir / 'text_input.jsonl'
    pred_path = output_dir / 'text_pred.jsonl'
    lengths = {}
    if text_in.exists():
        for line in text_in.open(encoding='utf-8-sig'):
            if not line.strip():
                continue
            obj = json.loads(line)
            lengths[obj['id']] = len(obj['text'])
    else:
        errors.append(f'нет файла входа {text_in}')
    rows = _read_jsonl(pred_path, errors)
    seen = set()
    entities = 0
    for number, row in enumerate(rows, 1):
        label = f'text_pred.jsonl, строка {number}'
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            errors.append(f'{label}: нет id')
            continue
        doc_id = row['id']
        if doc_id in seen:
            errors.append(f'{label}: повтор id {doc_id}')
        seen.add(doc_id)
        if doc_id not in lengths:
            errors.append(f'{label}: id {doc_id} нет во входе')
            continue
        ents = row.get('entities')
        if not isinstance(ents, list):
            errors.append(f'{label}: entities не массив')
            continue
        entities += len(ents)
        for ent in ents:
            _check_entity(ent, f'текст {doc_id}', errors)
            if not isinstance(ent, dict):
                continue
            start, end = ent.get('start'), ent.get('end')
            if not _is_int(start) or not _is_int(end) or not 0 <= start < end <= lengths[doc_id]:
                errors.append(f'текст {doc_id}: неверные границы {start!r}..{end!r}')
    for doc_id in lengths:
        if doc_id not in seen:
            errors.append(f'text_pred.jsonl: нет записи для {doc_id}')
    return len(rows), entities


def _page_sizes(path):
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


def check_images(input_dir, output_dir, errors, warnings):
    images_dir = input_dir / 'images'
    if not images_dir.is_dir():
        images_dir = input_dir / 'imgs'
    if not images_dir.is_dir():
        errors.append(f'нет каталога images в {input_dir}')
        return 0, 0
    pages = {}
    stems = set()
    for path in sorted(images_dir.iterdir()):
        if (not path.is_file() or path.name.startswith('.')
                or path.suffix.lower() not in IMAGE_SUFFIXES):
            continue
        doc_id = path.stem
        if doc_id in stems:
            errors.append(f'повтор id файла {doc_id}')
        stems.add(doc_id)
        sizes = _page_sizes(path)
        for page, (width, height) in enumerate(sizes):
            pages[(doc_id, page)] = (width, height)

    rows = _read_jsonl(output_dir / 'img_pred.jsonl', errors)
    seen = set()
    entities = 0
    for number, row in enumerate(rows, 1):
        label = f'img_pred.jsonl, строка {number}'
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            errors.append(f'{label}: нет id')
            continue
        doc_id, page = row.get('id'), row.get('page')
        if not _is_int(page):
            errors.append(f'{label}: page не целое')
            continue
        key = (doc_id, page)
        if key in seen:
            errors.append(f'{label}: повтор пары {key}')
        seen.add(key)
        if key not in pages:
            errors.append(f'{label}: лишняя запись {key}')
            continue
        ents = row.get('entities')
        if not isinstance(ents, list):
            errors.append(f'{label}: entities не массив')
            continue
        entities += len(ents)
        width, height = pages[key]
        for ent in ents:
            _check_entity(ent, f'изображение {doc_id} страница {page}', errors)
            if not isinstance(ent, dict):
                continue
            box = ent.get('bbox')
            if (not isinstance(box, (list, tuple)) or len(box) != 4
                    or not all(_is_number(v) for v in box)):
                errors.append(f'изображение {doc_id} страница {page}: неверный bbox {box!r}')
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if x1 >= x2 or y1 >= y2:
                errors.append(f'изображение {doc_id} страница {page}: bbox нулевой площади {box!r}')
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                warnings.append(
                    f'изображение {doc_id} страница {page}: bbox вне страницы {box!r} при {width} на {height}')
    for key in pages:
        if key not in seen:
            errors.append(f'img_pred.jsonl: нет записи для {key[0]} страница {key[1]}')
    return len(rows), entities


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    errors, warnings = [], []
    text_rows, text_entities = check_text(input_dir, output_dir, errors)
    image_rows, image_entities = check_images(input_dir, output_dir, errors, warnings)
    print(f'текстовых записей {text_rows}, сущностей {text_entities}')
    print(f'страничных записей {image_rows}, сущностей {image_entities}')
    print(f'ошибок {len(errors)}, предупреждений {len(warnings)}')
    for item in errors[:30]:
        print('  ERR ', item)
    for item in warnings[:30]:
        print('  WARN', item)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
