"""Готовит test dataset_v2 как вход и метки для metric.py."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from customer_classes import CATEGORY


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def test_manifest(manifest_path):
    with manifest_path.open(newline='', encoding='utf-8') as handle:
        rows = [row for row in csv.DictReader(handle) if row['split'] == 'test']
    text_ids = {row['doc_id'] for row in rows if row['modality'] == 'text'}
    image_ids = {row['doc_id'] for row in rows if row['modality'] == 'image'}
    if len(text_ids) != 600 or len(image_ids) != 116:
        raise ValueError(f'Неожиданный размер test: text={len(text_ids)}, image={len(image_ids)}')
    return rows, text_ids, image_ids


def text_rows(dataset, text_ids):
    rows = []
    for row in read_jsonl(dataset / 'annotations' / 'texts.jsonl'):
        if row['doc_id'] not in text_ids:
            continue
        entities = [
            {key: ent[key] for key in ('start', 'end', 'type', 'text') if key in ent}
            for ent in row['entities']
            if ent.get('type') in CATEGORY
        ]
        rows.append({'id': row['doc_id'], 'text': row['text'], 'entities': entities})
    found = {row['id'] for row in rows}
    if found != text_ids:
        raise ValueError(f'Не совпали текстовые id, отсутствуют {sorted(text_ids - found)[:5]}')
    return rows


def image_rows(dataset, image_ids, manifest_by_doc):
    rows = []
    for row in read_jsonl(dataset / 'annotations' / 'images.jsonl'):
        if row['doc_id'] not in image_ids:
            continue
        manifest_row = manifest_by_doc[row['doc_id']]
        if manifest_row['file'] != row['file']:
            raise ValueError(f'Путь не совпал для {row["doc_id"]}')
        source = dataset / row['file']
        if not source.is_file():
            raise FileNotFoundError(source)
        is_pdf = source.suffix.lower() == '.pdf'
        page = int(row['page']) - 1
        doc_id = source.stem if is_pdf else row['doc_id']
        entities = [
            {key: ent[key] for key in ('bbox', 'type', 'text') if key in ent}
            for ent in row['entities']
            if ent.get('type') in CATEGORY
        ]
        rows.append({
            'source': source,
            'doc_id': doc_id,
            'page': page,
            'width': row['width'],
            'height': row['height'],
            'entities': entities,
            'annotation_id': row['doc_id'],
        })
    found = {row['annotation_id'] for row in rows}
    if found != image_ids:
        raise ValueError(f'Не совпали image id, отсутствуют {sorted(image_ids - found)[:5]}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset_v2')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'dataset_v2' / 'manifest.csv')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    manifest_rows, text_ids, image_ids = test_manifest(args.manifest)
    texts = text_rows(args.dataset, text_ids)
    source_rows = image_rows(
        args.dataset,
        image_ids,
        {row['doc_id']: row for row in manifest_rows if row['modality'] == 'image'},
    )

    input_dir = args.out / 'input'
    labels_dir = args.out / 'labels'
    image_dir = input_dir / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(input_dir / 'text_input.jsonl',
                ({'id': row['id'], 'text': row['text']} for row in texts))
    write_jsonl(labels_dir / 'text_labels.jsonl',
                ({'id': row['id'], 'entities': row['entities']} for row in texts))

    by_name = defaultdict(dict)
    for row in source_rows:
        by_name[row['source'].name][row['source']] = row['source']
    collisions = {name: rows for name, rows in by_name.items() if len(rows) > 1}
    if collisions:
        raise ValueError(f'Одинаковые имена файлов: {sorted(collisions)[:5]}')
    for name, sources in by_name.items():
        target = image_dir / name
        if target.exists() or target.is_symlink():
            target.unlink()
        os.link(next(iter(sources)).resolve(), target)

    image_labels = []
    for row in sorted(source_rows, key=lambda item: (item['doc_id'], item['page'])):
        image_labels.append({
            'id': row['doc_id'],
            'page': row['page'],
            'width': row['width'],
            'height': row['height'],
            'entities': row['entities'],
        })
    write_jsonl(labels_dir / 'imgs_labels.jsonl', image_labels)

    summary = {
        'texts': len(texts),
        'image_files': len(by_name),
        'image_pages': len(image_labels),
        'image_entity_rows': sum(len(row['entities']) for row in image_labels),
        'text_entity_rows': sum(len(row['entities']) for row in texts),
        'excluded_text_entities': sum(
            1 for row in read_jsonl(args.dataset / 'annotations' / 'texts.jsonl')
            if row['doc_id'] in text_ids
            for ent in row['entities'] if ent.get('type') not in CATEGORY
        ),
        'excluded_image_entities': sum(
            1 for row in read_jsonl(args.dataset / 'annotations' / 'images.jsonl')
            if row['doc_id'] in image_ids
            for ent in row['entities'] if ent.get('type') not in CATEGORY
        ),
    }
    (args.out / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
