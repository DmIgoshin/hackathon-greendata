#!/usr/bin/env python3
"""Готовит предсказания GLiNER, регулярок и правил для изображений и PDF."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from full_pipeline_common import load_manifest, read_jsonl, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--pipeline-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--limit-files', type=int, default=0)
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def deduplicate_gliner(candidates):
    best = {}
    for start, end, type_code, confidence in candidates:
        key = (start, end, type_code)
        if key not in best or confidence > best[key]:
            best[key] = confidence
    return [
        (start, end, type_code, confidence)
        for (start, end, type_code), confidence in sorted(best.items())
    ]


def page_components(page, regex_find, rules_find, gliner_find, entity_boxes, adapter):
    """Кандидаты страницы с рамками. Возвращает словарь kind -> список записей."""
    text = page['text']
    result = {'gliner': [], 'regex': [], 'rules': []}
    for start, end, type_code, confidence in deduplicate_gliner(gliner_find(text, adapter=str(adapter))):
        boxes = entity_boxes(page, start, end)
        if boxes:
            result['gliner'].append({
                'start': start,
                'end': end,
                'type': type_code,
                'confidence': confidence,
                'bbox': boxes[0],
            })
    for kind, finder in (('regex', regex_find), ('rules', rules_find)):
        for start, end, type_code in finder(text):
            boxes = entity_boxes(page, start, end)
            if boxes:
                result[kind].append({
                    'start': start,
                    'end': end,
                    'type': type_code,
                    'confidence': 1.0,
                    'bbox': boxes[0],
                })
    return result


def main():
    args = parse_args()
    if shutil.which('tesseract') is None:
        raise RuntimeError('Не найден tesseract. Установите tesseract-ocr и tesseract-ocr-rus.')
    sys.path.insert(0, str(args.pipeline_dir))
    from detectors.gliner import find as gliner_find
    from detectors.regex_reference import find as regex_find
    from layer1 import entity_boxes, extract
    from pii_rules.greendata import find as rules_find

    manifest = load_manifest(args.manifest)
    records = [
        record
        for record in read_jsonl(args.images)
        if manifest.get(record['doc_id']) in args.splits
    ]
    groups = defaultdict(list)
    for record in records:
        groups[record['file']].append(record)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        paths = {
            'gliner': args.out_dir / f'gliner_{split}.jsonl',
            'regex': args.out_dir / f'regex_{split}.jsonl',
            'rules': args.out_dir / f'rules_{split}.jsonl',
            'page_text': args.out_dir / f'page_text_{split}.jsonl',
        }
        if not args.force and all(path.exists() for path in paths.values()):
            print(split, 'уже есть, пропускаю', flush=True)
            continue
        split_files = [
            (file_path, file_records)
            for file_path, file_records in groups.items()
            if manifest[file_records[0]['doc_id']] == split
        ]
        if args.limit_files > 0:
            split_files = split_files[:args.limit_files]
        component_records = {'gliner': [], 'regex': [], 'rules': []}
        page_text_records = []
        for index, (file_path, file_records) in enumerate(split_files, 1):
            extraction = extract(args.data_dir / file_path)
            for record in file_records:
                page = extraction['pages'][int(record['page']) - 1]
                if (page.get('width'), page.get('height')) != (record.get('width'), record.get('height')):
                    print('Размер страницы не совпал', record['doc_id'], flush=True)
                parts = page_components(
                    page,
                    regex_find,
                    rules_find,
                    gliner_find,
                    entity_boxes,
                    args.adapter,
                )
                for kind, records_part in parts.items():
                    for part in records_part:
                        component_records[kind].append({'doc_id': record['doc_id'], **part})
                page_text_records.append({
                    'doc_id': record['doc_id'],
                    'text': page['text'],
                    'page': record['page'],
                    'width': page.get('width'),
                    'height': page.get('height'),
                    'route': page.get('route'),
                    'file': file_path,
                })
            print(split, index, len(split_files), file_path, flush=True)
        for kind, name in (('gliner', 'gliner'), ('regex', 'regex'), ('rules', 'rules')):
            write_jsonl(paths[name], component_records[kind])
        write_jsonl(paths['page_text'], page_text_records)
        print(
            split,
            'готово',
            len(component_records['gliner']),
            len(component_records['regex']),
            len(component_records['rules']),
            len(page_text_records),
            flush=True,
        )


if __name__ == '__main__':
    main()
