#!/usr/bin/env python3
"""Готовит предсказания GLiNER, регулярок и правил для текстов dataset_v2."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--texts', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--pipeline-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def read_manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return {row['doc_id']: row['split'] for row in csv.DictReader(handle)}


def read_docs(path, splits, manifest, limit):
    by_split = {split: [] for split in splits}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            split = manifest.get(record['doc_id'])
            if split in by_split:
                by_split[split].append(record)
    if limit > 0:
        for split in by_split:
            by_split[split] = by_split[split][:limit]
    return by_split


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


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')


def main():
    args = parse_args()
    sys.path.insert(0, str(args.pipeline_dir))
    from detectors.gliner import find as gliner_find
    from detectors.regex_reference import find as regex_find
    from pii_rules.greendata import find as rules_find

    manifest = read_manifest(args.manifest)
    docs_by_split = read_docs(
        args.texts,
        args.splits,
        manifest,
        args.limit,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        paths = {
            'gliner': args.out_dir / f'gliner_{split}.jsonl',
            'regex': args.out_dir / f'regex_{split}.jsonl',
            'rules': args.out_dir / f'rules_{split}.jsonl',
        }
        if not args.force and all(path.exists() for path in paths.values()):
            print(split, 'уже есть, пропускаю', flush=True)
            continue
        gliner_records = []
        regex_records = []
        rules_records = []
        docs = docs_by_split[split]
        for index, record in enumerate(docs, 1):
            doc_id = record['doc_id']
            text = record['text']
            for start, end, type_code, confidence in deduplicate_gliner(
                gliner_find(text, adapter=str(args.adapter))
            ):
                gliner_records.append({
                    'doc_id': doc_id,
                    'start': start,
                    'end': end,
                    'type': type_code,
                    'confidence': confidence,
                })
            for start, end, type_code in regex_find(text):
                regex_records.append({
                    'doc_id': doc_id,
                    'start': start,
                    'end': end,
                    'type': type_code,
                    'confidence': 1.0,
                })
            for start, end, type_code in rules_find(text):
                rules_records.append({
                    'doc_id': doc_id,
                    'start': start,
                    'end': end,
                    'type': type_code,
                    'confidence': 1.0,
                })
            if index % 50 == 0 or index == len(docs):
                print(split, index, len(docs), flush=True)
        write_jsonl(paths['gliner'], gliner_records)
        write_jsonl(paths['regex'], regex_records)
        write_jsonl(paths['rules'], rules_records)
        print(split, 'готово', len(gliner_records), len(regex_records), len(rules_records), flush=True)


if __name__ == '__main__':
    main()
