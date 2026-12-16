#!/usr/bin/env python3
"""Собирает строки Jeff по кандидатам GLiNER для текста, изображений и PDF."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from full_pipeline_common import (
    build_image_rows,
    build_text_rows,
    load_dev_families,
    load_image_records,
    load_manifest,
    load_page_texts,
    load_text_records,
    read_jsonl,
    split_train_dev,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--texts', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--text-ner-dir', type=Path, required=True)
    parser.add_argument('--image-ner-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--dev-families', type=Path)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--window', type=int, default=400)
    parser.add_argument('--dev-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def print_counts(name, rows):
    labels = Counter(row['label'] for row in rows)
    modalities = Counter(row['source']['modality'] for row in rows)
    print(name, len(rows), dict(labels), dict(modalities))


def main():
    args = parse_args()
    manifest = load_manifest(args.manifest)
    text_docs = load_text_records(args.texts, manifest)
    image_docs = load_image_records(args.images, manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = []
    for split in args.splits:
        split_text_docs = {doc_id: doc for doc_id, doc in text_docs.items() if doc['split'] == split}
        split_image_docs = {doc_id: doc for doc_id, doc in image_docs.items() if doc['split'] == split}
        text_candidates = list(read_jsonl(args.text_ner_dir / f'gliner_{split}.jsonl'))
        image_candidates = list(read_jsonl(args.image_ner_dir / f'gliner_{split}.jsonl'))
        page_texts = load_page_texts(args.image_ner_dir / f'page_text_{split}.jsonl')
        text_rows = build_text_rows(split_text_docs, text_candidates, args.window)
        image_rows = build_image_rows(split_image_docs, image_candidates, page_texts, args.window)
        rows = text_rows + image_rows
        identifiers = [row['id'] for row in rows]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError(f'Повторяются id строк в сплите {split}')
        print_counts(f'{split} text', text_rows)
        print_counts(f'{split} image', image_rows)
        if split == 'train':
            train_rows = rows
        else:
            write_jsonl(args.out_dir / f'rows_{split}_ner.jsonl', rows)
            print_counts(f'{split} all', rows)
    if train_rows:
        dev_families = load_dev_families(args.dev_families) if args.dev_families else None
        train_part, dev_part = split_train_dev(
            train_rows,
            dev_families,
            args.dev_fraction,
            args.seed,
        )
        write_jsonl(args.out_dir / 'rows_train_ner.jsonl', train_part)
        write_jsonl(args.out_dir / 'rows_dev_ner.jsonl', dev_part)
        print_counts('train part', train_part)
        print_counts('dev part', dev_part)


if __name__ == '__main__':
    main()
