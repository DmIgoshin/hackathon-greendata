"""Готовит текст PII-Bench как вход contract predict.py.

Тексты PII-Bench не входят в репозиторий. Нужны два parquet-файла из локальной
копии набора, полученной по условиям evaluation-only. Скрипт пишет text_input.jsonl
и пустой каталог images, чтобы predict.py принял вход по обычному контракту.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_frames(entity_path, domain_path):
    frames = []
    for path, name in ((entity_path, 'entity'), (domain_path, 'domain')):
        frame = pd.read_parquet(path)
        frame = frame[['id', 'text']].copy()
        frame['split'] = name
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    if result['id'].duplicated().any():
        raise ValueError('В двух split повторяются id')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entity-parquet', type=Path, required=True)
    parser.add_argument('--domain-parquet', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    frame = read_frames(args.entity_parquet, args.domain_parquet)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'images').mkdir(exist_ok=True)
    with (args.out / 'text_input.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
        for row in frame.itertuples(index=False):
            handle.write(json.dumps({'id': row.id, 'text': row.text}, ensure_ascii=False) + '\n')
    metadata = {
        'records': len(frame),
        'entity_parquet_sha256': sha256(args.entity_parquet),
        'domain_parquet_sha256': sha256(args.domain_parquet),
    }
    (args.out / 'source.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
