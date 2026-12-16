"""
Убирает из train строки, которые leak-check нашел пересекающимися с dev, val и test.

Скрипт читает JSON-отчет jeff-kit leak-check с флагом --report и пишет
отфильтрованный train. Оценка и dev не меняются.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Читает отчет, удаляет пересекающиеся строки и пишет новый train."""
    parser = argparse.ArgumentParser(
        description='Убирает из train строки из отчета leak-check.'
    )
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    leaks = {
        item['train_id']
        for items in report.values()
        for item in items
    }
    rows = [
        json.loads(line)
        for line in args.rows.open(encoding='utf-8')
        if line.strip()
    ]
    kept = [row for row in rows if row['id'] not in leaks]
    with args.out.open('w', encoding='utf-8') as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    removed = len(rows) - len(kept)
    print(f'{args.rows}: {len(rows)} rows, removed {removed}, left {len(kept)}')


if __name__ == '__main__':
    main()
