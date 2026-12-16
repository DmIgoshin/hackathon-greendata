"""
Собирает строки для LoRA-адаптера Jeff из разметки dataset_v2.

Золотые сущности идут в положительные примеры. Негативы дают подмена типа,
случайные фрагменты и тексты без сущностей. Кандидаты NER сюда не входят,
их можно добавить после прогона NER-модели.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator


TYPE_DESCRIPTIONS = {
    'ФАМИЛИЯ': "person's last name",
    'ИМЯ': "person's first name",
    'ОТЧЕСТВО': "person's patronymic",
    'ДАТА_РОЖДЕНИЯ': 'date of birth',
    'МЕСТО_РОЖДЕНИЯ': 'place of birth',
    'СНИЛС': 'SNILS number',
    'ИНН_ФЛ': 'INN of an individual',
    'ГОРОД': 'city',
    'УЛИЦА': 'street',
    'ДОМ_КВАРТИРА': 'house, building and apartment number',
    'ИНДЕКС': 'postal index',
    'СТРАНА': 'country',
    'МЕСТОПОЛОЖЕНИЕ': 'location or region',
    'ЛОГИН': 'login',
    'ПАРОЛЬ': 'password',
    'ТОКЕН': 'access token',
    'СЧЕТ': 'personal bank account number',
    'КАРТА_PAN': 'bank card number',
    'КАРТА_CVV': 'card CVV or CVC code',
    'КАРТА_PIN': 'card PIN',
    'КАРТА_СРОК': 'card expiration date',
    'БИК': 'bank BIC',
    'БАНК': 'bank name',
    'РАСЧЕТНЫЙ_СЧЕТ': 'company settlement account',
    'КОРР_СЧЕТ': 'bank correspondent account',
    'IBAN': 'IBAN',
    'SWIFT': 'SWIFT or BIC code',
    'ЭСП': 'electronic payment instrument number',
    'ПАСПОРТ_СЕРИЯ': 'passport series',
    'ПАСПОРТ_НОМЕР': 'passport number',
    'ПАСПОРТ_КЕМ_ВЫДАН': 'passport issuing authority',
    'ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ': 'passport division code',
    'ВУ_СЕРИЯ': "driver's license series",
    'ВУ_НОМЕР': "driver's license number",
    'VIN': 'vehicle VIN',
    'ПТС': 'vehicle registration document number',
    'ГОСНОМЕР': 'vehicle registration plate',
    'ОСАГО': 'OSAGO insurance policy number',
    'ОРГАНИЗАЦИЯ': 'organization name',
    'ОТРАСЛЬ': 'industry',
    'ИНН_ЮЛ': 'INN of a legal entity',
    'ОГРН': 'OGRN company registration number',
    'ДОЛЖНОСТЬ': 'job title',
    'ЗАРПЛАТА': 'salary',
    'EMAIL': 'email address',
    'ТЕЛЕФОН': 'phone number',
    'IP': 'IP address',
    'MAC': 'MAC address',
    'URL': 'URL',
    'COOKIE': 'cookie name and value',
    'ГЕОЛОКАЦИЯ': 'geographic coordinates',
    'ЗДОРОВЬЕ': 'health information',
    'НАЦИОНАЛЬНОСТЬ': 'nationality',
    'СУДИМОСТЬ': 'criminal record',
    'БИОМЕТРИЯ': 'biometric data',
}

TYPES = tuple(TYPE_DESCRIPTIONS)

QUESTION = {
    'type': 'choice',
    'instructions': 'Is the marked span a genuine personal data entity of the given type?',
    'criteria': {
        'yes': 'The marked span is a genuine entity of this type in the text.',
        'no': 'The marked span is not an entity of this type, or its type is wrong.',
    },
}


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Читает JSON Lines построчно."""
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_manifest(path: Path) -> dict[str, str]:
    """Возвращает split документа по его идентификатору."""
    with path.open(encoding='utf-8', newline='') as handle:
        return {row['doc_id']: row['split'] for row in csv.DictReader(handle)}


def load_docs(
    texts_path: Path,
    images_path: Path,
    split_by_doc: dict[str, str],
) -> list[dict[str, Any]]:
    """Собирает документы из текстовой и визуальной разметки."""
    docs = [
        _make_doc(record, split_by_doc, 'text')
        for record in iter_jsonl(texts_path)
    ]
    docs.extend(
        _make_doc(record, split_by_doc, 'ocr_text')
        for record in iter_jsonl(images_path)
    )
    return docs


def _make_doc(
    record: dict[str, Any],
    split_by_doc: dict[str, str],
    text_key: str,
) -> dict[str, Any]:
    doc_id = record['doc_id']
    return {
        'doc_id': doc_id,
        'text': record[text_key],
        'entities': record.get('entities', []),
        'group_id': record.get('group_id', doc_id),
        'split': split_by_doc[doc_id],
        'modality': record.get('modality'),
        'subtype': record.get('subtype'),
        'file': record.get('file'),
        'page': record.get('page'),
        'origin': record.get('source'),
        'license': record.get('license'),
    }


def overlaps(span: tuple[int, int], used: list[tuple[int, int]]) -> bool:
    """Проверяет пересечение диапазона с занятыми."""
    start, end = span
    return any(start < other_end and other_start < end for other_start, other_end in used)


def locate_entities(doc: dict[str, Any]) -> list[tuple[dict[str, Any], int, int]]:
    """Находит смещения сущностей в тексте документа."""
    text = doc['text']
    used: list[tuple[int, int]] = []
    located: list[tuple[dict[str, Any], int, int]] = []
    for entity in doc['entities']:
        if 'start' in entity and 'end' in entity:
            start = entity['start']
            end = entity['end']
        else:
            needle = entity.get('text', '')
            if not needle:
                continue
            start = text.find(needle)
            while start != -1:
                end = start + len(needle)
                if not overlaps((start, end), used):
                    break
                start = text.find(needle, start + 1)
            if start == -1:
                continue
        used.append((start, end))
        located.append((entity, start, end))
    return located


def make_window(
    text: str,
    start: int,
    end: int,
    window: int,
) -> tuple[str, str]:
    """Возвращает окно с выделенным кандидатом и сам кандидат."""
    left = max(0, start - window)
    if left > 0:
        match = re.search(r'\s', text[left:start])
        if match is not None:
            left += match.end()
    right = min(len(text), end + window)
    if right < len(text):
        match = re.search(r'\s\S*$', text[end:right])
        if match is not None:
            right = end + match.start()
    candidate = text[start:end]
    marked = text[left:start] + '[[' + candidate + ']]' + text[end:right]
    return marked, candidate


def type_label(type_code: str) -> str:
    """Собирает код класса и английское описание."""
    description = TYPE_DESCRIPTIONS.get(type_code)
    if description is None:
        return type_code
    return f'{type_code} ({description})'


def make_row(
    doc: dict[str, Any],
    start: int,
    end: int,
    type_code: str,
    label: str,
    candidate_source: str,
    window: int,
    row_index: int,
) -> dict[str, Any]:
    """Формирует строку в формате Jeff."""
    marked_text, candidate = make_window(doc['text'], start, end, window)
    row_id = f"{doc['doc_id']}:{candidate_source}:{start}:{type_code}:{row_index}"
    return {
        'id': row_id,
        'suite': 'pii-verifier',
        'family': doc['group_id'],
        'state': {
            'text': marked_text,
            'candidate': candidate,
            'entity_type': type_label(type_code),
        },
        'question': QUESTION,
        'label': label,
        'target': label,
        'source': {
            'dataset': 'dataset_v2',
            'round': 'v2',
            'doc_id': doc['doc_id'],
            'split': doc['split'],
            'candidate_source': candidate_source,
            'type': type_code,
            'modality': doc['modality'],
            'subtype': doc['subtype'],
            'origin': doc['origin'],
            'license': doc['license'],
            'file': doc['file'],
            'page': doc['page'],
            'start': start,
            'end': end,
        },
    }


def sample_word_span(
    text: str,
    used: list[tuple[int, int]],
    rng: random.Random,
) -> tuple[int, int] | None:
    """Берет от одного до трех слов вне занятых диапазонов."""
    words = [(match.start(), match.end()) for match in re.finditer(r'\S+', text)]
    if not words:
        return None
    for _ in range(100):
        first = rng.randrange(len(words))
        last = min(first + rng.randint(1, 3), len(words))
        start = words[first][0]
        end = words[last - 1][1]
        if not overlaps((start, end), used):
            return start, end
    return None


def build_rows(
    data_dir: Path,
    out_dir: Path,
    seed: int,
    window: int,
    dev_fraction: float,
    random_negatives_per_doc: int,
    negatives_per_negative_doc: int,
    pilot_size: int,
) -> Counter:
    """Собирает строки, делит train на train и dev и пишет файлы."""
    rng = random.Random(seed)
    split_by_doc = load_manifest(data_dir / 'manifest.csv')
    docs = load_docs(
        data_dir / 'annotations/texts.jsonl',
        data_dir / 'annotations/images.jsonl',
        split_by_doc,
    )
    rows: dict[str, list[dict[str, Any]]] = {'train': [], 'val': [], 'test': []}
    stats: Counter = Counter()
    skipped = 0
    for doc in docs:
        text = doc['text']
        if not text.strip():
            skipped += 1
            continue
        located = locate_entities(doc)
        if not located:
            for _ in range(negatives_per_negative_doc):
                span = sample_word_span(text, [], rng)
                if span is None:
                    continue
                start, end = span
                type_code = rng.choice(TYPES)
                rows[doc['split']].append(
                    make_row(doc, start, end, type_code, 'no', 'negative_text', window, len(rows[doc['split']]))
                )
                stats['negative_text'] += 1
            continue
        used = [(start, end) for _, start, end in located]
        for entity, start, end in located:
            type_code = entity['type']
            rows[doc['split']].append(
                make_row(doc, start, end, type_code, 'yes', 'gold', window, len(rows[doc['split']]))
            )
            stats['gold'] += 1
            wrong_type = rng.choice(
                [value for value in TYPES if value != type_code]
            )
            rows[doc['split']].append(
                make_row(doc, start, end, wrong_type, 'no', 'type_confusion', window, len(rows[doc['split']]))
            )
            stats['type_confusion'] += 1
        for _ in range(random_negatives_per_doc):
            span = sample_word_span(text, used, rng)
            if span is None:
                continue
            start, end = span
            type_code = rng.choice(TYPES)
            rows[doc['split']].append(
                make_row(doc, start, end, type_code, 'no', 'random_negative', window, len(rows[doc['split']]))
            )
            stats['random_negative'] += 1
    train_groups = sorted({row['family'] for row in rows['train']})
    rng.shuffle(train_groups)
    dev_groups = set(train_groups[:round(len(train_groups) * dev_fraction)])
    rows['dev'] = [row for row in rows['train'] if row['family'] in dev_groups]
    rows['train'] = [row for row in rows['train'] if row['family'] not in dev_groups]
    pilot = _build_pilot(rows['val'], pilot_size, rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        write_jsonl(out_dir / f'rows_{split}.jsonl', split_rows)
        stats[f'split_{split}'] = len(split_rows)
    write_jsonl(out_dir / 'pilot.jsonl', pilot)
    stats['pilot'] = len(pilot)
    stats['skipped'] = skipped
    stats['docs'] = len(docs)
    stats['positives'] = sum(
        1 for split_rows in rows.values() for row in split_rows if row['label'] == 'yes'
    )
    stats['negatives'] = sum(
        1 for split_rows in rows.values() for row in split_rows if row['label'] == 'no'
    )
    (out_dir / 'stats.json').write_text(
        json.dumps(dict(stats), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return stats


def _build_pilot(
    val_rows: list[dict[str, Any]],
    pilot_size: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    positives = [row for row in val_rows if row['label'] == 'yes']
    negatives = [row for row in val_rows if row['label'] == 'no']
    count = min(pilot_size, len(positives), len(negatives))
    pilot = rng.sample(positives, count) + rng.sample(negatives, count)
    rng.shuffle(pilot)
    return pilot


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Пишет строки в JSON Lines."""
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def main() -> None:
    """Разбирает аргументы и запускает сборку."""
    parser = argparse.ArgumentParser(
        description='Собирает строки для LoRA-адаптера Jeff из dataset_v2.'
    )
    parser.add_argument(
        '--data-dir',
        type=Path,
        default=Path('data-generator/data/dataset_v2'),
    )
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=Path('Наработки команды/Джефф/data'),
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--window', type=int, default=400)
    parser.add_argument('--dev-fraction', type=float, default=0.1)
    parser.add_argument('--random-negatives-per-doc', type=int, default=1)
    parser.add_argument('--negatives-per-negative-doc', type=int, default=2)
    parser.add_argument('--pilot-size', type=int, default=100)
    args = parser.parse_args()
    stats = build_rows(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        window=args.window,
        dev_fraction=args.dev_fraction,
        random_negatives_per_doc=args.random_negatives_per_doc,
        negatives_per_negative_doc=args.negatives_per_negative_doc,
        pilot_size=args.pilot_size,
    )
    print(json.dumps(dict(stats), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
