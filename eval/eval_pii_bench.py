"""Сопоставляет предсказания решения с разметкой PII-Bench и считает адаптированные метрики.

PII-Bench размечен по другим классам и другой гранулярности. NAME одной сущностью,
ADDRESS одним промежутком, паспорт целиком. Для сравнения компоненты ФИО и адреса
склеиваются в один промежуток, серия и номер паспорта тоже. КПП в списке 51 класса
заказчика отсутствует и из оценки исключён.

Считаются точное совпадение границ, мягкое совпадение по IoU не ниже 0.5 и Q по
формуле заказчика. Разметку PII-Bench используйте только для оценки.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

NAME = {'ФАМИЛИЯ', 'ИМЯ', 'ОТЧЕСТВО'}
ADDRESS = {'ИНДЕКС', 'СТРАНА', 'ГОРОД', 'УЛИЦА', 'ДОМ_КВАРТИРА', 'МЕСТОПОЛОЖЕНИЕ'}
PASSPORT = {'ПАСПОРТ_СЕРИЯ', 'ПАСПОРТ_НОМЕР'}
DIRECT = {
    'EMAIL': 'EMAIL',
    'ТЕЛЕФОН': 'PHONE_NUMBER',
    'КАРТА_PAN': 'BANK_CARD_NUMBER',
    'КАРТА_CVV': 'CVC',
    'СНИЛС': 'SNILS',
    'ТОКЕН': 'TOKEN',
    'ИНН_ФЛ': 'INN',
    'ИНН_ЮЛ': 'INN',
    'ОГРН': 'OGRN',
}
KPP = 'KPP'
BENCH_TYPES = ('NAME', 'PHONE_NUMBER', 'EMAIL', 'ADDRESS', 'BANK_CARD_NUMBER',
               'CVC', 'INN', 'OGRN', 'OGRNIP', 'SNILS', 'PASSPORT_NUMBER', 'TOKEN')
GAP_OK = re.compile(r'^[\s,.;:()№\-–—]*$')


def gap_ok(text, a, b):
    return bool(GAP_OK.match(text[a:b]))


def merge_group(items, text, out_type):
    """Склеивает соседние предсказания одного смыслового типа в один промежуток."""
    items = sorted(items, key=lambda item: (item[0], item[1]))
    out = []
    for start, end in items:
        if out and gap_ok(text, out[-1][1], start):
            out[-1] = (out[-1][0], max(out[-1][1], end), out_type)
        else:
            out.append((start, end, out_type))
    return out


def map_prediction(text, entities):
    """Переводит классы заказчика в типы PII-Bench и склеивает компоненты."""
    local = []
    for row in entities:
        cls = row.get('type')
        start, end = row.get('start'), row.get('end')
        if cls in NAME:
            local.append(('NAME', start, end))
        elif cls in ADDRESS:
            local.append(('ADDRESS', start, end))
        elif cls in PASSPORT:
            local.append(('PASSPORT_NUMBER', start, end))
        elif cls in DIRECT:
            mapped = DIRECT[cls]
            if cls == 'ОГРН':
                digits = re.sub(r'\D', '', text[start:end])
                mapped = 'OGRNIP' if len(digits) == 15 else 'OGRN'
            local.append((mapped, start, end))
    out = []
    for mapped in ('NAME', 'ADDRESS', 'PASSPORT_NUMBER', *DIRECT.values()):
        rows = [(start, end) for small, start, end in local if small == mapped]
        if rows:
            out.extend(merge_group(rows, text, mapped))
    return sorted(set(out))


def span_iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union else 0.0


def greedy_pairs(preds, golds):
    edges = []
    for i, p in enumerate(preds):
        for j, g in enumerate(golds):
            value = span_iou(p, g)
            if value >= 0.5:
                edges.append((value, i, j))
    edges.sort(reverse=True)
    used_i, used_j, pairs = set(), set(), []
    for value, i, j in edges:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j))
    return pairs


def counts(rows):
    """Возвращает точные, мягкие и ошибочные количества по каждому типу."""
    result = {}
    for kind in BENCH_TYPES:
        exact_tp = exact_fp = exact_fn = 0
        soft_tp = soft_fp = soft_fn = 0
        iou_sum = 0.0
        for preds, golds in rows[kind]:
            gold_span = {(s, e) for s, e, _ in golds}
            pred_span = {(s, e) for s, e, _ in preds}
            exact_tp += len(gold_span & pred_span)
            exact_fp += len(pred_span - gold_span)
            exact_fn += len(gold_span - pred_span)
            pairs = greedy_pairs([(s, e) for s, e, _ in preds],
                                 [(s, e) for s, e, _ in golds])
            soft_tp += len(pairs)
            soft_fp += len(preds) - len(pairs)
            soft_fn += len(golds) - len(pairs)
            iou_sum += sum(span_iou(preds[i][:2], golds[j][:2]) for i, j in pairs)
        exact_f1 = (2 * exact_tp / (2 * exact_tp + exact_fp + exact_fn)
                    if 2 * exact_tp + exact_fp + exact_fn else 0.0)
        soft_f1 = (2 * soft_tp / (2 * soft_tp + soft_fp + soft_fn)
                   if 2 * soft_tp + soft_fp + soft_fn else 0.0)
        avg_iou = iou_sum / soft_tp if soft_tp else 0.0
        result[kind] = {
            'exact_tp': exact_tp, 'exact_fp': exact_fp, 'exact_fn': exact_fn,
            'exact_f1': round(exact_f1, 4), 'soft_tp': soft_tp, 'soft_fp': soft_fp,
            'soft_fn': soft_fn, 'soft_f1': round(soft_f1, 4),
            'mean_iou': round(avg_iou, 4), 'q': round(soft_f1 * avg_iou, 4),
        }
    return result


def summarize(types):
    """Сводит 12 типов в micro и macro метрики."""
    exact_tp = sum(item['exact_tp'] for item in types.values())
    exact_fp = sum(item['exact_fp'] for item in types.values())
    exact_fn = sum(item['exact_fn'] for item in types.values())
    soft_tp = sum(item['soft_tp'] for item in types.values())
    soft_fp = sum(item['soft_fp'] for item in types.values())
    soft_fn = sum(item['soft_fn'] for item in types.values())
    exact_micro = 2 * exact_tp / (2 * exact_tp + exact_fp + exact_fn)
    soft_micro = 2 * soft_tp / (2 * soft_tp + soft_fp + soft_fn)
    iou_sum = sum(item['mean_iou'] * item['soft_tp'] for item in types.values())
    return {
        'types': len(BENCH_TYPES),
        'exact_micro_f1': round(exact_micro, 4),
        'exact_macro_f1': round(sum(item['exact_f1'] for item in types.values()) / len(BENCH_TYPES), 4),
        'soft_micro_f1': round(soft_micro, 4),
        'soft_macro_f1': round(sum(item['soft_f1'] for item in types.values()) / len(BENCH_TYPES), 4),
        'mean_iou': round(iou_sum / soft_tp if soft_tp else 0.0, 4),
        'macro_q': round(sum(item['q'] for item in types.values()) / len(BENCH_TYPES), 4),
    }


def to_md(data):
    summary = data['summary']
    lines = [
        '# PII-Bench: адаптированная оценка текстовой ветки',
        '',
        'Набор содержит только тексты. Классы переведены в 12 типов PII-Bench. '
        'Это не официальный score набора.',
        '',
        '| Показатель | Значение |',
        '|---|---:|',
        f"| Примеров | {data['examples']} |",
        f"| Типов | {summary['types']} |",
        f"| Exact micro F1 | {summary['exact_micro_f1']:.4f} |",
        f"| Exact macro F1 | {summary['exact_macro_f1']:.4f} |",
        f"| Soft micro F1 | {summary['soft_micro_f1']:.4f} |",
        f"| Soft macro F1 | {summary['soft_macro_f1']:.4f} |",
        f"| Средний IoU | {summary['mean_iou']:.4f} |",
        f"| Macro Q по 12 типам | {summary['macro_q']:.4f} |",
        '',
        '## Типы',
        '',
        '| Тип | Exact F1 | Soft F1 | IoU | Q | Soft TP | Soft FP | Soft FN |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for kind in BENCH_TYPES:
        item = data['types'][kind]
        lines.append(
            f"| {kind} | {item['exact_f1']:.4f} | {item['soft_f1']:.4f} | "
            f"{item['mean_iou']:.4f} | {item['q']:.4f} | {item['soft_tp']} | "
            f"{item['soft_fp']} | {item['soft_fn']} |"
        )
    lines.extend(['', '## Сплиты', '', '| Сплит | Macro Q | Soft macro F1 | Exact macro F1 |',
                  '|---|---:|---:|---:|'])
    for name, part in data['split'].items():
        value = part['summary']
        lines.append(
            f"| {name} | {value['macro_q']:.4f} | {value['soft_macro_f1']:.4f} | "
            f"{value['exact_macro_f1']:.4f} |"
        )
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred', type=Path, required=True)
    parser.add_argument('--entity-parquet', type=Path, required=True)
    parser.add_argument('--domain-parquet', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--md', type=Path)
    args = parser.parse_args()

    frames = []
    for path, split in ((args.entity_parquet, 'entity'),
                        (args.domain_parquet, 'domain')):
        frame = pd.read_parquet(path)
        frame['split_name'] = split
        frames.append(frame)
    labels = pd.concat(frames, ignore_index=True)
    preds = {}
    for line in args.pred.open(encoding='utf-8'):
        if line.strip():
            row = json.loads(line)
            preds[row['id']] = row.get('entities', [])

    rows = defaultdict(list)
    split_rows = {name: defaultdict(list) for name in ('entity', 'domain')}
    for _, row in labels.iterrows():
        text = row['text']
        gold = []
        for ent in row['entities']:
            if ent['type'] != KPP:
                gold.append((ent['start'], ent['end'], ent['type']))
        found = map_prediction(text, preds.get(row['id'], []))
        for kind in BENCH_TYPES:
            p = [item for item in found if item[2] == kind]
            g = [item for item in gold if item[2] == kind]
            if p or g:
                rows[kind].append((p, g))
                split_rows[row['split_name']][kind].append((p, g))
    summary = counts(rows)
    result = {
        'examples': len(labels),
        'types': summary,
        'summary': summarize(summary),
        'split': {},
    }
    for name, value in split_rows.items():
        part = counts(value)
        result['split'][name] = {'types': part, 'summary': summarize(part)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    if args.md:
        args.md.write_text(to_md(result), encoding='utf-8')
    print('тип                exact F1   soft F1   Q       TP   FP   FN')
    for kind in BENCH_TYPES:
        item = result['types'][kind]
        print(f"{kind:18} {item['exact_f1']:8.4f} {item['soft_f1']:9.4f} {item['q']:7.4f} "
              f"{item['soft_tp']:5} {item['soft_fp']:4} {item['soft_fn']:4}")
    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
    print('файл', args.out)


if __name__ == '__main__':
    main()
