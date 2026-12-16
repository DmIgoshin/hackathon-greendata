#!/usr/bin/env python3
"""Считает парный бутстрэп прироста Jeff по документам выбранного сплита."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from full_pipeline_common import (
    box_iou,
    candidate_id,
    image_gold_map,
    image_prediction_map,
    load_classes,
    load_image_records,
    load_manifest,
    load_text_records,
    merge_records,
    overall_score,
    read_jsonl,
    score_entities,
    span_iou,
    text_gold_map,
    text_prediction_map,
)
from score_full_pipeline import component_records, load_probabilities

MODALITIES = ('text', 'image')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--texts', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--classes', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--variant', default='adapter')
    parser.add_argument('--threshold', type=float, default=0.3)
    parser.add_argument('--apply-to', choices=('all', 'text', 'image'), default='all')
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path)
    return parser.parse_args()


def apply_probabilities(records, probabilities, threshold):
    return [
        record for record in records
        if probabilities[candidate_id(record['doc_id'], record['start'], record['end'], record['type'])] >= threshold
    ]


def filter_components(components, probabilities, threshold, apply_to):
    result = {}
    for modality in MODALITIES:
        records = components[modality]['gliner']
        if apply_to == 'all' or apply_to == modality:
            result[modality] = apply_probabilities(records, probabilities, threshold)
        else:
            result[modality] = records
    return result


def merge_components(components, gliner):
    return {
        'text': merge_records(components['text']['regex'], components['text']['rules'], gliner['text']),
        'image': merge_records(components['image']['regex'], components['image']['rules'], gliner['image']),
    }


def point_metrics(merged, gold, classes):
    text = score_entities(gold['text'], text_prediction_map(merged['text']), classes, span_iou)
    image = score_entities(gold['image'], image_prediction_map(merged['image']), classes, box_iou)
    return {
        'Q_text': text['macro_score'],
        'Q_img': image['macro_score'],
        'Score': overall_score(text, image),
    }


def contribution_matrix(gold_map, docs, pred_map, classes, class_index, iou_func):
    index = {doc_id: position for position, doc_id in enumerate(docs)}
    matrix = np.zeros((len(docs), len(classes), 4), dtype=np.float64)
    for doc_id, gold_items in gold_map.items():
        pred_items = pred_map.get(doc_id, [])
        for type_code in classes:
            gold_values = [value for value, gold_type in gold_items if gold_type == type_code]
            pred_values = [value for value, pred_type in pred_items if pred_type == type_code]
            if not gold_values and not pred_values:
                continue
            pairs = sorted(
                (
                    (iou_func(gold_value, pred_value), gold_position, pred_position)
                    for gold_position, gold_value in enumerate(gold_values)
                    for pred_position, pred_value in enumerate(pred_values)
                ),
                reverse=True,
            )
            used_gold = set()
            used_pred = set()
            true_positive = 0
            iou_sum = 0.0
            for value, gold_position, pred_position in pairs:
                if value < 0.5 or gold_position in used_gold or pred_position in used_pred:
                    continue
                used_gold.add(gold_position)
                used_pred.add(pred_position)
                true_positive += 1
                iou_sum += value
            row = matrix[index[doc_id], class_index[type_code]]
            row[0] = true_positive
            row[1] = len(pred_values) - true_positive
            row[2] = len(gold_values) - true_positive
            row[3] = iou_sum
    return matrix


def modality_contribution(gold, merged, modality, classes, class_index):
    if modality == 'text':
        return contribution_matrix(
            gold['text'],
            list(gold['text']),
            text_prediction_map(merged['text']),
            classes,
            class_index,
            span_iou,
        )
    return contribution_matrix(
        gold['image'],
        list(gold['image']),
        image_prediction_map(merged['image']),
        classes,
        class_index,
        box_iou,
    )


def macro_per_replicate(totals):
    true_positive = totals[:, :, 0]
    false_positive = totals[:, :, 1]
    false_negative = totals[:, :, 2]
    iou_sum = totals[:, :, 3]
    precision = np.divide(
        true_positive,
        true_positive + false_positive,
        out=np.zeros_like(true_positive),
        where=(true_positive + false_positive) > 0,
    )
    recall = np.divide(
        true_positive,
        true_positive + false_negative,
        out=np.zeros_like(true_positive),
        where=(true_positive + false_negative) > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) > 0,
    )
    mean_iou = np.divide(
        iou_sum,
        true_positive,
        out=np.zeros_like(true_positive),
        where=true_positive > 0,
    )
    score = f1 * mean_iou
    included = (true_positive + false_positive + false_negative) > 0
    counts = included.sum(axis=1)
    return np.divide(
        score.sum(axis=1),
        counts,
        out=np.zeros_like(counts, dtype=np.float64),
        where=counts > 0,
    )


def bootstrap(no_arrays, variant_arrays, doc_counts, replicates, seed):
    rng = np.random.default_rng(seed)
    samples = {}
    for modality in MODALITIES:
        size = doc_counts[modality]
        indices = rng.integers(0, size, size=(replicates, size))
        one_hot = np.zeros((replicates, size), dtype=np.float64)
        np.add.at(one_hot, (np.arange(replicates)[:, None], indices), 1.0)
        samples[modality] = one_hot

    def score(arrays):
        result = 0.0
        for modality, weight in (('text', 0.7), ('image', 0.3)):
            totals = np.einsum('rd,dcf->rcf', samples[modality], arrays[modality])
            result = result + weight * macro_per_replicate(totals)
        return result

    no_jeff = score(no_arrays)
    variant = score(variant_arrays)
    difference = variant - no_jeff
    return {
        'replicates': replicates,
        'seed': seed,
        'variant_better_share': round(float((difference > 0).mean()), 4),
        'no_jeff_better_share': round(float((difference < 0).mean()), 4),
        'mean_diff': round(float(difference.mean()), 6),
        'ci95': [
            round(float(np.quantile(difference, 0.025)), 6),
            round(float(np.quantile(difference, 0.975)), 6),
        ],
    }


def row_metrics(rows, probabilities, threshold, apply_to):
    true_positive = false_positive = false_negative = true_negative = 0
    for row in rows:
        modality = row['source']['modality']
        applied = apply_to == 'all' or apply_to == modality
        predicted = probabilities[row['id']] >= threshold if applied else True
        actual = row['label'] == 'yes'
        if predicted and actual:
            true_positive += 1
        elif predicted:
            false_positive += 1
        elif actual:
            false_negative += 1
        else:
            true_negative += 1
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'tp': true_positive,
        'fp': false_positive,
        'fn': false_negative,
        'tn': true_negative,
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
    }


def accept_all_metrics(rows):
    positives = sum(1 for row in rows if row['label'] == 'yes')
    precision = positives / len(rows) if rows else 0.0
    f1 = 2 * precision / (1 + precision) if precision else 0.0
    return {'positives': positives, 'precision': round(precision, 4), 'recall': 1.0, 'f1': round(f1, 4)}


def rejected_counts(rows, probabilities, threshold, apply_to):
    result = {modality: Counter() for modality in MODALITIES}
    for row in rows:
        modality = row['source']['modality']
        applied = apply_to == 'all' or apply_to == modality
        if applied and probabilities[row['id']] < threshold:
            result[modality][row['label']] += 1
    return {modality: dict(counter) for modality, counter in result.items()}


def main():
    args = parse_args()
    manifest = load_manifest(args.manifest)
    classes = load_classes(args.classes)
    text_docs = load_text_records(args.texts, manifest)
    image_docs = load_image_records(args.images, manifest)
    gold = {
        'text': text_gold_map({doc_id: doc for doc_id, doc in text_docs.items() if doc['split'] == args.split}),
        'image': image_gold_map({doc_id: doc for doc_id, doc in image_docs.items() if doc['split'] == args.split}),
    }
    components = component_records(args.work_dir, args.split)
    probabilities = load_probabilities(args.eval_dir / f'{args.variant}_{args.split}.predictions.jsonl')
    baseline_gliner = {modality: components[modality]['gliner'] for modality in MODALITIES}
    filtered_gliner = filter_components(components, probabilities, args.threshold, args.apply_to)
    baseline_merged = merge_components(components, baseline_gliner)
    variant_merged = merge_components(components, filtered_gliner)

    class_index = {type_code: position for position, type_code in enumerate(classes)}
    baseline_arrays = {
        modality: modality_contribution(gold, baseline_merged, modality, classes, class_index)
        for modality in MODALITIES
    }
    variant_arrays = {
        modality: modality_contribution(gold, variant_merged, modality, classes, class_index)
        for modality in MODALITIES
    }
    rows = list(read_jsonl(args.work_dir / 'data' / f'rows_{args.split}_ner.jsonl'))
    result = {
        'split': args.split,
        'variant': args.variant,
        'threshold': args.threshold,
        'apply_to': args.apply_to,
        'no_jeff': point_metrics(baseline_merged, gold, classes),
        'jeff': point_metrics(variant_merged, gold, classes),
        'rows': {
            'accept_all': accept_all_metrics(rows),
            'filtered': row_metrics(rows, probabilities, args.threshold, args.apply_to),
            'rejected': rejected_counts(rows, probabilities, args.threshold, args.apply_to),
        },
        'bootstrap': bootstrap(
            baseline_arrays,
            variant_arrays,
            {modality: len(gold[modality]) for modality in MODALITIES},
            args.replicates,
            args.seed,
        ),
    }
    result['score_diff'] = round(result['jeff']['Score'] - result['no_jeff']['Score'], 4)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
