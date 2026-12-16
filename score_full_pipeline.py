#!/usr/bin/env python3
"""Считает метрики каскада для текста, изображений и PDF с Jeff и без Jeff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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

GRID = [round(0.05 * index, 2) for index in range(1, 20)]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--texts', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--classes', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', required=True)
    parser.add_argument('--eval-dir', type=Path)
    parser.add_argument('--variants', nargs='*', default=[])
    parser.add_argument('--out', type=Path, required=True)
    return parser.parse_args()


def component_records(work_dir, split):
    result = {}
    for modality, folder in (('text', 'ner_text'), ('image', 'ner_image')):
        base = work_dir / folder
        result[modality] = {
            kind: list(read_jsonl(base / f'{kind}_{split}.jsonl'))
            for kind in ('gliner', 'regex', 'rules')
        }
    return result


def load_probabilities(path):
    probabilities = {}
    for record in read_jsonl(path):
        options = record['options']
        index = options.index('yes')
        probabilities[record['id']] = float(record['probabilities'][index])
    return probabilities


def classify_rows(rows, probabilities, threshold):
    tp = fp = fn = tn = 0
    for row in rows:
        predicted = probabilities[row['id']] >= threshold
        actual = row['label'] == 'yes'
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif actual and not predicted:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if rows else 0.0
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'accuracy': round(accuracy, 4),
    }


def row_metrics(rows, probabilities, threshold):
    result = {'all': classify_rows(rows, probabilities, threshold)}
    for modality in ('text', 'image'):
        subset = [row for row in rows if row['source'].get('modality') == modality]
        result[modality] = classify_rows(subset, probabilities, threshold)
    return result


def compact(result):
    return {
        'macro_score': result['macro_score'],
        'macro_f1': result['macro_f1'],
        'classes_nonzero': result['classes_nonzero'],
    }


def main():
    args = parse_args()
    manifest = load_manifest(args.manifest)
    classes = load_classes(args.classes)
    text_docs = load_text_records(args.texts, manifest)
    image_docs = load_image_records(args.images, manifest)
    gold = {}
    for split in args.splits:
        gold[split] = {
            'text': text_gold_map({doc_id: doc for doc_id, doc in text_docs.items() if doc['split'] == split}),
            'image': image_gold_map({doc_id: doc for doc_id, doc in image_docs.items() if doc['split'] == split}),
        }
    components = {split: component_records(args.work_dir, split) for split in args.splits}

    def evaluate(split, gliner_text, gliner_image):
        text = components[split]['text']
        image = components[split]['image']
        merged_text = merge_records(text['regex'], text['rules'], gliner_text)
        merged_image = merge_records(image['regex'], image['rules'], gliner_image)
        text_result = score_entities(gold[split]['text'], text_prediction_map(merged_text), classes, span_iou)
        image_result = score_entities(gold[split]['image'], image_prediction_map(merged_image), classes, box_iou)
        return {
            'text': text_result,
            'image': image_result,
            'score': overall_score(text_result, image_result),
        }

    result = {
        'splits': args.splits,
        'threshold_grid': GRID,
        'no_jeff': {},
        'thresholds': {},
        'variants': {},
        'threshold_scan': {},
    }
    for split in args.splits:
        gliner_text = components[split]['text']['gliner']
        gliner_image = components[split]['image']['gliner']
        baseline = evaluate(split, gliner_text, gliner_image)
        text_stage = score_entities(gold[split]['text'], text_prediction_map(gliner_text), classes, span_iou)
        image_stage = score_entities(gold[split]['image'], image_prediction_map(gliner_image), classes, box_iou)
        result['no_jeff'][split] = {
            **baseline,
            'gliner_text': compact(text_stage),
            'gliner_image': compact(image_stage),
        }
        print(
            split,
            'без Jeff',
            'Q_text', baseline['text']['macro_score'],
            'Q_img', baseline['image']['macro_score'],
            'Score', baseline['score'],
        )

    if args.variants:
        if args.eval_dir is None:
            raise ValueError('Для вариантов нужен --eval-dir')
        for variant in args.variants:
            probabilities_by_split = {}
            rows_by_split = {}
            for split in args.splits:
                probabilities = load_probabilities(args.eval_dir / f'{variant}_{split}.predictions.jsonl')
                rows = list(read_jsonl(args.work_dir / 'data' / f'rows_{split}_ner.jsonl'))
                probabilities_by_split[split] = probabilities
                rows_by_split[split] = rows
            scan_by_split = {}
            for split in args.splits:
                components_split = components[split]
                probabilities = probabilities_by_split[split]
                text_candidates = [
                    (record, probabilities[candidate_id(record['doc_id'], record['start'], record['end'], record['type'])])
                    for record in components_split['text']['gliner']
                ]
                image_candidates = [
                    (record, probabilities[candidate_id(record['doc_id'], record['start'], record['end'], record['type'])])
                    for record in components_split['image']['gliner']
                ]
                scan = []
                for threshold in GRID:
                    filtered_text = [record for record, probability in text_candidates if probability >= threshold]
                    filtered_image = [record for record, probability in image_candidates if probability >= threshold]
                    metrics = evaluate(split, filtered_text, filtered_image)
                    scan.append({
                        'threshold': threshold,
                        'text': compact(metrics['text']),
                        'image': compact(metrics['image']),
                        'score': metrics['score'],
                        'row': row_metrics(rows_by_split[split], probabilities, threshold),
                    })
                scan_by_split[split] = scan
            if 'val' not in scan_by_split:
                raise ValueError('Для выбора порога Jeff нужен split val')
            best = max(
                scan_by_split['val'],
                key=lambda item: (item['score'], item['row']['all']['f1'], item['threshold']),
            )
            threshold = best['threshold']
            result['thresholds'][variant] = threshold
            result['threshold_scan'][variant] = {
                split: scan_by_split[split] for split in args.splits
            }
            for split in args.splits:
                selected = next(item for item in scan_by_split[split] if item['threshold'] == threshold)
                probabilities = probabilities_by_split[split]
                text_candidates = [
                    (record, probabilities[candidate_id(record['doc_id'], record['start'], record['end'], record['type'])])
                    for record in components[split]['text']['gliner']
                ]
                image_candidates = [
                    (record, probabilities[candidate_id(record['doc_id'], record['start'], record['end'], record['type'])])
                    for record in components[split]['image']['gliner']
                ]
                filtered_text = [record for record, probability in text_candidates if probability >= threshold]
                filtered_image = [record for record, probability in image_candidates if probability >= threshold]
                metrics = evaluate(split, filtered_text, filtered_image)
                result['variants'].setdefault(variant, {})[split] = {
                    'threshold': threshold,
                    'text': metrics['text'],
                    'image': metrics['image'],
                    'score': metrics['score'],
                    'row': selected['row'],
                }
                print(
                    split,
                    variant,
                    'порог', threshold,
                    'Q_text', metrics['text']['macro_score'],
                    'Q_img', metrics['image']['macro_score'],
                    'Score', metrics['score'],
                    'row_f1', selected['row']['all']['f1'],
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('Метрики', args.out)


if __name__ == '__main__':
    main()
