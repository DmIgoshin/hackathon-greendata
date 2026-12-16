"""Общие функции для полного пайплайна текста, изображений и PDF.

Модуль использует только стандартную библиотеку. Его вызывают генераторы
предсказаний, сборка строк Jeff и скрипт метрик.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

EXTENDED_CLASSES = {'ЗДОРОВЬЕ', 'НАЦИОНАЛЬНОСТЬ', 'СУДИМОСТЬ', 'БИОМЕТРИЯ'}
FIO = {'ФАМИЛИЯ', 'ИМЯ', 'ОТЧЕСТВО'}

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

QUESTION = {
    'type': 'choice',
    'instructions': 'Is the marked span a genuine personal data entity of the given type?',
    'criteria': {
        'yes': 'The marked span is a genuine entity of this type in the text.',
        'no': 'The marked span is not an entity of this type, or its type is wrong.',
    },
}


def read_jsonl(path):
    """Читает JSON Lines и пропускает пустые строки."""
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    """Пишет строки в JSON Lines с перезаписью."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def load_manifest(path):
    """Возвращает split документа по его идентификатору."""
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return {row['doc_id']: row['split'] for row in csv.DictReader(handle)}


def load_classes(path):
    """Возвращает 51 класс заказчика без четырех расширенных классов v2."""
    with Path(path).open(encoding='utf-8-sig') as handle:
        return [row['class'] for row in csv.DictReader(handle) if row['class'] not in EXTENDED_CLASSES]


def load_text_records(path, manifest):
    """Возвращает текстовые документы с полем split."""
    docs = {}
    for record in read_jsonl(path):
        doc_id = record['doc_id']
        if doc_id not in manifest:
            raise KeyError(f'Нет split для документа {doc_id}')
        docs[doc_id] = {
            'doc_id': doc_id,
            'text': record['text'],
            'entities': record.get('entities', []),
            'group_id': record.get('group_id', doc_id),
            'split': manifest[doc_id],
            'modality': 'text',
            'subtype': record.get('subtype'),
            'origin': record.get('source'),
            'license': record.get('license'),
            'file': None,
            'page': None,
        }
    return docs


def load_image_records(path, manifest):
    """Возвращает страницы изображений и PDF с полем split."""
    docs = {}
    for record in read_jsonl(path):
        doc_id = record['doc_id']
        if doc_id not in manifest:
            raise KeyError(f'Нет split для страницы {doc_id}')
        docs[doc_id] = {
            'doc_id': doc_id,
            'entities': record.get('entities', []),
            'group_id': record.get('group_id', doc_id),
            'split': manifest[doc_id],
            'modality': 'image',
            'subtype': record.get('subtype'),
            'origin': record.get('source'),
            'license': record.get('license'),
            'file': record.get('file'),
            'page': record.get('page'),
            'width': record.get('width'),
            'height': record.get('height'),
            'ocr_text': record.get('ocr_text', ''),
        }
    return docs


def load_page_texts(path):
    """Возвращает текст страницы, полученный первым слоем."""
    return {record['doc_id']: record['text'] for record in read_jsonl(path)}


def text_gold(doc):
    """Множество троек (start, end, type) строгой разметки текста."""
    return {
        (int(entity['start']), int(entity['end']), entity['type'])
        for entity in doc['entities']
        if entity.get('emit', 'strict') == 'strict'
    }


def image_gold(doc):
    """Список пар (bbox, type) строгой разметки страницы."""
    return [
        (tuple(int(value) for value in entity['bbox']), entity['type'])
        for entity in doc['entities']
        if entity.get('emit', 'strict') == 'strict'
    ]


def span_iou(first, second):
    """IoU двух полуинтервалов [start, end)."""
    inter = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    if inter <= 0:
        return 0.0
    union = max(first[1], second[1]) - min(first[0], second[0])
    return inter / union if union else 0.0


def box_iou(first, second):
    """IoU двух рамок [x1, y1, x2, y2]."""
    inter_x = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    inter_y = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    inter = inter_x * inter_y
    if not inter:
        return 0.0
    area_first = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area_second = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = area_first + area_second - inter
    return inter / union if union else 0.0


def candidate_id(doc_id, start, end, type_code):
    """Идентификатор кандидата, общий для строки Jeff и компонента предсказания."""
    return f'{doc_id}:gliner:{int(start)}:{int(end)}:{type_code}'


def make_window(text, start, end, window):
    """Окно вокруг кандидата с выделением [[...]] и сам кандидат."""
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


def entity_type_label(type_code):
    """Класс и его английское описание для вопроса Jeff."""
    description = TYPE_DESCRIPTIONS.get(type_code)
    return f'{type_code} ({description})' if description else type_code


def make_row(doc, candidate, text, label, window):
    """Строка Jeff по кандидату GLiNER для текста или страницы."""
    start = int(candidate['start'])
    end = int(candidate['end'])
    type_code = candidate['type']
    marked, candidate_text = make_window(text, start, end, window)
    source = {
        'dataset': 'dataset_v2',
        'round': 'v2',
        'doc_id': doc['doc_id'],
        'split': doc['split'],
        'candidate_source': 'gliner',
        'type': type_code,
        'modality': doc.get('modality'),
        'subtype': doc.get('subtype'),
        'origin': doc.get('origin'),
        'license': doc.get('license'),
        'file': doc.get('file'),
        'page': doc.get('page'),
        'start': start,
        'end': end,
        'ner_confidence': float(candidate.get('confidence', 1.0)),
    }
    if candidate.get('bbox') is not None:
        source['bbox'] = [int(value) for value in candidate['bbox']]
    return {
        'id': candidate_id(doc['doc_id'], start, end, type_code),
        'suite': 'pii-verifier',
        'family': doc['group_id'],
        'state': {
            'text': marked,
            'candidate': candidate_text,
            'entity_type': entity_type_label(type_code),
        },
        'question': QUESTION,
        'label': label,
        'target': label,
        'source': source,
    }


def build_text_rows(docs, candidates, window):
    """Строки Jeff по кандидатам GLiNER для текстовых документов."""
    gold_by_doc = {doc_id: text_gold(doc) for doc_id, doc in docs.items()}
    rows = []
    seen = set()
    for candidate in candidates:
        doc_id = candidate['doc_id']
        doc = docs.get(doc_id)
        if doc is None:
            raise ValueError(f'Кандидат относится к другому сплиту, {doc_id}')
        start = int(candidate['start'])
        end = int(candidate['end'])
        type_code = candidate['type']
        if start < 0 or end > len(doc['text']) or start >= end:
            continue
        key = (doc_id, start, end, type_code)
        if key in seen:
            continue
        seen.add(key)
        label = 'yes' if (start, end, type_code) in gold_by_doc[doc_id] else 'no'
        rows.append(make_row(doc, candidate, doc['text'], label, window))
    return rows


def build_image_rows(docs, candidates, page_texts, window):
    """Строки Jeff по кандидатам GLiNER для страниц и PDF."""
    gold_by_doc = {doc_id: image_gold(doc) for doc_id, doc in docs.items()}
    rows = []
    seen = set()
    for candidate in candidates:
        doc_id = candidate['doc_id']
        doc = docs.get(doc_id)
        if doc is None:
            raise ValueError(f'Кандидат относится к другому сплиту, {doc_id}')
        text = page_texts.get(doc_id)
        if text is None:
            raise KeyError(f'Нет текста страницы {doc_id}')
        bbox = candidate.get('bbox')
        if bbox is None:
            continue
        start = int(candidate['start'])
        end = int(candidate['end'])
        type_code = candidate['type']
        if start < 0 or end > len(text) or start >= end:
            continue
        key = (doc_id, start, end, type_code)
        if key in seen:
            continue
        seen.add(key)
        label = 'yes' if any(
            gold_type == type_code and box_iou(tuple(bbox), gold_bbox) >= 0.5
            for gold_bbox, gold_type in gold_by_doc[doc_id]
        ) else 'no'
        rows.append(make_row(doc, candidate, text, label, window))
    return rows


def load_dev_families(path):
    """Семейства dev из файла строк или None, если файла нет."""
    path = Path(path)
    if not path.is_file():
        return None
    return {row['family'] for row in read_jsonl(path)}


def split_train_dev(rows, dev_families, dev_fraction, seed):
    """Делит строки train на train и dev по семействам."""
    if dev_families is None:
        families = sorted({row['family'] for row in rows})
        rng = random.Random(seed)
        rng.shuffle(families)
        dev_families = set(families[:round(len(families) * dev_fraction)])
    train_rows = [row for row in rows if row['family'] not in dev_families]
    dev_rows = [row for row in rows if row['family'] in dev_families]
    return train_rows, dev_rows


def _same_class_overlap(accepted, record):
    return any(
        other['type'] == record['type']
        and other['start'] < record['end']
        and record['start'] < other['end']
        for other in accepted
    )


def _fio_overlap(accepted, record):
    return record['type'] in FIO and any(
        other['type'] in FIO
        and other['start'] < record['end']
        and record['start'] < other['end']
        for other in accepted
    )


def merge_records(regex_records, rules_records, gliner_records):
    """Сливает источники по правилу каскада и сохраняет рамки кандидатов."""
    grouped = defaultdict(lambda: {'regex': [], 'rules': [], 'gliner': []})
    for name, records in (('regex', regex_records), ('rules', rules_records), ('gliner', gliner_records)):
        for record in records:
            grouped[record['doc_id']][name].append(record)
    merged = []
    for doc_id in sorted(grouped):
        accepted = []
        groups = grouped[doc_id]
        for source in ('regex', 'rules'):
            for record in groups[source]:
                if not _same_class_overlap(accepted, record):
                    accepted.append(record)
        for record in groups['gliner']:
            if _same_class_overlap(accepted, record) or _fio_overlap(accepted, record):
                continue
            accepted.append(record)
        merged.extend(sorted(accepted, key=lambda item: (item['start'], item['end'], item['type'])))
    return merged


def score_entities(gold, pred, classes, iou_func):
    """Метрика заказчика по классам для текста или рамок.

    Сопоставление один к одному жадно по убыванию IoU, как в текстовой
    метрике команды. Для пары нужен тот же класс и IoU не ниже 0.5.
    """
    accumulators = {type_code: [0, 0, 0, 0.0] for type_code in classes}
    for key, gold_items in gold.items():
        pred_items = pred.get(key, [])
        for type_code in classes:
            gold_values = [value for value, gold_type in gold_items if gold_type == type_code]
            pred_values = [value for value, pred_type in pred_items if pred_type == type_code]
            if not gold_values and not pred_values:
                continue
            pairs = sorted(
                (
                    (iou_func(gold_value, pred_value), gold_index, pred_index)
                    for gold_index, gold_value in enumerate(gold_values)
                    for pred_index, pred_value in enumerate(pred_values)
                ),
                reverse=True,
            )
            used_gold = set()
            used_pred = set()
            true_positive = 0
            iou_sum = 0.0
            for value, gold_index, pred_index in pairs:
                if value < 0.5 or gold_index in used_gold or pred_index in used_pred:
                    continue
                used_gold.add(gold_index)
                used_pred.add(pred_index)
                true_positive += 1
                iou_sum += value
            accumulator = accumulators[type_code]
            accumulator[0] += true_positive
            accumulator[1] += len(pred_values) - true_positive
            accumulator[2] += len(gold_values) - true_positive
            accumulator[3] += iou_sum
    rows = {}
    for type_code in classes:
        true_positive, false_positive, false_negative, iou_sum = accumulators[type_code]
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        mean_iou = iou_sum / true_positive if true_positive else 0.0
        rows[type_code] = {
            'p': round(precision, 4),
            'r': round(recall, 4),
            'f1': round(f1, 4),
            'miou': round(mean_iou, 4),
            'score': round(f1 * mean_iou, 4),
            'support': true_positive + false_negative,
        }
    macro_score = round(sum(row['score'] for row in rows.values()) / len(rows), 4) if rows else 0.0
    macro_f1 = round(sum(row['f1'] for row in rows.values()) / len(rows), 4) if rows else 0.0
    return {
        'macro_score': macro_score,
        'macro_f1': macro_f1,
        'classes_nonzero': sum(row['score'] > 0 for row in rows.values()),
        'rows': rows,
    }


def text_gold_map(docs):
    """Золотые спаны для метрики текста."""
    return {
        doc_id: [((int(start), int(end)), type_code) for start, end, type_code in text_gold(doc)]
        for doc_id, doc in docs.items()
    }


def image_gold_map(docs):
    """Золотые рамки для метрики изображений и PDF."""
    return {doc_id: image_gold(doc) for doc_id, doc in docs.items()}


def text_prediction_map(records):
    """Спаны текстовых предсказаний в формате метрики."""
    result = defaultdict(list)
    for record in records:
        result[record['doc_id']].append(((int(record['start']), int(record['end'])), record['type']))
    return result


def image_prediction_map(records):
    """Рамки предсказаний в формате метрики."""
    result = defaultdict(list)
    for record in records:
        bbox = record.get('bbox')
        if bbox is None:
            continue
        result[record['doc_id']].append((tuple(int(value) for value in bbox), record['type']))
    return result


def overall_score(text_metrics, image_metrics):
    """Итоговая метрика заказчика с весами 0.7 для текста и 0.3 для изображений."""
    return round(0.7 * text_metrics['macro_score'] + 0.3 * image_metrics['macro_score'], 4)
