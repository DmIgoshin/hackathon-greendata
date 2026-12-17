"""Метрика заказчика, версия 1 от 04.12.2026.

Повторяет docs/solution_estimation.md из папки Данные от заказчика

    python3 metric.py --input IN --pred PRED [--labels LABELS] [--json OUT] [--md OUT]

Вход и выход совпадают с правилами оценки
    IN/text_input.jsonl, IN/images/*      входные данные
    PRED/text_pred.jsonl, PRED/img_pred.jsonl  ответ решения
    LABELS/text_labels.jsonl, LABELS/imgs_labels.jsonl  эталон

Порог IoU 0.5, сопоставление 1 к 1 внутри документа или страницы и класса,
при равенстве числа пар выбирается вариант с большей суммой IoU.
Q_c = F1_c * средний IoU_c, Q части это среднее Q_c по классам, у которых
в выборке есть хотя бы одна эталонная или предсказанная сущность.
Score = 0.7 Q_text + 0.3 Q_img
"""
import argparse
import json
import os
import sys

IOU_THRESHOLD = 0.5
W_TEXT = 0.7
W_IMG = 0.3

CATEGORY = {
    'ФАМИЛИЯ': 'Иные', 'ИМЯ': 'Иные', 'ОТЧЕСТВО': 'Иные',
    'ДАТА_РОЖДЕНИЯ': 'Иные', 'МЕСТО_РОЖДЕНИЯ': 'Иные',
    'ЛОГИН': 'Иные', 'ПАРОЛЬ': 'Иные', 'ТОКЕН': 'Иные',
    'ГОРОД': 'Иные', 'УЛИЦА': 'Иные', 'ДОМ_КВАРТИРА': 'Иные',
    'ИНДЕКС': 'Иные', 'СТРАНА': 'Иные', 'МЕСТОПОЛОЖЕНИЕ': 'Иные',
    'СЧЕТ': 'Иные', 'КАРТА_PAN': 'Иные', 'КАРТА_CVV': 'Иные',
    'КАРТА_PIN': 'Иные', 'КАРТА_СРОК': 'Иные',
    'БИК': 'Общедоступные', 'БАНК': 'Общедоступные',
    'РАСЧЕТНЫЙ_СЧЕТ': 'Иные', 'КОРР_СЧЕТ': 'Общедоступные',
    'IBAN': 'Иные', 'SWIFT': 'Общедоступные', 'ЭСП': 'Иные',
    'VIN': 'Иные', 'ПТС': 'Иные', 'ГОСНОМЕР': 'Иные', 'ОСАГО': 'Иные',
    'ВУ_СЕРИЯ': 'Иные', 'ВУ_НОМЕР': 'Иные',
    'ПАСПОРТ_СЕРИЯ': 'Иные', 'ПАСПОРТ_НОМЕР': 'Иные',
    'ПАСПОРТ_КЕМ_ВЫДАН': 'Иные', 'ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ': 'Иные',
    'ОРГАНИЗАЦИЯ': 'Общедоступные', 'ОТРАСЛЬ': 'Общедоступные',
    'ИНН_ЮЛ': 'Общедоступные', 'ИНН_ФЛ': 'Иные', 'ОГРН': 'Общедоступные',
    'СНИЛС': 'Иные', 'ДОЛЖНОСТЬ': 'Иные', 'ЗАРПЛАТА': 'Иные',
    'EMAIL': 'Иные', 'ТЕЛЕФОН': 'Иные', 'IP': 'Иные', 'MAC': 'Иные',
    'URL': 'Иные', 'COOKIE': 'Иные', 'ГЕОЛОКАЦИЯ': 'Иные',
}


def read_jsonl(path):
    """Список словарей, битые строки пропускаются."""
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                rows.append(None)
                continue
            rows.append(obj if isinstance(obj, dict) else None)
    return rows


def text_iou(a, b):
    """IoU двух полуинтервалов [s, e)."""
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union


def box_iou(a, b):
    """IoU двух прямоугольников [x1, y1, x2, y2]."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def match(items, refs, iou_fn):
    """Оптимальное 1 к 1 сопоставление.

    Сначала максимум числа пар с IoU не ниже порога, при равенстве
    максимум суммы IoU. Возвращает список пар индексов и одиночек.
    """
    n, m = len(items), len(refs)
    edges = {}
    for i in range(n):
        for j in range(m):
            v = iou_fn(items[i], refs[j])
            if v >= IOU_THRESHOLD:
                edges[(i, j)] = v
    if not edges:
        return [], list(range(n)), list(range(m))

    pairs = _optimal(edges, n, m)
    used_i = {i for i, _ in pairs}
    used_j = {j for _, j in pairs}
    left_i = [i for i in range(n) if i not in used_i]
    left_j = [j for j in range(m) if j not in used_j]
    return pairs, left_i, left_j


def _min_cost_assignment(cost):
    """Назначение строк столбцам с минимальной суммой стоимости, строк не больше столбцов."""
    n = len(cost)
    m = len(cost[0])
    inf = float('inf')
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    result = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            result[p[j] - 1] = j - 1
    return result


def _optimal(edges, n, m):
    """Точное сопоставление через задачу назначения.

    Каждая принятая пара получает вес big + IoU, где big больше любой возможной
    суммы IoU. Это дает сначала максимум числа пар, затем максимум суммы IoU.
    Запрещенные пары и фиктивные узлы имеют нулевую стоимость, поэтому лишние
    предсказания и эталоны остаются несопоставленными.
    """
    size = n + m
    big = min(n, m) + 1.0
    forbidden = big * size + 1.0
    cost = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(m):
            cost[i][j] = -(big + edges[(i, j)]) if (i, j) in edges else forbidden
    assign = _min_cost_assignment(cost)
    return [(i, assign[i]) for i in range(n)
            if assign[i] < m and (i, assign[i]) in edges]


def check_text_entity(ent, text_len):
    """Проверка сущности по правилам оценки, кортеж из класса и флага.

    Флаг False значит, что сущность считается FP своего класса, например
    из за неверных границ, отсутствия confidence или неверного category.
    """
    if not isinstance(ent, dict):
        return None, False
    cls = ent.get('type')
    if not isinstance(cls, str):
        return None, False
    start, end = ent.get('start'), ent.get('end')
    if isinstance(start, bool) or isinstance(end, bool):
        return cls, False
    if not isinstance(start, int) or not isinstance(end, int):
        return cls, False
    if start < 0 or end > text_len or start >= end:
        return cls, False
    conf = ent.get('confidence')
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return cls, False
    if not 0.0 <= float(conf) <= 1.0:
        return cls, False
    need = CATEGORY.get(cls)
    if need is not None and ent.get('category') != need:
        return cls, False
    return cls, True


def valid_box_entity(ent, width, height):
    """Проверка рамки, координаты обрезаются по размеру страницы.

    Возвращает класс, рамку и флаг корректности, как check_text_entity.
    """
    if not isinstance(ent, dict):
        return None, None, False
    cls = ent.get('type')
    if not isinstance(cls, str):
        return None, None, False
    box = ent.get('bbox')
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return cls, None, False
    try:
        x1, y1, x2, y2 = [float(v) for v in box]
    except (TypeError, ValueError):
        return cls, None, False
    conf = ent.get('confidence')
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return cls, None, False
    if not 0.0 <= float(conf) <= 1.0:
        return cls, None, False
    cl = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
    if cl[0] >= cl[2] or cl[1] >= cl[3]:
        return cls, None, False
    need = CATEGORY.get(cls)
    if need is not None and ent.get('category') != need:
        return cls, cl, False
    return cls, cl, True


class Result:
    def __init__(self):
        self.tp = {}
        self.fp = {}
        self.fn = {}
        self.iou_sum = {}

    def add_tp(self, cls, iou):
        self.tp[cls] = self.tp.get(cls, 0) + 1
        self.iou_sum[cls] = self.iou_sum.get(cls, 0.0) + iou

    def add_fp(self, cls, n=1):
        self.fp[cls] = self.fp.get(cls, 0) + n

    def add_fn(self, cls, n=1):
        self.fn[cls] = self.fn.get(cls, 0) + n

    def classes(self):
        return sorted(set(self.tp) | set(self.fp) | set(self.fn))

    def q(self):
        """Среднее Q_c по классам, у которых есть эталон или предсказание."""
        vals = []
        for cls in self.classes():
            tp = self.tp.get(cls, 0)
            fp = self.fp.get(cls, 0)
            fn = self.fn.get(cls, 0)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            miou = self.iou_sum.get(cls, 0.0) / tp if tp else 0.0
            vals.append(f1 * miou)
        return sum(vals) / len(vals) if vals else 0.0

    def rows(self):
        out = []
        for cls in self.classes():
            tp = self.tp.get(cls, 0)
            fp = self.fp.get(cls, 0)
            fn = self.fn.get(cls, 0)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            miou = self.iou_sum.get(cls, 0.0) / tp if tp else 0.0
            out.append({'type': cls, 'tp': tp, 'fp': fp, 'fn': fn,
                        'f1': round(f1, 4), 'iou': round(miou, 4),
                        'q': round(f1 * miou, 4)})
        return out


def first_by_key(rows, key):
    """Первая валидная запись по ключу, как требует оценка."""
    seen = {}
    for obj in rows:
        if not obj:
            continue
        k = key(obj)
        if k is None or k in seen:
            continue
        seen[k] = obj
    return seen


def eval_text(in_path, pred_path, label_path):
    """Q_text и подробности."""
    if not os.path.exists(pred_path):
        return None
    texts = {}
    for obj in read_jsonl(in_path):
        if obj and isinstance(obj.get('id'), str):
            texts[obj['id']] = obj.get('text') or ''
    preds = first_by_key(read_jsonl(pred_path), lambda o: o.get('id') if isinstance(o.get('id'), str) else None)
    refs = first_by_key(read_jsonl(label_path), lambda o: o.get('id') if isinstance(o.get('id'), str) else None)
    res = Result()
    per_doc = {}
    for doc_id, text in texts.items():
        ref = refs.get(doc_id) or {}
        ref_by_cls = {}
        for ent in ref.get('entities') or []:
            cls = ent.get('type')
            if cls in CATEGORY:
                ref_by_cls.setdefault(cls, []).append([ent.get('start'), ent.get('end')])
        n_tp = n_fp = n_fn = 0
        pred_by_cls = {}
        for ent in (preds.get(doc_id) or {}).get('entities') or []:
            cls, ok = check_text_entity(ent, len(text))
            if cls is None:
                continue
            if not ok:
                res.add_fp(cls)
                n_fp += 1
                continue
            pred_by_cls.setdefault(cls, []).append([ent['start'], ent['end']])
        classes = set(ref_by_cls) | set(pred_by_cls)
        for cls in classes:
            items = pred_by_cls.get(cls, [])
            golden = ref_by_cls.get(cls, [])
            pairs, left_i, left_j = match(items, golden, text_iou)
            for i, j in pairs:
                res.add_tp(cls, text_iou(items[i], golden[j]))
                n_tp += 1
            if left_i:
                res.add_fp(cls, len(left_i))
                n_fp += len(left_i)
            if left_j:
                res.add_fn(cls, len(left_j))
                n_fn += len(left_j)
        per_doc[doc_id] = {'tp': n_tp, 'fp': n_fp, 'fn': n_fn}
    return res, per_doc, len(texts)


def page_sizes(path):
    """Размеры страниц в пикселях при 150 DPI по фактическому входному файлу."""
    if os.path.splitext(str(path))[1].lower() == '.pdf':
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(path))
        try:
            sizes = []
            for i in range(len(doc)):
                w, h = doc[i].get_size()
                sizes.append((round(w * 150 / 72), round(h * 150 / 72)))
            return sizes
        finally:
            doc.close()
    from PIL import Image
    with Image.open(path) as img:
        return [img.size]


def eval_img(in_dir, pred_path, label_path):
    """Q_img и подробности."""
    if not os.path.exists(pred_path):
        return None
    ref_rows = [o for o in read_jsonl(label_path) if o]
    refs = {}
    for obj in ref_rows:
        refs[(obj.get('id'), obj.get('page', 0))] = obj
    images = {}
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() in ('.png', '.jpg', '.jpeg', '.pdf'):
                images[stem] = os.path.join(in_dir, name)
    preds = first_by_key(read_jsonl(pred_path),
                         lambda o: (o.get('id'), o.get('page'))
                         if isinstance(o.get('id'), str) and isinstance(o.get('page'), int) else None)
    res = Result()
    per_doc = {}
    pages_total = 0
    for doc_id, path in images.items():
        sizes = page_sizes(path)
        for page in range(len(sizes)):
            pages_total += 1
            width, height = sizes[page]
            ref = refs.get((doc_id, page)) or {}
            ref_by_cls = {}
            for ent in ref.get('entities') or []:
                cls = ent.get('type')
                if cls in CATEGORY:
                    ref_by_cls.setdefault(cls, []).append([float(v) for v in ent['bbox']])
            pred_by_cls = {}
            for ent in (preds.get((doc_id, page)) or {}).get('entities') or []:
                cls, box, ok = valid_box_entity(ent, width, height)
                if cls is None:
                    continue
                if not ok:
                    res.add_fp(cls)
                    continue
                pred_by_cls.setdefault(cls, []).append(box)
            classes = set(ref_by_cls) | set(pred_by_cls)
            for cls in classes:
                items = pred_by_cls.get(cls, [])
                golden = ref_by_cls.get(cls, [])
                pairs, left_i, left_j = match(items, golden, box_iou)
                for i, j in pairs:
                    res.add_tp(cls, box_iou(items[i], golden[j]))
                if left_i:
                    res.add_fp(cls, len(left_i))
                if left_j:
                    res.add_fn(cls, len(left_j))
            per_doc[(doc_id, page)] = True
    return res, per_doc, pages_total


def report(res, name):
    q = res.q()
    tp = sum(res.tp.values())
    fp = sum(res.fp.values())
    fn = sum(res.fn.values())
    micro_f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1_values = []
    for cls in res.classes():
        cls_tp = res.tp.get(cls, 0)
        cls_fp = res.fp.get(cls, 0)
        cls_fn = res.fn.get(cls, 0)
        f1_values.append(2 * cls_tp / (2 * cls_tp + cls_fp + cls_fn) if cls_tp else 0.0)
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    mean_iou = sum(res.iou_sum.values()) / tp if tp else 0.0
    return {'part': name, 'q': q, 'tp': tp, 'fp': fp, 'fn': fn,
            'classes': len(res.classes()), 'micro_f1': round(micro_f1, 4),
            'macro_f1': round(macro_f1, 4), 'mean_iou': round(mean_iou, 4),
            'per_class': res.rows()}


def to_md(data):
    lines = ['# Отчет по метрике заказчика', '']
    lines.append('| Часть | Q | TP | FP | FN | Классов | Micro F1 | Macro F1 | IoU |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for part in data['parts']:
        lines.append('| {part} | {q:.4f} | {tp} | {fp} | {fn} | {classes} | {micro_f1:.4f} | '
                     '{macro_f1:.4f} | {mean_iou:.4f} |'
                     .format(**part))
    lines.append('| **Score** | **{:.4f}** | | | | | | |'.format(data['score']))
    lines.append('')
    for part in data['parts']:
        lines.append('## {}'.format(part['part']))
        lines.append('')
        lines.append('| Класс | TP | FP | FN | F1 | IoU | Q |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for row in part['per_class']:
            lines.append('| {type} | {tp} | {fp} | {fn} | {f1:.3f} | {iou:.3f} | {q:.3f} |'.format(**row))
        lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--labels')
    ap.add_argument('--json')
    ap.add_argument('--md')
    a = ap.parse_args()

    labels = a.labels or a.input
    parts = []
    text = eval_text(os.path.join(a.input, 'text_input.jsonl'),
                     os.path.join(a.pred, 'text_pred.jsonl'),
                     os.path.join(labels, 'text_labels.jsonl'))
    if text is None:
        print('text_pred.jsonl отсутствует, Q_text = 0', file=sys.stderr)
        parts.append({'part': 'text', 'q': 0.0, 'tp': 0, 'fp': 0, 'fn': 0,
                      'classes': 0, 'micro_f1': 0.0, 'macro_f1': 0.0,
                      'mean_iou': 0.0, 'per_class': []})
    else:
        parts.append(report(text[0], 'text'))

    img_dir = os.path.join(a.input, 'images')
    if not os.path.isdir(img_dir):
        img_dir = os.path.join(a.input, 'imgs')
    img = eval_img(img_dir,
                   os.path.join(a.pred, 'img_pred.jsonl'),
                   os.path.join(labels, 'imgs_labels.jsonl'))
    if img is None:
        print('img_pred.jsonl отсутствует, Q_img = 0', file=sys.stderr)
        parts.append({'part': 'img', 'q': 0.0, 'tp': 0, 'fp': 0, 'fn': 0,
                      'classes': 0, 'micro_f1': 0.0, 'macro_f1': 0.0,
                      'mean_iou': 0.0, 'per_class': []})
    else:
        parts.append(report(img[0], 'img'))

    q_text = parts[0]['q']
    q_img = parts[1]['q']
    score = W_TEXT * q_text + W_IMG * q_img
    parts[0]['q'] = round(q_text, 4)
    parts[1]['q'] = round(q_img, 4)
    data = {'score': round(score, 4), 'parts': parts}
    print('Score = {:.4f}  Q_text = {:.4f}  Q_img = {:.4f}'.format(
        score, q_text, q_img))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    if a.md:
        with open(a.md, 'w', encoding='utf-8') as f:
            f.write(to_md(data))


if __name__ == '__main__':
    main()
