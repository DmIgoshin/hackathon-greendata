"""Проверки метрики на примере из docs/solution_estimation.md.

    python3 -m unittest test_metric -v
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import metric

TEXT = ('Здравствуйте! Я Смирнова Ольга Павловна, бухгалтер ООО «Северный ветер». '
        'Не могу войти в кабинет: логин o.smirnova, пароль Veter#2024. '
        'Связь: o.smirnova@example.ru, +7 (912) 345-67-89. '
        'ИНН 773412345677, заходила с IP 192.168.14.27.')

GOLD = [
    (16, 24, 'ФАМИЛИЯ', 'Смирнова'),
    (25, 30, 'ИМЯ', 'Ольга'),
    (31, 39, 'ОТЧЕСТВО', 'Павловна'),
    (41, 50, 'ДОЛЖНОСТЬ', 'бухгалтер'),
    (51, 71, 'ОРГАНИЗАЦИЯ', 'ООО «Северный ветер»'),
    (104, 114, 'ЛОГИН', 'o.smirnova'),
    (123, 133, 'ПАРОЛЬ', 'Veter#2024'),
    (142, 163, 'EMAIL', 'o.smirnova@example.ru'),
    (165, 183, 'ТЕЛЕФОН', '+7 (912) 345-67-89'),
    (189, 201, 'ИНН_ФЛ', '773412345677'),
    (217, 230, 'IP', '192.168.14.27'),
]

PRED = [
    (16, 24, 'ФАМИЛИЯ'),
    (25, 30, 'ИМЯ'),
    (31, 39, 'ОТЧЕСТВО'),
    (55, 71, 'ОРГАНИЗАЦИЯ'),
    (104, 114, 'ЛОГИН'),
    (123, 133, 'ЛОГИН'),
    (142, 163, 'EMAIL'),
    (168, 183, 'ТЕЛЕФОН'),
    (189, 201, 'ИНН_ФЛ'),
    (189, 201, 'ТЕЛЕФОН'),
]


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


class WorkedExample(unittest.TestCase):
    """Числа из таблицы примера должны сойтись."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        write_jsonl(os.path.join(self.tmp, 'text_input.jsonl'),
                    [{'id': 'txt_000001', 'text': TEXT}])
        write_jsonl(os.path.join(self.tmp, 'text_labels.jsonl'), [{
            'id': 'txt_000001',
            'entities': [{'start': a, 'end': b, 'type': c, 'text': t,
                          'category': metric.CATEGORY[c]} for a, b, c, t in GOLD],
        }])
        write_jsonl(os.path.join(self.tmp, 'text_pred.jsonl'), [{
            'id': 'txt_000001',
            'entities': [{'start': a, 'end': b, 'type': c,
                          'category': metric.CATEGORY[c], 'confidence': 0.9}
                         for a, b, c in PRED],
        }])

    def test_slices(self):
        for a, b, c, t in GOLD:
            self.assertEqual(TEXT[a:b], t, c)

    def test_score(self):
        res, _, _ = metric.eval_text(
            os.path.join(self.tmp, 'text_input.jsonl'),
            os.path.join(self.tmp, 'text_pred.jsonl'),
            os.path.join(self.tmp, 'text_labels.jsonl'))
        self.assertAlmostEqual(res.q(), 0.6385, places=3)
        rows = {r['type']: r for r in res.rows()}
        self.assertEqual(len(rows), 11)
        for cls, tp, fp, fn, q in [
                ('ФАМИЛИЯ', 1, 0, 0, 1.0), ('ДОЛЖНОСТЬ', 0, 0, 1, 0.0),
                ('ОРГАНИЗАЦИЯ', 1, 0, 0, 0.8), ('ЛОГИН', 1, 1, 0, 0.667),
                ('ТЕЛЕФОН', 1, 1, 0, 0.556), ('ПАРОЛЬ', 0, 0, 1, 0.0),
                ('IP', 0, 0, 1, 0.0)]:
            self.assertEqual(rows[cls]['tp'], tp, cls)
            self.assertEqual(rows[cls]['fp'], fp, cls)
            self.assertEqual(rows[cls]['fn'], fn, cls)
            self.assertAlmostEqual(rows[cls]['q'], q, places=3, msg=cls)
        self.assertAlmostEqual(rows['ОРГАНИЗАЦИЯ']['iou'], 0.8, places=3)
        self.assertAlmostEqual(rows['ТЕЛЕФОН']['iou'], 0.833, places=3)


class Rules(unittest.TestCase):
    def test_bad_category_is_fp(self):
        tmp = tempfile.mkdtemp()
        write_jsonl(os.path.join(tmp, 'text_input.jsonl'), [{'id': 'a', 'text': 'ИНН 771234567890'}])
        write_jsonl(os.path.join(tmp, 'text_labels.jsonl'), [{'id': 'a', 'entities': [
            {'start': 4, 'end': 16, 'type': 'ИНН_ФЛ', 'category': 'Иные'}]}])
        write_jsonl(os.path.join(tmp, 'text_pred.jsonl'), [{'id': 'a', 'entities': [
            {'start': 4, 'end': 16, 'type': 'ИНН_ФЛ', 'category': 'Общедоступные',
             'confidence': 0.9}]}])
        res, _, _ = metric.eval_text(os.path.join(tmp, 'text_input.jsonl'),
                                     os.path.join(tmp, 'text_pred.jsonl'),
                                     os.path.join(tmp, 'text_labels.jsonl'))
        self.assertEqual(res.tp.get('ИНН_ФЛ', 0), 0)
        self.assertEqual(res.fp.get('ИНН_ФЛ', 0), 1)
        self.assertEqual(res.fn.get('ИНН_ФЛ', 0), 1)
        self.assertEqual(res.q(), 0.0)

    def test_bad_bounds_is_fp(self):
        tmp = tempfile.mkdtemp()
        write_jsonl(os.path.join(tmp, 'text_input.jsonl'), [{'id': 'a', 'text': 'ИНН 771234567890'}])
        write_jsonl(os.path.join(tmp, 'text_labels.jsonl'), [{'id': 'a', 'entities': []}])
        write_jsonl(os.path.join(tmp, 'text_pred.jsonl'), [{'id': 'a', 'entities': [
            {'start': 10, 'end': 4, 'type': 'ИНН_ФЛ', 'category': 'Иные', 'confidence': 0.9}]}])
        res, _, _ = metric.eval_text(os.path.join(tmp, 'text_input.jsonl'),
                                     os.path.join(tmp, 'text_pred.jsonl'),
                                     os.path.join(tmp, 'text_labels.jsonl'))
        self.assertEqual(res.fp.get('ИНН_ФЛ', 0), 1)
        self.assertEqual(res.q(), 0.0)

    def test_unknown_class_counts(self):
        tmp = tempfile.mkdtemp()
        write_jsonl(os.path.join(tmp, 'text_input.jsonl'), [{'id': 'a', 'text': 'ИНН 771234567890'}])
        write_jsonl(os.path.join(tmp, 'text_labels.jsonl'), [{'id': 'a', 'entities': []}])
        write_jsonl(os.path.join(tmp, 'text_pred.jsonl'), [{'id': 'a', 'entities': [
            {'start': 4, 'end': 16, 'type': 'ИНН', 'category': 'обычные', 'confidence': 0.9}]}])
        res, _, _ = metric.eval_text(os.path.join(tmp, 'text_input.jsonl'),
                                     os.path.join(tmp, 'text_pred.jsonl'),
                                     os.path.join(tmp, 'text_labels.jsonl'))
        self.assertEqual(res.fp.get('ИНН', 0), 1)
        self.assertEqual(res.q(), 0.0)

    def test_duplicate_record_ignored(self):
        tmp = tempfile.mkdtemp()
        write_jsonl(os.path.join(tmp, 'text_input.jsonl'), [{'id': 'a', 'text': 'ИНН 771234567890'}])
        write_jsonl(os.path.join(tmp, 'text_labels.jsonl'), [{'id': 'a', 'entities': [
            {'start': 4, 'end': 16, 'type': 'ИНН_ФЛ', 'category': 'Иные'}]}])
        good = {'id': 'a', 'entities': [{'start': 4, 'end': 16, 'type': 'ИНН_ФЛ',
                                         'category': 'Иные', 'confidence': 0.9}]}
        write_jsonl(os.path.join(tmp, 'text_pred.jsonl'),
                    [good, {'id': 'a', 'entities': []}])
        res, _, _ = metric.eval_text(os.path.join(tmp, 'text_input.jsonl'),
                                     os.path.join(tmp, 'text_pred.jsonl'),
                                     os.path.join(tmp, 'text_labels.jsonl'))
        self.assertEqual(res.tp.get('ИНН_ФЛ', 0), 1)
        self.assertEqual(res.fn.get('ИНН_ФЛ', 0), 0)


class Images(unittest.TestCase):
    def test_box_iou_example(self):
        a = [464, 441, 829, 479]
        b = [470, 438, 835, 482]
        self.assertAlmostEqual(metric.box_iou(a, b), 0.8374, places=3)

    def test_box_bad_category(self):
        good = {'bbox': [0, 0, 10, 10], 'type': 'URL', 'category': 'Иные', 'confidence': 0.5}
        bad = {'bbox': [0, 0, 10, 10], 'type': 'ИНН_ЮЛ', 'category': 'Иные', 'confidence': 0.5}
        self.assertTrue(metric.valid_box_entity(good, 100, 100)[2])
        self.assertFalse(metric.valid_box_entity(bad, 100, 100)[2])

    def test_box_clamped_to_page(self):
        ent = {'bbox': [-10, -10, 500, 500], 'type': 'URL', 'category': 'Иные', 'confidence': 0.5}
        cls, box, ok = metric.valid_box_entity(ent, 100, 200)
        self.assertTrue(ok)
        self.assertEqual(box, (0.0, 0.0, 100.0, 200.0))

    def test_matching_prefers_more_pairs(self):
        # сопоставление находит максимум числа пар при пороге IoU 0.5
        matrix = [[0.9, 0.6], [0.85, 0.0]]
        iou = lambda i, j: matrix[i][j]
        pairs, left_i, left_j = metric.match([0, 1], [0, 1], iou)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(left_i, [])
        self.assertEqual(left_j, [])


class Matching(unittest.TestCase):
    def test_21_by_21_prefers_max_pairs(self):
        n = m = 21
        matrix = [[0.0] * m for _ in range(n)]
        matrix[0][0] = 0.9
        matrix[0][1] = 0.6
        matrix[1][0] = 0.85
        for k in range(2, 21):
            matrix[k][k] = 0.5
        pairs, left_i, left_j = metric.match(range(n), range(m), lambda i, j: matrix[i][j])
        self.assertEqual(len(pairs), 21)
        self.assertEqual(left_i, [])
        self.assertEqual(left_j, [])
        self.assertAlmostEqual(sum(matrix[i][j] for i, j in pairs), 10.95, places=9)

    def test_equal_pair_count_prefers_higher_sum(self):
        matrix = [[0.9, 0.5], [0.5, 0.9]]
        pairs, left_i, left_j = metric.match([0, 1], [0, 1], lambda i, j: matrix[i][j])
        self.assertEqual(len(pairs), 2)
        self.assertAlmostEqual(sum(matrix[i][j] for i, j in pairs), 1.8, places=9)

    def test_group_over_100_prefers_max_pairs(self):
        n = m = 105

        def iou(i, j):
            if i == 0 and j == 0:
                return 0.9
            if i == 0 and j == 1:
                return 0.6
            if i == 1 and j == 0:
                return 0.85
            if i == j and i >= 2:
                return 0.5
            return 0.0

        pairs, left_i, left_j = metric.match(range(n), range(m), iou)
        self.assertEqual(len(pairs), 105)
        self.assertAlmostEqual(sum(iou(i, j) for i, j in pairs), 52.95, places=9)


class Rounding(unittest.TestCase):
    def test_full_precision_q_and_final_score_rounding(self):
        res = metric.Result()
        res.add_tp('ФАМИЛИЯ', 0.5)
        res.add_fp('ФАМИЛИЯ')
        part = metric.report(res, 'text')
        self.assertAlmostEqual(part['q'], 1 / 3, places=9)
        self.assertNotEqual(part['q'], round(1 / 3, 4))

        q_text = (26 / 62) / 51
        text_res = metric.Result()
        text_res.q = lambda: q_text
        img_res = metric.Result()
        img_res.q = lambda: 0.0
        tmp = tempfile.mkdtemp()
        json_path = os.path.join(tmp, 'metrics.json')
        argv = ['metric.py', '--input', tmp, '--pred', tmp, '--json', json_path]
        with mock.patch.object(metric, 'eval_text', return_value=(text_res, {}, 1)), \
                mock.patch.object(metric, 'eval_img', return_value=(img_res, {}, 0)), \
                mock.patch('sys.argv', argv):
            metric.main()
        with open(json_path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertEqual(data['score'], 0.0058)
        self.assertEqual(data['parts'][0]['q'], 0.0082)
        self.assertEqual(data['parts'][1]['q'], 0.0)
        self.assertEqual(set(data), {'score', 'parts'})


class PageSizes(unittest.TestCase):
    def test_page_sizes_multipage_pdf(self):
        import pypdfium2 as pdfium
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, 'doc.pdf')
        doc = pdfium.PdfDocument.new()
        doc.new_page(72, 144)
        doc.new_page(144, 288)
        doc.save(path)
        doc.close()
        self.assertEqual(metric.page_sizes(path), [(150, 300), (300, 600)])

    def test_eval_img_clamps_to_actual_page_size(self):
        import pypdfium2 as pdfium
        tmp = tempfile.mkdtemp()
        in_dir = os.path.join(tmp, 'input')
        images_dir = os.path.join(in_dir, 'images')
        os.makedirs(images_dir)
        pdf_path = os.path.join(images_dir, 'doc.pdf')
        doc = pdfium.PdfDocument.new()
        doc.new_page(72, 144)
        doc.new_page(144, 288)
        doc.save(pdf_path)
        doc.close()
        pred = os.path.join(tmp, 'pred')
        os.makedirs(pred)
        write_jsonl(os.path.join(pred, 'img_pred.jsonl'), [
            {'id': 'doc', 'page': 0, 'entities': [
                {'bbox': [0, 0, 500, 500], 'type': 'URL', 'category': 'Иные', 'confidence': 0.9}]},
            {'id': 'doc', 'page': 1, 'entities': [
                {'bbox': [0, 0, 500, 500], 'type': 'URL', 'category': 'Иные', 'confidence': 0.9}]},
        ])
        labels = os.path.join(tmp, 'labels')
        os.makedirs(labels)
        write_jsonl(os.path.join(labels, 'imgs_labels.jsonl'), [
            {'id': 'doc', 'page': 0, 'width': 150, 'height': 300, 'entities': [
                {'bbox': [0, 0, 150, 300], 'type': 'URL', 'category': 'Иные'}]},
            {'id': 'doc', 'page': 1, 'width': 300, 'height': 600, 'entities': [
                {'bbox': [0, 0, 300, 600], 'type': 'URL', 'category': 'Иные'}]},
        ])
        res, _, pages_total = metric.eval_img(
            images_dir,
            os.path.join(pred, 'img_pred.jsonl'),
            os.path.join(labels, 'imgs_labels.jsonl'))
        self.assertEqual(pages_total, 2)
        self.assertEqual(res.tp.get('URL', 0), 2)

    def test_eval_img_ignores_label_size(self):
        from PIL import Image
        tmp = tempfile.mkdtemp()
        in_dir = os.path.join(tmp, 'input')
        images_dir = os.path.join(in_dir, 'images')
        os.makedirs(images_dir)
        Image.new('RGB', (100, 100), 'white').save(os.path.join(images_dir, 'doc.png'))
        pred = os.path.join(tmp, 'pred')
        os.makedirs(pred)
        write_jsonl(os.path.join(pred, 'img_pred.jsonl'), [{
            'id': 'doc', 'page': 0, 'entities': [
                {'bbox': [0, 0, 500, 500], 'type': 'URL', 'category': 'Иные', 'confidence': 0.9}]}])
        labels = os.path.join(tmp, 'labels')
        os.makedirs(labels)
        write_jsonl(os.path.join(labels, 'imgs_labels.jsonl'), [{
            'id': 'doc', 'page': 0, 'width': 1000, 'height': 1000, 'entities': [
                {'bbox': [0, 0, 100, 100], 'type': 'URL', 'category': 'Иные'}]}])
        res, _, _ = metric.eval_img(
            images_dir,
            os.path.join(pred, 'img_pred.jsonl'),
            os.path.join(labels, 'imgs_labels.jsonl'))
        self.assertEqual(res.tp.get('URL', 0), 1)
        self.assertEqual(res.fp.get('URL', 0), 0)


if __name__ == '__main__':
    unittest.main()
