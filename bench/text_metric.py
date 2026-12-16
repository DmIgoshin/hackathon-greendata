"""Метрика заказчика для текстов (наша реализация по README ветки data_v2).

По каждому из 51 строгого класса: жадное сопоставление предсказаний и эталона одного класса
по IoU спанов (сначала самые похожие пары), precision / recall / F1, средний IoU совпавших пар,
балл класса = F1 x средний IoU. Итог - среднее по всем 51 классам.
Два режима совпадения: any (IoU > 0) и iou50 (IoU >= 0,5).

Предсказания: JSONL {"doc_id","start","end","type","confidence"?} или dict doc_id -> [(s, e, type)].

python bench/text_metric.py --gold texts.jsonl --manifest manifest.csv --classes classes.csv \
    --split test pred.jsonl [pred2.jsonl ...]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

EXTENDED = {"ЗДОРОВЬЕ", "НАЦИОНАЛЬНОСТЬ", "СУДИМОСТЬ", "БИОМЕТРИЯ"}


def load_gold(texts_path, manifest_path, split):
    with open(manifest_path, encoding="utf-8-sig") as f:
        sp = {r["doc_id"]: r["split"] for r in csv.DictReader(f)}
    gold, texts = {}, {}
    with open(texts_path, encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            if split and sp.get(r["doc_id"]) != split:
                continue
            gold[r["doc_id"]] = [(e["start"], e["end"], e["type"]) for e in r["entities"]
                                 if e.get("emit", "strict") == "strict"]
            texts[r["doc_id"]] = r["text"]
    return gold, texts


def load_classes(path):
    with open(path, encoding="utf-8-sig") as f:
        return [r["class"] for r in csv.DictReader(f) if r["class"] not in EXTENDED]


def load_pred(path, docs=None, min_conf=0.0):
    pred = defaultdict(list)
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            if docs is not None and r["doc_id"] not in docs:
                continue
            if r.get("confidence", 1.0) < min_conf:
                continue
            pred[r["doc_id"]].append((r["start"], r["end"], r["type"], r.get("confidence", 1.0)))
    return pred


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0])) if inter else 0.0


def score(gold, pred, classes):
    """Вернуть {"any": {...}, "iou50": {...}, "rows": {class: {...}}}."""
    acc = {c: [[0, 0, 0, 0.0], [0, 0, 0, 0.0]] for c in classes}
    for doc, G_all in gold.items():
        P_all = pred.get(doc, [])
        for c in classes:
            G = [g for g in G_all if g[2] == c]
            P = [p for p in P_all if p[2] == c]
            if not G and not P:
                continue
            pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(G) for j, p in enumerate(P)), reverse=True)
            for k, thr in ((0, 0.0), (1, 0.5)):
                ug, up, tp, isum = set(), set(), 0, 0.0
                for v, i, j in pairs:
                    if v == 0 or v < thr - 1e-9 or i in ug or j in up:
                        continue
                    ug.add(i); up.add(j); tp += 1; isum += v
                a = acc[c][k]
                a[0] += tp; a[1] += len(P) - tp; a[2] += len(G) - tp; a[3] += isum
    rows, out = {}, {}
    for c in classes:
        row = {}
        for k, name in ((0, "any"), (1, "iou50")):
            tp, fp, fn, isum = acc[c][k]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            mi = isum / tp if tp else 0.0
            row[name] = {"p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4), "miou": round(mi, 4),
                         "score": round(f1 * mi, 4)}
        row["support"] = acc[c][0][0] + acc[c][0][2]
        rows[c] = row
    for name in ("any", "iou50"):
        out[name] = {"macro_score": round(sum(r[name]["score"] for r in rows.values()) / len(rows), 4),
                     "macro_f1": round(sum(r[name]["f1"] for r in rows.values()) / len(rows), 4),
                     "classes_nonzero": sum(r[name]["score"] > 0 for r in rows.values())}
    out["rows"] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--min-conf", type=float, default=0.0)
    ap.add_argument("pred", nargs="+")
    a = ap.parse_args()
    gold, _ = load_gold(a.gold, a.manifest, a.split)
    classes = load_classes(a.classes)
    for p in a.pred:
        s = score(gold, load_pred(p, set(gold), a.min_conf), classes)
        print(p, a.split, {k: s[k] for k in ("any", "iou50")})


if __name__ == "__main__":
    main()
