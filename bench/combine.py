"""Сравнение и комбинация детекторов текста по классам: выбор на val, проверка на test.

Источники: регулярки (JSONL без уверенности) и GLiNER (JSONL с confidence, все кандидаты).
GLiNER: порог подбирается по каждому классу на val; пересечения внутри класса снимаются
жадно по уверенности. Комбинация: для каждого класса на val выбирается лучший вариант
из {regex, gliner, regex+gliner}; в варианте regex+gliner спаны GLiNER добавляются,
только если не пересекаются со спанами регулярок этого класса.

python bench/combine.py --gold ../data/ann/texts.jsonl --manifest ../data/ann/manifest.csv \
  --classes ../t3/classes.csv --regex NAME=val.jsonl,test.jsonl ... \
  --gliner val.jsonl,test.jsonl -o out/combine.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_metric import load_classes, load_gold, load_pred, score  # noqa: E402

GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def decode(pred, thr: dict, default=0.5):
    """Порог по классу и снятие пересечений внутри класса (жадно по уверенности)."""
    out = defaultdict(list)
    for doc, sp in pred.items():
        by = defaultdict(list)
        for s, e, c, conf in sp:
            if conf >= thr.get(c, default):
                by[c].append((conf, s, e))
        for c, items in by.items():
            taken = []
            for conf, s, e in sorted(items, reverse=True):
                if all(e <= a or s >= b for a, b in taken):
                    taken.append((s, e))
                    out[doc].append((s, e, c, conf))
    return out


def only(pred, cls):
    return {d: [p for p in sp if p[2] == cls] for d, sp in pred.items()}


def merge(primary, secondary, classes):
    """Спаны primary + спаны secondary тех же классов, не пересекающиеся с primary."""
    out = defaultdict(list)
    docs = set(primary) | set(secondary)
    for d in docs:
        P = [p for p in primary.get(d, []) if p[2] in classes]
        out[d] += P
        for q in secondary.get(d, []):
            if q[2] in classes and all(q[1] <= p[0] or q[0] >= p[1] for p in P if p[2] == q[2]):
                out[d].append(q)
    return out


def cls_score(gold, pred, c, mode="iou50"):
    return score(gold, only(pred, c), [c])["rows"][c][mode]["score"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--regex", action="append", default=[], help="NAME=val.jsonl,test.jsonl")
    ap.add_argument("--gliner", required=True, help="val.jsonl,test.jsonl")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    classes = load_classes(a.classes)
    gold = {sp: load_gold(a.gold, a.manifest, sp)[0] for sp in ("val", "test")}
    src = {}
    for item in a.regex:
        name, files = item.split("=")
        v, t = files.split(",")
        src[name] = {"val": load_pred(v, set(gold["val"])), "test": load_pred(t, set(gold["test"]))}
    gv, gt = a.gliner.split(",")
    graw = {"val": load_pred(gv, set(gold["val"]), 0.05), "test": load_pred(gt, set(gold["test"]), 0.05)}

    # 1. GLiNER: порог 0,5 для всех и подобранный по классам на val.
    thr = {}
    for c in classes:
        best = (-1, 0.5)
        cand = only(graw["val"], c)
        for t in GRID:
            s = cls_score(gold["val"], decode(cand, {c: t}), c)
            if s > best[0] + 1e-9:
                best = (s, t)
        thr[c] = best[1]
    src["gliner@0.5"] = {sp: decode(graw[sp], {}, 0.5) for sp in ("val", "test")}
    src["gliner@val_thr"] = {sp: decode(graw[sp], thr) for sp in ("val", "test")}

    res = {"gliner_thresholds": thr, "sources": {}}
    for name, d in src.items():
        res["sources"][name] = {sp: {k: score(gold[sp], d[sp], classes)[k] for k in ("any", "iou50")}
                                for sp in ("val", "test")}

    # 2. Комбинация по классам: варианты regex_X, gliner, regex_X+gliner; выбор на val.
    G = src["gliner@val_thr"]
    variants = {"gliner": G}
    for name in [n for n in src if not n.startswith("gliner")]:
        variants[name] = src[name]
        variants[name + "+gliner"] = {sp: merge(src[name][sp], G[sp], set(classes)) for sp in ("val", "test")}
    choice, combo = {}, {"val": defaultdict(list), "test": defaultdict(list)}
    for c in classes:
        # При равенстве на val (часто 0 при отсутствии примеров) - заранее заданный порядок:
        # регулярки форматов надёжнее модели на редких классах.
        order = {v: (not v.startswith("gliner"), "+" not in v) for v in variants}
        best = max(variants, key=lambda v: (round(cls_score(gold["val"], variants[v]["val"], c), 4), order[v]))
        choice[c] = best
        for sp in ("val", "test"):
            for d, sps in variants[best][sp].items():
                combo[sp][d] += [p for p in sps if p[2] == c]
    res["choice"] = choice
    # 3. Каскад без подбора: регулярки по порядку --regex, затем GLiNER на свободные места.
    names = [n for n in src if not n.startswith("gliner")]
    for k in range(1, len(names) + 1):
        casc = {}
        for sp in ("val", "test"):
            acc = src[names[0]][sp]
            for n in names[1:k]:
                acc = merge(acc, src[n][sp], set(classes))
            casc[sp] = merge(acc, G[sp], set(classes))
        key = "cascade:" + "+".join(names[:k]) + "+gliner"
        src[key] = casc
        res["sources"][key] = {sp: {m: score(gold[sp], casc[sp], classes)[m] for m in ("any", "iou50")}
                               for sp in ("val", "test")}
    res["sources"]["combo_by_class"] = {sp: {k: score(gold[sp], combo[sp], classes)[k] for k in ("any", "iou50")}
                                        for sp in ("val", "test")}
    rows = {}
    for name in list(src) + ["combo_by_class"]:
        pred = combo["test"] if name == "combo_by_class" else src[name]["test"]
        for c, r in score(gold["test"], pred, classes)["rows"].items():
            rows.setdefault(c, {"support": r["support"]})[name] = r["iou50"]["score"]
    res["test_rows"] = rows
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, v in res["sources"].items():
        print(f"{name:28} val {v['val']['iou50']['macro_score']:.4f}  test {v['test']['iou50']['macro_score']:.4f}"
              f"  (any {v['test']['any']['macro_score']:.4f}, классов > 0: {v['test']['iou50']['classes_nonzero']})")
    print(json.dumps({k: sum(1 for x in choice.values() if x == k) for k in set(choice.values())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
