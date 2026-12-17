"""Оценка по правилам заказчика (docs/solution_estimation.md): Score = 0.7 * Q_text + 0.3 * Q_img.

python bench/customer_score.py --labels LABELS_DIR --pred OUTPUT_DIR [--json score.json]

LABELS_DIR: text_labels.jsonl и imgs_labels.jsonl (как example_dataset/public/labels),
OUTPUT_DIR: text_pred.jsonl и img_pred.jsonl, их пишет predict.py.

Пары ищутся внутри текста (страницы) и класса, один к одному, при IoU >= 0.5: сначала больше пар,
затем больше сумма IoU. IoU текста - по отрезкам знаков, изображения - по рамкам.
Q класса = F1 * средний IoU пар. Q_text и Q_img - среднее Q по классам, которые есть в эталоне
или в ответе: класс только из ложных находок добавляет в среднее ноль.
Сущность без category или с неверной category считается ложной.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detectors.classes import CATEGORY  # noqa: E402

THR = 0.5


def iou_span(a, b):
    i = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    u = max(a[1], b[1]) - min(a[0], b[0])
    return i / u if u > 0 else 0.0


def iou_box(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def _best(edges, ps):
    """Лучшее паросочетание компоненты перебором: (число пар, сумма IoU) наибольшие."""
    best = (0, 0.0, [])

    def go(i, used, s, acc):
        nonlocal best
        if (len(acc), s) > best[:2]:
            best = (len(acc), s, list(acc))
        if i == len(ps) or len(acc) + len(ps) - i < best[0]:
            return
        go(i + 1, used, s, acc)
        for g, v in edges[ps[i]]:
            if g not in used:
                acc.append(v)
                go(i + 1, used | {g}, s + v, acc)
                acc.pop()
    go(0, frozenset(), 0.0, [])
    return best[2]


def match(P, G, iou) -> list[float]:
    """IoU пар одного класса в одном тексте (странице)."""
    edges = {i: [(j, v) for j, g in enumerate(G) if (v := iou(p, g)) >= THR] for i, p in enumerate(P)}
    parent = {("p", i): ("p", i) for i in edges}
    parent.update({("g", j): ("g", j) for j in range(len(G))})

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, es in edges.items():
        for j, _ in es:
            parent[root(("p", i))] = root(("g", j))
    comps: dict = {}
    for i, es in edges.items():
        if es:
            comps.setdefault(root(("p", i)), []).append(i)
    out = []
    for ps in comps.values():
        if len(ps) <= 12:
            out += _best(edges, ps)
        else:  # большая компонента: жадно по IoU
            used_p, used_g = set(), set()
            for v, i, j in sorted(((v, i, j) for i in ps for j, v in edges[i]), reverse=True):
                if i not in used_p and j not in used_g:
                    used_p.add(i)
                    used_g.add(j)
                    out.append(v)
    return out


def score(gold: dict, pred: dict, key: str, iou) -> tuple[float, dict]:
    st: dict = {}
    for doc in set(gold) | set(pred):
        g_ents, p_ents = gold.get(doc, []), pred.get(doc, [])
        for c in {e["type"] for e in g_ents} | {e["type"] for e in p_ents}:
            G = [e[key] for e in g_ents if e["type"] == c]
            ok = [e for e in p_ents if e["type"] == c and e.get("category") == CATEGORY.get(c)]
            bad = sum(1 for e in p_ents if e["type"] == c) - len(ok)
            pairs = match([e[key] for e in ok], G, iou)
            d = st.setdefault(c, {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0})
            d["tp"] += len(pairs)
            d["fp"] += len(ok) - len(pairs) + bad
            d["fn"] += len(G) - len(pairs)
            d["iou"] += sum(pairs)
    per = {}
    for c, d in sorted(st.items()):
        f1 = 2 * d["tp"] / (2 * d["tp"] + d["fp"] + d["fn"]) if d["tp"] else 0.0
        mi = d["iou"] / d["tp"] if d["tp"] else 0.0
        per[c] = {"tp": d["tp"], "fp": d["fp"], "fn": d["fn"], "f1": round(f1, 4), "iou": round(mi, 4),
                  "q": round(f1 * mi, 4)}
    q = sum(v["q"] for v in per.values()) / len(per) if per else 0.0
    return q, per


def _load(path: Path, keyf) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out.setdefault(keyf(r), []).extend(r.get("entities", []))
    return out


def evaluate(labels: Path, pred: Path) -> dict:
    tk = lambda r: r["id"]  # noqa: E731
    ik = lambda r: (r["id"], r["page"])  # noqa: E731
    gt = {k: [dict(e, span=(e["start"], e["end"])) for e in v]
          for k, v in _load(labels / "text_labels.jsonl", tk).items()}
    pt_ = {k: [dict(e, span=(e["start"], e["end"])) for e in v]
           for k, v in _load(pred / "text_pred.jsonl", tk).items()}
    qt, pt = score(gt, pt_, "span", iou_span)
    qi, pi = score(_load(labels / "imgs_labels.jsonl", ik), _load(pred / "img_pred.jsonl", ik), "bbox", iou_box)
    return {"score": round(0.7 * qt + 0.3 * qi, 4), "q_text": round(qt, 4), "q_img": round(qi, 4),
            "text": pt, "img": pi}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--json", help="куда сохранить оценку по классам")
    a = ap.parse_args(argv)
    r = evaluate(Path(a.labels), Path(a.pred))
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Score {r['score']:.4f}  Q_text {r['q_text']:.4f}  Q_img {r['q_img']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
