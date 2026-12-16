"""Проверка каскада detectors.cascade вживую на текстах датасета (метрика заказчика).

python bench/eval_cascade.py --gold texts.jsonl --manifest manifest.csv --classes classes.csv \
    --split test --use regex,rules,gliner -o out/cascade_test.json [--limit 50] [--pred out/pred.jsonl]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectors import cascade  # noqa: E402
from text_metric import load_classes, load_gold, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--use", default="regex,rules,gliner")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pred", help="куда сохранить предсказания JSONL")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    use = tuple(x for x in a.use.split(",") if x)
    gold, texts = load_gold(a.gold, a.manifest, a.split)
    docs = sorted(texts)[: a.limit or None]
    gold = {d: gold[d] for d in docs}
    pred, times, by_src = {}, [], {}
    pf = open(a.pred, "w", encoding="utf-8") if a.pred else None
    # прогрев: загрузка моделей не входит в замер времени на текст
    cascade.find("Иванов Иван Иванович, тел. +7 999 000-00-00", use=use, adapter=a.adapter)
    for i, d in enumerate(docs):
        t = time.perf_counter()
        ents = cascade.find(texts[d], use=use, adapter=a.adapter)
        times.append((time.perf_counter() - t) * 1000)
        pred[d] = [(e["start"], e["end"], e["type"], e["confidence"]) for e in ents]
        for e in ents:
            by_src[e["source"]] = by_src.get(e["source"], 0) + 1
            if pf:
                pf.write(json.dumps({"doc_id": d, **e}, ensure_ascii=False) + "\n")
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(docs)}", flush=True)
    if pf:
        pf.close()
    res = score(gold, pred, load_classes(a.classes))
    q = statistics.quantiles(times, n=20)
    res["timing_ms"] = {"median": round(statistics.median(times), 1), "p95": round(q[18], 1),
                        "max": round(max(times), 1)}
    res["spans_by_source"] = by_src
    res["docs"] = len(docs)
    res["use"] = list(use)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("any", "iou50", "timing_ms", "spans_by_source", "docs")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
