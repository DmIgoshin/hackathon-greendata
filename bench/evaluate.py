"""Замер первого слоя на разметке изображений и PDF датасета v2.

Считает для каждой эталонной сущности:
  found_exact - значение есть в тексте слоя (после нормализации пробелов, регистра, кавычек, тире);
  found_fuzzy - есть похожее окно слов (сходство от 0,8), т.е. OCR ошибся в 1-2 знаках;
  iou        - IoU рамки, собранной из слов слоя, с эталонной рамкой.
«Потолок слоя» - метрика заказчика (F1 x средний IoU по классам) при идеальном детекторе,
который ошибается только там, где ошибся слой. От NER не зависит.

python bench/evaluate.py --ann ANN_DIR --data DATA_DIR --ocr-cache TSV_DIR [--split test] -o out.json
TSV_DIR: <doc_id>.tsv для изображений и <pdf_id>_p<N>.tsv для страниц PDF (рендер 300 dpi).
Без --ocr-cache страницы, которым нужен OCR, пропускаются.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layer1 import entity_boxes, extract  # noqa: E402
from layer1.ocr import parse_tsv  # noqa: E402

NORM = str.maketrans({"ё": "е", "Ё": "Е", "«": '"', "»": '"', "“": '"', "”": '"', "„": '"',
                      "'": '"', "’": '"', "‘": '"', "—": "-", "–": "-", "‑": "-", "­": "-",
                      "−": "-", " ": " "})


def norm_map(text: str):
    """Нормализованная строка и карта индексов в исходный текст."""
    out, idx = [], []
    prev_space = True
    for i, ch in enumerate(text.translate(NORM).lower()):
        if ch.isspace():
            if prev_space:
                continue
            ch = " "
            prev_space = True
        else:
            prev_space = False
        out.append(ch)
        idx.append(i)
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_entity(page: dict, ent: dict, ptext_norm, pidx):
    gold, _ = norm_map(ent["text"])
    best = None
    pos = ptext_norm.find(gold)
    while pos >= 0 and gold:
        s = pidx[pos]
        e = pidx[pos + len(gold) - 1] + 1
        boxes = entity_boxes(page, s, e)
        v = iou(boxes[0], ent["bbox"]) if boxes else 0.0
        n_lines = len(entity_boxes(page, s, e, mode="line"))
        if best is None or v > best["iou"]:
            best = {"how": "exact", "iou": v, "lines": n_lines, "start": s, "end": e}
        pos = ptext_norm.find(gold, pos + 1)
    if best:
        return best
    # Нечёткий поиск по окнам слов.
    words = page["words"]
    n = max(1, len(gold.split()))
    wnorm = [norm_map(w["text"])[0] for w in words]
    cand = None
    for L in {max(1, n - 1), n, n + 1}:
        for i in range(0, len(words) - L + 1):
            s = " ".join(wnorm[i:i + L])
            if abs(len(s) - len(gold)) > max(3, len(gold) // 3):
                continue
            r = difflib.SequenceMatcher(None, gold, s, autojunk=False).ratio()
            if r >= 0.8 and (cand is None or r > cand[0]):
                cand = (r, i, L)
    if cand:
        _, i, L = cand
        s, e = words[i]["start"], words[i + L - 1]["end"]
        boxes = entity_boxes(page, s, e)
        v = iou(boxes[0], ent["bbox"]) if boxes else 0.0
        return {"how": "fuzzy", "iou": v, "lines": len(entity_boxes(page, s, e, mode="line")),
                "start": s, "end": e}
    return {"how": "miss", "iou": 0.0, "lines": 0}


def ceiling(rows, thr=0.5):
    """Метрика заказчика при идеальном детекторе: по классам F1 x средний IoU, затем среднее."""
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    per = {}
    for c, rs in by.items():
        tp = [r for r in rs if r["how"] != "miss" and r["iou"] >= thr]
        rec = len(tp) / len(rs)
        f1 = 2 * rec / (1 + rec) if rec else 0.0
        miou = statistics.mean(r["iou"] for r in tp) if tp else 0.0
        per[c] = round(f1 * miou, 4)
    return round(statistics.mean(per.values()), 4) if per else 0.0, per


def summarize(rows):
    n = len(rows)
    if not n:
        return {}
    ex = sum(r["how"] == "exact" for r in rows)
    fz = sum(r["how"] == "fuzzy" for r in rows)
    got = [r for r in rows if r["how"] != "miss"]
    score, _ = ceiling(rows)
    return {"entities": n, "exact": round(ex / n, 4), "exact_or_fuzzy": round((ex + fz) / n, 4),
            "iou_mean_found": round(statistics.mean(r["iou"] for r in got), 4) if got else 0,
            "iou_ge_05": round(sum(r["iou"] >= 0.5 for r in got) / n, 4),
            "multi_line": sum(r["lines"] > 1 for r in got), "ceiling_score": score}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="папка с annotations/images.jsonl и manifest.csv")
    ap.add_argument("--data", required=True, help="папка датасета: images/..., pdf/...")
    ap.add_argument("--ocr-cache", help="папка с TSV Tesseract")
    ap.add_argument("--split", help="train/val/test; по умолчанию все")
    ap.add_argument("--only", help="подстрока doc_id для отбора")
    ap.add_argument("--per-kind", type=int, help="взять первые N записей каждого вида")
    ap.add_argument("--results-dir", help="готовые результаты extract (<doc_id>.json); только они и считаются")
    ap.add_argument("--engine", default="tesseract", help="движок OCR без кеша: tesseract или docling")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    ann_dir, data = Path(a.ann), Path(a.data)
    ann_file = ann_dir / "annotations" / "images.jsonl"
    if not ann_file.exists():
        ann_file = ann_dir / "images.jsonl"
    man = ann_dir / "manifest.csv"
    split = {}
    if man.exists():
        with man.open(encoding="utf-8-sig") as f:
            split = {r["doc_id"]: r["split"] for r in csv.DictReader(f)}
    recs = [json.loads(l) for l in ann_file.open(encoding="utf-8-sig")]
    recs = [r for r in recs if (not a.split or split.get(r["doc_id"]) == a.split)
            and (not a.only or a.only in r["doc_id"])]
    if a.per_kind:
        seen = defaultdict(int)
        keep = []
        for r in recs:
            k = r.get("pdf_kind") or r["subtype"]
            if seen[k] < a.per_kind:
                keep.append(r)
                seen[k] += 1
        recs = keep
    cache = Path(a.ocr_cache) if a.ocr_cache else None

    def cached(key_prefix):
        def ocr(path, scale):
            stem = Path(path).stem
            name = f"{key_prefix}_{stem}.tsv" if key_prefix else f"{stem}.tsv"
            return parse_tsv((cache / name).read_text(encoding="utf-8"), scale=scale)
        return ocr

    rows, pages_info, skipped = [], [], []
    by_pdf = defaultdict(list)
    for r in recs:
        if r["subtype"] == "pdf":
            by_pdf[r["pdf_id"]].append(r)
    jobs = [(r["file"], [r], None) for r in recs if r["subtype"] != "pdf"]
    jobs += [(rs[0]["file"], sorted(rs, key=lambda x: x["page"]), pid) for pid, rs in by_pdf.items()]
    for file, rs, pid in jobs:
        t0 = time.perf_counter()
        if a.results_dir:
            rp = Path(a.results_dir) / f"{pid or rs[0]['doc_id']}.json"
            if not rp.exists():
                continue
            res = json.loads(rp.read_text(encoding="utf-8"))
            rs = [r for r in rs if r["page"] <= len(res["pages"])]
            for pg in res["pages"]:
                pg["timing_ms"]["wall"] = res.get("wall_ms")
        try:
            if a.results_dir:
                raise StopIteration
            res = extract(data / file, doc_id=pid or rs[0]["doc_id"], engine=a.engine,
                          ocr=cached(pid) if cache else None)
        except StopIteration:
            pass
        except FileNotFoundError as e:
            skipped.append((file, str(e)))
            continue
        el = (time.perf_counter() - t0) * 1000
        for r in rs:
            page = res["pages"][r["page"] - 1]
            kind = r.get("pdf_kind") or r["subtype"]
            if page["width"] and (page["width"], page["height"]) != (r["width"], r["height"]):
                skipped.append((r["doc_id"], f"размер {page['width']}x{page['height']} != {r['width']}x{r['height']}"))
            ptn, pidx = norm_map(page["text"])
            for ent in r["entities"]:
                if ent.get("emit", "strict") != "strict":
                    continue
                m = match_entity(page, ent, ptn, pidx)
                rows.append(dict(m, doc_id=r["doc_id"], kind=kind, type=ent["type"],
                                 text=ent["text"], split=split.get(r["doc_id"])))
            pages_info.append({"doc_id": r["doc_id"], "kind": kind, "route": page["route"],
                               "timing_ms": page["timing_ms"], "file_ms": round(el, 1)})
    kinds = sorted({r["kind"] for r in rows})
    summary = {"all": summarize(rows), **{k: summarize([r for r in rows if r["kind"] == k]) for k in kinds}}
    score, per_class = ceiling(rows)
    out = {"split": a.split or "all", "pages": len(pages_info), "summary": summary,
           "per_class_ceiling": per_class, "routes": dict(sorted(
               defaultdict(int, {(p["kind"] + ":" + p["route"]): 0 for p in pages_info}).items())),
           "skipped": skipped[:50], "n_skipped": len(skipped),
           "misses": [r for r in rows if r["how"] == "miss"][:400], "pages_info": pages_info}
    cnt = defaultdict(int)
    for p in pages_info:
        cnt[p["kind"] + ":" + p["route"]] += 1
    out["routes"] = dict(sorted(cnt.items()))
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pages": len(pages_info), "skipped": len(skipped), "routes": out["routes"],
                      "summary": summary}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
