"""Docling по одной странице на процесс (иначе память копится): сохраняет результат extract в JSON.

python bench/docling_pages.py --ann ANN --data DATA --per-kind 2 --kinds scan,screenshot,photo,pdf_image -o results_dir
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

CHILD = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
from layer1 import extract
t = time.perf_counter()
res = extract(sys.argv[2], engine="docling", doc_id=sys.argv[3])
res["wall_ms"] = round((time.perf_counter() - t) * 1000)
open(sys.argv[4], "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False))
'''

ap = argparse.ArgumentParser()
ap.add_argument("--ann"); ap.add_argument("--data"); ap.add_argument("-o", required=True)
ap.add_argument("--per-kind", type=int, default=2); ap.add_argument("--kinds", default="scan,screenshot,photo,pdf_image")
a = ap.parse_args()
out = Path(a.o); out.mkdir(exist_ok=True)
kinds = a.kinds.split(","); seen = {k: 0 for k in kinds}; todo = []
for line in open(Path(a.ann) / "annotations" / "images.jsonl", encoding="utf-8-sig"):
    r = json.loads(line); k = r.get("pdf_kind") or r["subtype"]
    if k in seen and seen[k] < a.per_kind and r.get("page", 1) == 1:
        seen[k] += 1; todo.append((r.get("pdf_id") or r["doc_id"], r["file"]))
root = str(Path(__file__).resolve().parents[1])
for doc_id, file in todo:
    t = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", CHILD, root, str(Path(a.data) / file), doc_id, str(out / f"{doc_id}.json")],
                       capture_output=True, text=True)
    print(doc_id, "rc", p.returncode, "s", round(time.perf_counter() - t, 1), (p.stderr.strip().splitlines() or [""])[-1][:150] if p.returncode else "", flush=True)
