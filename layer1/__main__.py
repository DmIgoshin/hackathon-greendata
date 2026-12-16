"""python -m layer1 FILE [-o out.json] [--engine tesseract|docling] [--markdown out.md]"""
import argparse
import json
import sys

from .api import extract


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="layer1", description=__doc__)
    ap.add_argument("file")
    ap.add_argument("-o", "--out", help="JSON с результатом (по умолчанию stdout)")
    ap.add_argument("--markdown", help="сохранить Markdown всех страниц")
    ap.add_argument("--engine", default="tesseract", choices=["tesseract", "docling"])
    ap.add_argument("--no-ocr-images", action="store_true",
                    help="не распознавать изображения на страницах PDF с текстовым слоем")
    a = ap.parse_args(argv)
    res = extract(a.file, engine=a.engine, ocr_images_in_pdf=not a.no_ocr_images)
    data = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(data)
    else:
        sys.stdout.write(data + "\n")
    if a.markdown:
        md = "\n\n---\n\n".join(p["markdown"] for p in res["pages"])
        with open(a.markdown, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
