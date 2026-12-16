"""Natasha wrappers: PERSON (NER) and unlabeled ADDRESS (AddrExtractor), loaded lazily once.

Natasha is about 100 MB, so nothing is imported or loaded before the first real call.
Loading and inference are serialized by locks (the models are shared singletons).
"""
from __future__ import annotations

import importlib.util
import os
import re
import threading

CYR_UPPER = re.compile(r"[А-ЯЁ]")

# Natasha's models are tiny numpy matmuls: a multi-threaded BLAS only fights for cores (and on a busy
# 2-core VPS made one call 3-8x slower). Ask OpenBLAS for one thread before numpy loads it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_load_lock = threading.Lock()
_infer_lock = threading.Lock()
_ner = None          # (segmenter, tagger)
_addr = None         # AddrExtractor


def _patch_pymorphy_dict_path() -> None:
    """pymorphy2 (used by natasha) imports pkg_resources, which new setuptools no longer ships.
    Point it at the installed dictionary directly so the import is not needed."""
    if "PYMORPHY2_DICT_PATH" in os.environ or importlib.util.find_spec("pkg_resources") is not None:
        return
    try:
        import pymorphy2_dicts_ru
        os.environ["PYMORPHY2_DICT_PATH"] = pymorphy2_dicts_ru.get_path()
    except ImportError:
        pass


def _single_thread_blas() -> None:
    """numpy was imported before this module (env vars are too late): set the OpenBLAS pool to 1."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1, user_api="blas")
        return
    except ImportError:
        pass
    try:
        import ctypes
        import glob
        import numpy
        libs = glob.glob(os.path.join(os.path.dirname(numpy.__file__), os.pardir, "numpy.libs", "*openblas*"))
        for path in libs:
            lib = ctypes.CDLL(path)
            for name in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                         "openblas_set_num_threads64_", "openblas_set_num_threads"):
                fn = getattr(lib, name, None)
                if fn is not None:
                    fn(1)
                    break
    except Exception:  # best effort only
        pass


def _get_ner():
    global _ner
    if _ner is None:
        with _load_lock:
            if _ner is None:
                _single_thread_blas()
                from natasha import NewsEmbedding, NewsNERTagger, Segmenter
                _ner = (Segmenter(), NewsNERTagger(NewsEmbedding()))
    return _ner


def _get_addr():
    global _addr
    if _addr is None:
        with _load_lock:
            if _addr is None:
                _patch_pymorphy_dict_path()
                from natasha import AddrExtractor, MorphVocab
                _addr = AddrExtractor(MorphVocab())
    return _addr


def warmup() -> None:
    """Load both models now (call at service start)."""
    _get_ner()
    _get_addr()


def _persons(text: str) -> list[tuple[int, int]]:
    from natasha import Doc
    seg, tagger = _get_ner()
    with _infer_lock:
        doc = Doc(text)
        doc.segment(seg)
        doc.tag_ner(tagger)
    return [(s.start, s.stop) for s in doc.spans if s.type == "PER"]


_CYR_RUN = re.compile(r"[А-ЯЁ][а-яё]+(?:[ ]+[А-ЯЁ][а-яё\-]+){0,2}")
_LATIN_BEFORE = re.compile(r"[A-Za-z][^\w]{0,3}$")
_LATIN_AFTER = re.compile(r"^[^\w]{0,3}[A-Za-z]")
MAX_FALLBACK_RUNS = 5


# ---- fast path (enhanced): chunks go straight to the tagger -------------------------------------
# ``Doc.tag_ner`` feeds the whole text to the model as ONE sequence (and ``Doc.segment`` is not used by
# it), so cost and the Python CRF loop grow with the length. Chunks of at most CHUNK_MAX chars cut at
# line / sentence boundaries, without a Cyrillic capital skipped, are batched into one call.
CHUNK_MAX = 500
_SEG_BREAK = re.compile(r"\n+|(?<=[.!?\u2026])[ \t]+(?=[\"'\u00ab(\[]?[A-ZА-ЯЁ])")


def _segments(text: str) -> list[tuple[int, int]]:
    out, pos = [], 0
    for m in _SEG_BREAK.finditer(text):
        if m.start() > pos:
            out.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        out.append((pos, len(text)))
    return out


def _split_long(text: str, s: int, e: int, limit: int):
    """Pieces of at most ``limit`` chars of text[s:e], cut at a space when one is near the end."""
    while e - s > limit:
        cut = text.rfind(" ", s + limit // 2, s + limit)
        if cut == -1:
            cut = s + limit
        yield s, cut
        s = cut
    yield s, e


def chunks(text: str, limit: int = CHUNK_MAX) -> list[tuple[int, int]]:
    """(start, end) of chunks worth tagging: segments merged up to ``limit`` chars (the model needs the
    neighbouring lines as context), chunks without a Cyrillic capital dropped."""
    out: list[tuple[int, int]] = []
    cur_s = cur_e = -1
    for s, e in _segments(text):
        for ps, pe in _split_long(text, s, e, limit):
            if cur_s >= 0 and pe - cur_s <= limit:
                cur_e = pe
            else:
                if cur_s >= 0:
                    out.append((cur_s, cur_e))
                cur_s, cur_e = ps, pe
    if cur_s >= 0:
        out.append((cur_s, cur_e))
    return [(s, e) for s, e in out if CYR_UPPER.search(text, s, e) is not None]


def _persons_fast(text: str, ranges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """PER spans (absolute offsets) for each text[s:e] of ``ranges``, one batched model call."""
    if not ranges:
        return []
    _, tagger = _get_ner()
    order = sorted(range(len(ranges)), key=lambda i: ranges[i][1] - ranges[i][0])  # less padding per batch
    res: list[list[tuple[int, int]]] = [[] for _ in ranges]
    pieces = [text[ranges[i][0]:ranges[i][1]] for i in order]
    with _infer_lock:
        markups = list(tagger.map(pieces))
    for i, mk in zip(order, markups):
        base = ranges[i][0]
        res[i] = [(base + sp.start, base + sp.stop) for sp in mk.spans if sp.type == "PER"]
    return res


def person_spans(text: str, mixed: bool = False, fast: bool = False) -> list[tuple[int, int]]:
    """PER ranges. With ``mixed`` also look at Cyrillic names that sit between Latin words:
    the model often misses them in the full text, so such a name is tagged on its own.
    ``fast`` (enhanced mode) tags chunks instead of the whole text."""
    if not CYR_UPPER.search(text):
        return []
    if fast:
        spans = [sp for part in _persons_fast(text, chunks(text)) for sp in part]
    else:
        spans = _persons(text)
    if mixed and re.search(r"[A-Za-z]", text):
        taken = 0
        runs: list[tuple[int, int]] = []
        for m in _CYR_RUN.finditer(text):
            s, e = m.span()
            if any(a < e and s < b for a, b in spans):
                continue
            if not (_LATIN_BEFORE.search(text[max(0, s - 6):s]) or _LATIN_AFTER.search(text[e:e + 6])):
                continue
            taken += 1
            if taken > MAX_FALLBACK_RUNS:
                break
            if fast:
                runs.append((s, e))
            else:
                spans.extend((s + a, s + b) for a, b in _persons(m.group()))
        if runs:
            for (s, e), part in zip(runs, _persons_fast(text, runs)):
                spans.extend(part)
        spans.sort()
    return spans


_STREET_HINT = re.compile(
    r"ул[. иц]|улиц|просп|пр-?т\b|проезд|переул|пер\.|площад|пл\.|шоссе|набереж|наб\.|бульвар|б-р", re.I)
_STREET_TYPES = {"улица", "проспект", "проезд", "переулок", "площадь", "шоссе", "набережная", "бульвар"}
_NUMBERED_TYPES = {"дом", "корпус", "строение", "квартира", "офис"}
_GAP = re.compile(r"^[ \t ]*,?[ \t ]*$")
_NUM_TAIL = re.compile(r"^[^\d]*\d[\w/\-]*")


def address_spans(text: str) -> list[tuple[int, int]]:
    """Unlabeled addresses: chains of Natasha address parts (gaps: spaces and at most one comma)
    that contain a street part."""
    if not _STREET_HINT.search(text):
        return []
    ext = _get_addr()
    with _infer_lock:
        matches = list(ext(text))
    parts = []
    for m in matches:
        s, e = m.start, m.stop
        if m.fact.type in _NUMBERED_TYPES:
            t = _NUM_TAIL.match(text[s:e])
            if t is None:
                continue
            e = s + t.end()
        parts.append((s, e, m.fact.type))
    parts.sort()
    out: list[tuple[int, int]] = []
    chain: list[tuple[int, int, str]] = []

    def flush():
        if chain and any(t in _STREET_TYPES for _, _, t in chain):
            out.append((chain[0][0], chain[-1][1]))
        chain.clear()

    for p in parts:
        if chain and not _GAP.match(text[chain[-1][1]:p[0]]):
            flush()
        chain.append(p)
    flush()
    return out
