"""Level-1 detection: ``detect(text, mode, ner)`` -> non-overlapping ``Span`` list.

Candidates of all detectors are accepted in a fixed priority order; a candidate that overlaps an
already accepted span is dropped entirely. PERSON (Natasha) goes last and only keeps the
fragments that no other span covers.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

from ..spans import Span
from . import enhanced as X
from . import ner as _ner
from . import pdn_rules as P
from . import secrets as S
from .pdn_rules import Cand

MODES = ("baseline", "enhanced")


def _key(c: Cand):
    return (c.start, -(c.end - c.start))


def detect(text: str, mode: str = "enhanced", ner: bool = True) -> list[Span]:
    """Find personal data and secrets in ``text``.

    Returns spans sorted by start, never overlapping, with ``text[s.start:s.end] == s.text``.
    ``mode="baseline"`` simple format rules only (no checksums, no secret scanners);
    ``mode="enhanced"`` adds checksum/label gating, secrets, entropy tokens and Latin-context names.
    ``ner=False`` skips Natasha (PERSON, and in baseline mode unlabeled ADDRESS; enhanced finds
    unlabeled addresses with regexes, no model).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    if not text:
        return []
    enh = mode == "enhanced"
    n = len(text)
    mask = bytearray(n)
    out: list[Span] = []

    def accept(cands: Iterable[Cand]) -> None:
        for c in sorted(cands, key=_key):
            s, e = c.start, c.end
            if e <= s or mask.find(1, s, e) != -1:
                continue
            mask[s:e] = b"\x01" * (e - s)
            out.append(Span(s, e, c.type, text[s:e], c.source, 1.0, c.meta))

    def carve(cands: Iterable[Cand]) -> None:
        """Addresses: where another detector already holds a span, keep the part in front of it."""
        for c in sorted(cands, key=_key):
            s, e = c.start, c.end
            hit = mask.find(1, s, e)
            if hit != -1:
                e = hit
                while e > s and (text[e - 1].isspace() or text[e - 1] in ",;:(-"):
                    e -= 1
                if e - s < 8:
                    continue
            if e > s and mask.find(1, s, e) == -1:
                mask[s:e] = b"\x01" * (e - s)
                out.append(Span(s, e, c.type, text[s:e], c.source, 1.0, c.meta))

    groups: list[Callable[[], Iterable[Cand]]] = [lambda: P.find_labeled_secrets(text)]
    if enh:
        groups += [
            lambda: S.find_pem(text),
            lambda: S.find_jwt(text),
            lambda: S.find_gitleaks(text),
            lambda: S.find_jsonkey(text),
            lambda: X.find_free_passwords(text) + X.find_bare_codes(text) + X.find_url_credentials(text),
            lambda: X.find_table_secrets(text),
            lambda: X.find_card_exp_free(text),
        ]

    def addresses() -> list[Cand]:
        found = P.find_labeled_addresses(text)
        if ner:
            for s, e in _ner.address_spans(text):
                found.append(Cand(s, e, "ADDRESS", "natasha", {"labeled": False}))
        return found

    if not enh:
        groups.append(addresses)
    groups += [
        lambda: P.find_geo(text),
        lambda: P.find_email(text),
        lambda: P.find_typed_id(text) + (X.find_typed_id_any(text) if enh else []),
        lambda: X.find_uuid_url(text) if enh else P.find_uuid(text),
        lambda: P.find_timestamp(text) + (X.find_timestamps(text) if enh else []),
        lambda: P.find_ipv4(text, enh),
        lambda: P.find_ipv6(text),
        lambda: P.find_date(text) + (X.find_dates_en(text) if enh else []),
        lambda: P.find_phone(text, enh) + (X.find_intl_phone(text) if enh else []),
        lambda: P.find_snils(text, enh),
        lambda: X.find_division_code(text) if enh else P.find_division_code(text),
        lambda: P.find_account(text, enh),
        lambda: P.find_card(text, enh),
        lambda: P.find_ogrn(text, enh),
        lambda: P.find_ogrnip(text, enh),
        lambda: P.find_passport(text, enh),
        lambda: P.find_inn(text, enh),
        lambda: P.find_kpp(text, enh),
    ]
    for group in groups:
        accept(group())
    if enh:  # addresses last: they give way to document numbers etc. found inside the same sentence
        carve(X.find_labeled_addresses(text) + X.find_unlabeled_addresses(text))
        accept(S.find_entropy(text))

    if ner and _ner.CYR_UPPER.search(text):
        for s, e in _ner.person_spans(text, mixed=enh, fast=enh):
            i = s
            while i < e:
                a = mask.find(0, i, e)
                if a == -1:
                    break
                b = mask.find(1, a, e)
                if b == -1:
                    b = e
                i = b
                while a < b and not text[a].isalnum():
                    a += 1
                while b > a and not text[b - 1].isalnum():
                    b -= 1
                if b - a >= 2:
                    mask[a:b] = b"\x01" * (b - a)
                    out.append(Span(a, b, "PERSON", text[a:b], "natasha", 1.0, None))
    out.sort(key=lambda sp: sp.start)
    return out
