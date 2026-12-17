"""Secret detectors: gitleaks rules, key/value secrets, JWT, PEM blocks, high-entropy tokens.

Every ``find_*`` returns ``Cand`` objects (see pdn_rules) on the original string.
All regexes are compiled once at import.
"""
from __future__ import annotations

import math
import re
import warnings
from collections import Counter

from .gitleaks_rules import RULES as _RAW_RULES
from .pdn_rules import Cand

# ---------------------------------------------------------------------------------------------
# gitleaks
# ---------------------------------------------------------------------------------------------
_RULES: list[tuple[str, re.Pattern, int, float | None]] = []
_KW_INDEX: dict[str, list[int]] = {}
_NO_KW: list[int] = []

for _r in _RAW_RULES:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # RE2 sets like [[...]] are fine
        _rx = re.compile(_r["regex"])
    _idx = len(_RULES)
    _RULES.append((_r["id"], _rx, int(_r.get("secretGroup") or 0), _r.get("entropy")))
    if _r["keywords"]:
        for _kw in _r["keywords"]:
            _KW_INDEX.setdefault(_kw, []).append(_idx)
    else:
        _NO_KW.append(_idx)
del _r, _rx, _idx


def shannon_entropy(s: str) -> float:
    """Shannon entropy of ``s`` in bits per character."""
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def find_gitleaks(text: str) -> list[Cand]:
    """Run gitleaks rules whose keyword occurs (lowercase substring) in the text."""
    lower = text.lower()
    active = set(_NO_KW)
    for kw, idxs in _KW_INDEX.items():
        if kw in lower:
            active.update(idxs)
    out: list[Cand] = []
    for idx in sorted(active):
        rid, rx, group, entropy = _RULES[idx]
        for m in rx.finditer(text):
            g = group
            if not g:
                g = next((i for i in range(1, (rx.groups or 0) + 1) if m.group(i)), 0)
            s, e = m.span(g)
            if s < 0 or e <= s:
                continue
            if entropy is not None and shannon_entropy(text[s:e]) < entropy:
                continue
            out.append(Cand(s, e, "SECRET", f"gitleaks:{rid}", {"rule": rid}))
    return out


# ---------------------------------------------------------------------------------------------
# JSON / YAML / env keys
# ---------------------------------------------------------------------------------------------
_KEYWORD = (r"(?:client[_\-]?secret|access[_\-]?token|refresh[_\-]?token|private[_\-]?key|api[_\-]?key"
            r"|apikey|passwd|password|pwd|secret|token)(?:[_\-]?(?:key|value|string))?")
_JSONKEY = re.compile(
    r"""(?<![A-Za-z0-9])(?P<key>""" + _KEYWORD + r""")["']?[ \t]*[:=][ \t]*"""
    r"""(?:"(?P<q1>[^"\n]+)"|'(?P<q2>[^'\n]+)'|(?P<u>[^\s,;"'}\]]+))""", re.I)
_PASSWORDISH = re.compile(r"pass|pwd", re.I)
_PLACEHOLDER = re.compile(r"^(?:[$<{%*]|null$|none$|true$|false$|undefined$|x{3,}$|\.{3,}$)", re.I)


def find_jsonkey(text: str) -> list[Cand]:
    """Value of secret-looking keys: ``"password": "..."``, ``pwd=...``, ``MY_API_TOKEN=...``."""
    if ":" not in text and "=" not in text:
        return []
    out = []
    for m in _JSONKEY.finditer(text):
        for name in ("q1", "q2", "u"):
            if m.group(name) is not None:
                s, e = m.start(name), m.end(name)
                break
        val = text[s:e]
        if _PLACEHOLDER.match(val):
            continue
        if not _PASSWORDISH.search(m.group("key")) and len(val) < 8:
            continue  # token/secret/api_key need a value that looks like a secret
        out.append(Cand(s, e, "SECRET", "jsonkey", {"key": m.group("key").lower()}))
    return out


# ---------------------------------------------------------------------------------------------
# JWT and PEM
# ---------------------------------------------------------------------------------------------
_JWT = re.compile(r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{5,}\.eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]+")
_PEM = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)")


def find_jwt(text: str) -> list[Cand]:
    if "eyJ" not in text:
        return []
    return [Cand(m.start(), m.end(), "JWT", "jwt") for m in _JWT.finditer(text)]


def find_pem(text: str) -> list[Cand]:
    if "PRIVATE KEY" not in text:
        return []
    return [Cand(m.start(), m.end(), "PRIVATE_KEY", "gitleaks:private-key", {"rule": "private-key"})
            for m in _PEM.finditer(text)]


# ---------------------------------------------------------------------------------------------
# high-entropy tokens
# ---------------------------------------------------------------------------------------------
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9+/_\-=.:@~\\%#$])[A-Za-z0-9+/_\-=]{24,}(?![A-Za-z0-9+/_\-=@:\\])(?!\.[A-Za-z0-9])")
_UUID = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
_HEX = re.compile(r"(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
_WORD = re.compile(r"[A-Za-z]?[a-z]{3,}")
ENTROPY_THRESHOLD = 4.0


def _wordy(tok: str) -> bool:
    """True when most of the token is made of lowercase/Capitalized words (identifiers, slugs)."""
    return sum(len(w) for w in _WORD.findall(tok)) / len(tok) > 0.5


def find_entropy(text: str) -> list[Cand]:
    """Standalone tokens of >= 24 chars with entropy >= 4.0 bits/char, a digit and a letter.

    UUIDs and hex digests of 32/40/64 chars (type HASH) and paths/URLs are skipped.
    """
    if len(text) < 24:
        return []
    out = []
    for m in _TOKEN.finditer(text):
        s, e = m.span()
        tok = m.group()
        eq = tok.find("=")
        if 0 < eq < len(tok) - 1 and not tok[eq + 1] == "=":  # KEY=value glued together
            s += eq + 1
            tok = tok[eq + 1:]
            if len(tok) < 24:
                continue
        if tok[0] in "/~" or tok.startswith("-"):
            continue
        if tok.count("/") > 1 and tok.count("/") / len(tok) > 0.08:
            continue
        if _UUID.fullmatch(tok) or _HEX.fullmatch(tok):
            continue
        if not (any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok)):
            continue
        if _wordy(tok):
            continue
        ent = shannon_entropy(tok)
        if ent >= ENTROPY_THRESHOLD:
            out.append(Cand(s, e, "TOKEN", "entropy", {"entropy": round(ent, 2)}))
    return out
