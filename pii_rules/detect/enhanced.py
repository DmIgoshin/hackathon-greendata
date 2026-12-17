"""Enhanced-mode only detectors (the baseline rules stay untouched).

Every ``find_*`` returns ``Cand`` objects on the original string, like ``pdn_rules``.
Contents: free-text passwords / CVV / OTP / card expiry, credentials in URLs, secrets in SQL tuples and
CSV rows (by column name), foreign phones, timestamps, English dates, regex addresses (Russian and
US/UK; Natasha's AddrExtractor takes ~0.5 ms per char and is not used in this mode), sentence-bounded
labeled addresses and a few boundary fixes (UUID in URL paths, division code inside tokens, typed ids).
"""
from __future__ import annotations

import re

from . import pdn_rules as P
from .pdn_rules import Cand

_I = re.IGNORECASE
_MONTHS_EN = ("January|February|March|April|May|June|July|August|September|October|November|December"
              "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec")
_MON3 = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"}


# ---------------------------------------------------------------------------------------------
# free-text passwords, CVV, OTP, card expiry, URL credentials
# ---------------------------------------------------------------------------------------------
_PW_WORD = re.compile(r"(?<![\w\-])(?:passw(?:or)?d|passphrase|pass|pwd|парол[ьяюеи]|пасс?ворд)(?![\w\-])", _I)
_PW_SEP_WORDS = {"is", "was", "are", "=", ":", "—", "–", "-", "--", "это", "равен", "equals"}
_PW_TOKEN = re.compile(r"[ \t]*,?[ \t]*(?P<t>[^\s,;]+)")
_PW_GLUED_SEP = re.compile(r"[ \t]*(?:[:=]|—|–|-{1,2}(?=[ \t]))[ \t]*")
_PW_STOPWORDS = {
    "is", "was", "are", "the", "this", "that", "and", "for", "with", "not", "must", "should", "can", "will",
    "have", "has", "from", "your", "reset", "required", "incorrect", "wrong", "expired", "hash", "hashed",
    "empty", "null", "none", "true", "false", "undefined", "fail", "failed", "пароль", "пароля", "должен",
    "должна", "неверный", "неверен", "истёк", "истек", "пустой",
}
_PW_CODEISH = re.compile(r"^(?:[$<{%]|\w+\.\w+|\w+\(|https?:|\.{2,}|\*{2,}|x{3,}$)", _I)
MAX_FILLER_WORDS = 4


def _pw_value_ok(v: str, has_sep: bool) -> bool:
    if len(v) < 6 or v.lower() in _PW_STOPWORDS or _PW_CODEISH.match(v) or any(c in v for c in "()[]{}<>\\"):
        return False
    digits = any(c.isdigit() for c in v)
    syms = any(not c.isalnum() for c in v)
    upper = any(c.isupper() for c in v)
    lower = any(c.islower() for c in v)
    if has_sep:
        return digits or syms or (upper and lower and len(v) >= 8)
    return sum((upper, lower, digits, syms)) >= 3


def _clean_value(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s] in "\"'`":
        s += 1
    while e > s and text[e - 1] in ".\"'`):":
        e -= 1
    return s, e


def _value_pos(text: str, i: int, max_filler: int) -> tuple[int, bool] | None:
    """Start of the value after a password word that ends at ``i`` and whether a separator was seen."""
    g = _PW_GLUED_SEP.match(text, i)
    if g:
        return g.end(), True
    bare = None
    for n in range(max_filler + 1):
        t = _PW_TOKEN.match(text, i)
        if t is None:
            break
        tok = t.group("t")
        if tok.lower() in _PW_SEP_WORDS or (len(tok) > 1 and tok[-1] in ":="):
            nxt = _PW_TOKEN.match(text, t.end())
            return (nxt.start("t"), True) if nxt else None
        if n == 0:
            bare = (t.start("t"), False)
        if tok[-1] in ".!?":
            break
        i = t.end()
    return bare


def find_free_passwords(text: str) -> list[Cand]:
    """A password word, up to four filler words and a separator (``:``, ``=``, a dash, ``is``/``was``),
    then a password-looking value: ``Пароль от VPN — x``, ``password for the db is x``, ``pwd x``."""
    low = text.lower()
    if not any(k in low for k in ("pass", "pwd", "парол", "пасс", "пасв")):
        return []
    out = []
    for m in _PW_WORD.finditer(text):
        short = m.group().lower() in ("pass", "pwd")
        pos = _value_pos(text, m.end(), 0 if short else MAX_FILLER_WORDS)
        if pos is None:
            continue
        t = _PW_TOKEN.match(text, pos[0])
        if t is None or t.start("t") != pos[0]:
            continue
        s, e = _clean_value(text, t.start("t"), t.end("t"))
        if _pw_value_ok(text[s:e], pos[1]):
            out.append(Cand(s, e, "SECRET", "pdn", {"kind": "password", "free": True}))
    return out


_CVV_BARE = re.compile(r"(?<![\w\-])(?:cvv2?|cvc2?|cid)[ \t]*[:=]?[ \t]*(?P<v>\d{3,4})(?![\w.,]?\d)", _I)
_OTP_BARE = re.compile(
    r"(?<![\w\-])(?:otp(?:[ \-]?(?:код|code))?|одноразовый[ ]код|код[ ]подтверждения|код[ ]из[ ](?:sms|смс))"
    r"[ \t]*[:=]?[ \t]*(?P<v>\d{4,8})(?![\w.,]?\d)", _I)
_PIN_BARE = re.compile(r"(?<![\w\-])(?:пин[ \-]?код|pin[ \-]?(?:code)?)[ \t]*[:=]?[ \t]*(?P<v>\d{4,6})(?![\w.,]?\d)", _I)


def find_bare_codes(text: str) -> list[Cand]:
    """``CVV 172`` / ``OTP 565767`` / ``код из SMS 649239`` without a colon."""
    if not any(c.isdigit() for c in text):
        return []
    out = []
    for kind, rx in (("cvv", _CVV_BARE), ("otp", _OTP_BARE), ("pin", _PIN_BARE)):
        for m in rx.finditer(text):
            out.append(Cand(m.start("v"), m.end("v"), "SECRET", "pdn", {"kind": kind, "free": True}))
    return out


_EXP_LABEL = (r"(?:действует[ ]до|действительна[ ]до|годна[ ]до|срок(?:[ ]действия)?(?:[ ]карты)?|"
              r"exp(?:iry|ires|iration)?(?:[ ]date)?|valid[ ](?:thru|until|through|to))")
_CARD_EXP_FREE = re.compile(
    r"(?<![\w\-])" + _EXP_LABEL + r"[ \t]*[:=]?[ \t]*[\"'(]?(?P<v>(?:0[1-9]|1[0-2])[ ]?/[ ]?(?:\d{4}|\d{2}))(?![\d/])", _I)


def find_card_exp_free(text: str) -> list[Cand]:
    if "/" not in text:
        return []
    return [Cand(m.start("v"), m.end("v"), "CARD_EXP", "pdn", {"free": True}) for m in _CARD_EXP_FREE.finditer(text)]


_URL_CRED = re.compile(
    r"(?<=://)(?P<user>[^\s:/@]*):(?P<v>[^\s/]+)@(?=[A-Za-z0-9][A-Za-z0-9.\-]*(?::\d+)?(?:[/?#\s'\"`]|$))")


def find_url_credentials(text: str) -> list[Cand]:
    """``scheme://user:PASSWORD@host`` (the password may itself contain ``@``)."""
    if "://" not in text:
        return []
    out = []
    for m in _URL_CRED.finditer(text):
        v = m.group("v")
        if len(v) < 3 or v[0] in "${<" or v.isdigit() and len(v) <= 5:
            continue
        out.append(Cand(m.start("v"), m.end("v"), "SECRET", "pdn", {"kind": "url_password"}))
    return out


# ---------------------------------------------------------------------------------------------
# SQL tuples and CSV rows: the column name decides
# ---------------------------------------------------------------------------------------------
_SENSITIVE_COL = re.compile(
    r"^(?:cvv2?|cvc2?|cid|password|passwd|pwd|pass|pin|pin_?code|otp|secret|парол[ьяь]?|пароль|пин|пин_?код)$", _I)
_EXP_COL = re.compile(r"^(?:exp|expiry|expiration|exp_?date|expiry_?date|valid_?thru|срок|срок_?действия)$", _I)
_SQL_COLS = re.compile(r"\binsert[ \t\r\n]+(?:ignore[ \t\r\n]+)?into[ \t\r\n]+[\w.\"`\[\]]+[ \t\r\n]*\((?P<cols>[^()]*)\)"
                       r"[ \t\r\n]*values\b", _I)
_PLACEHOLDER_VAL = re.compile(r"^(?:null|default|\?|\$\d+|:\w+|%s|@\w+|true|false|\*+|x{3,})$", _I)
_EXP_VAL = re.compile(r"^(?:0[1-9]|1[0-2])[ ]?/[ ]?(?:\d{4}|\d{2})$")


def _split_fields(text: str, start: int, end: int, delim: str, quote: str) -> list[tuple[int, int]]:
    """Offsets of top-level fields of text[start:end] split at ``delim`` outside ``quote`` (doubled = escaped)."""
    out, i, s = [], start, start
    inq = False
    while i < end:
        c = text[i]
        if c == quote:
            if inq and i + 1 < end and text[i + 1] == quote:
                i += 2
                continue
            inq = not inq
        elif c == delim and not inq:
            out.append((s, i))
            s = i + 1
        i += 1
    out.append((s, end))
    return out


def _value_range(text: str, s: int, e: int) -> tuple[int, int]:
    """Strip blanks and one pair of quotes from the field text[s:e]."""
    while s < e and text[s] in " \t\r\n":
        s += 1
    while e > s and text[e - 1] in " \t\r\n":
        e -= 1
    if e - s >= 2 and text[s] in "'\"`" and text[e - 1] == text[s]:
        s, e = s + 1, e - 1
    return s, e


def _column_cands(text: str, names: list[str], fields: list[tuple[int, int]]) -> list[Cand]:
    out = []
    for name, (fs, fe) in zip(names, fields):
        sens, exp = bool(_SENSITIVE_COL.match(name)), bool(_EXP_COL.match(name))
        if not (sens or exp):
            continue
        s, e = _value_range(text, fs, fe)
        val = text[s:e]
        if e <= s or _PLACEHOLDER_VAL.match(val):
            continue
        if exp:
            if _EXP_VAL.match(val):
                out.append(Cand(s, e, "CARD_EXP", "pdn", {"column": name}))
        else:
            out.append(Cand(s, e, "SECRET", "pdn", {"column": name}))
    return out


def _col_names(text: str, s: int, e: int) -> list[str]:
    return [text[a:b].strip().strip("\"`'[]") for a, b in _split_fields(text, s, e, ",", '"')]


def _sql_tuples(text: str, pos: int):
    """Yield (start, end) of the inside of each ``( ... )`` tuple after VALUES, until ``;`` or the end."""
    n = len(text)
    i = pos
    while i < n:
        c = text[i]
        if c == ";":
            return
        if c == "(":
            j, inq, depth = i + 1, False, 1
            while j < n:
                d = text[j]
                if d == "'":
                    if inq and j + 1 < n and text[j + 1] == "'":
                        j += 2
                        continue
                    inq = not inq
                elif not inq:
                    if d == "(":
                        depth += 1
                    elif d == ")":
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            if depth != 0:
                return
            yield i + 1, j
            i = j + 1
            continue
        if c not in " \t\r\n,":
            if not text.startswith("--", i):
                return
            nl = text.find("\n", i)
            if nl == -1:
                return
            i = nl
        i += 1


def find_sql_columns(text: str) -> list[Cand]:
    """``INSERT INTO t (.., cvv, ..) VALUES ('..', '404'), (..)``: values of cvv/password/pin/exp columns."""
    if "(" not in text or "values" not in text.lower():
        return []
    out = []
    for m in _SQL_COLS.finditer(text):
        names = _col_names(text, m.start("cols"), m.end("cols"))
        if not any(_SENSITIVE_COL.match(n) or _EXP_COL.match(n) for n in names):
            continue
        for a, b in _sql_tuples(text, m.end()):
            fields = _split_fields(text, a, b, ",", "'")
            if len(fields) == len(names):
                out.extend(_column_cands(text, names, fields))
    return out


_CSV_HEADER = re.compile(r"^[ \t]*[A-Za-zА-Яа-яЁё_][\w ]{0,30}(?:[,;\t|][ \t]*[A-Za-zА-Яа-яЁё_][\w ]{0,30})+[ \t\r]*$")


def find_csv_columns(text: str) -> list[Cand]:
    """Header line ``id,pan,exp,cvv`` and the rows below it (until a blank line)."""
    if "\n" not in text:
        return []
    low = text.lower()
    if not any(k in low for k in ("cvv", "cvc", "cid", "pass", "pwd", "pin", "otp", "secret", "парол", "пин", "exp", "срок")):
        return []
    out = []
    pos, n = 0, len(text)
    lines = []
    while pos < n:
        nl = text.find("\n", pos)
        e = n if nl == -1 else nl
        lines.append((pos, e))
        pos = e + 1
    k = 0
    while k < len(lines) - 1:
        hs, he = lines[k]
        line = text[hs:he]
        if not _CSV_HEADER.match(line):
            k += 1
            continue
        delim = max(",;\t|", key=line.count)  # the delimiter used most often in the header
        names = [text[a:b].strip().strip('"') for a, b in _split_fields(text, hs, he, delim, '"')]
        if not any(_SENSITIVE_COL.match(nm) or _EXP_COL.match(nm) for nm in names):
            k += 1
            continue
        k += 1
        while k < len(lines):
            rs, re_ = lines[k]
            if not text[rs:re_].strip():
                break
            fields = _split_fields(text, rs, re_ if text[re_ - 1:re_] != "\r" else re_ - 1, delim, '"')
            if len(fields) != len(names):
                break
            out.extend(_column_cands(text, names, fields))
            k += 1
    return out


def find_table_secrets(text: str) -> list[Cand]:
    return find_sql_columns(text) + find_csv_columns(text)


# ---------------------------------------------------------------------------------------------
# foreign phones
# ---------------------------------------------------------------------------------------------
_INTL_GROUP = r"[ \-.]?(?:\(\d{1,5}\)|\d{1,6})"
_INTL_PHONE = re.compile(r"(?<![\w+])\+(?!7)[1-9]\d{0,2}(?:" + _INTL_GROUP + r"){1,6}(?!\w)")
_INTL_GROUP_RX = re.compile(_INTL_GROUP)


def find_intl_phone(text: str) -> list[Cand]:
    """``+`` country code and 8-15 digits: E.164 and the usual national groupings (+7 stays with pdn_rules)."""
    if "+" not in text:
        return []
    out = []
    for m in _INTL_PHONE.finditer(text):
        raw = m.group()
        end, total = m.start() + 1, 0
        # count all digits; cut groups past 15 digits or a year-like group after a full-length number
        for g in re.finditer(r"[ \-.]?(?:\(\d{1,5}\)|\d{1,6})", raw[1:]):
            total_g = len(re.sub(r"\D", "", g.group()))
            if total + total_g > 15 or (total >= 9 and re.fullmatch(r"[ ](?:19|20)\d\d", g.group())):
                break
            total += total_g
            end = m.start() + 1 + g.end()
        if 8 <= total <= 15:
            out.append(Cand(m.start(), end, "PHONE", "pdn", {"intl": True}))
    return out


# ---------------------------------------------------------------------------------------------
# timestamps and dates
# ---------------------------------------------------------------------------------------------
_TS_NGINX = re.compile(
    r"(?<![\w/])(?P<d>\d{2})/(?P<mon>[A-Z][a-z]{2})/(?P<y>\d{4}):(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})(?:[ ][+-]\d{4})?(?!\d)")
_TS_SPACE = re.compile(
    r"(?<![\d\-])(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})[ T](?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})"
    r"(?:[.,]\d{1,9})?(?:[ ]?(?:Z|[+-]\d{2}:?\d{2}))?(?!\d)")
_TS_RU = re.compile(
    r"(?<![\d.])(?P<d>\d{2})\.(?P<mo>\d{2})\.(?P<y>\d{4})[ T](?P<h>\d{2}):(?P<mi>\d{2})(?::(?P<s>\d{2})(?:[.,]\d{1,9})?)?(?!\d)")


def find_timestamps(text: str) -> list[Cand]:
    """TIMESTAMP with the time part: ``2023-03-01 19:57:46,806``, ``01.02.2025 10:12:07``, nginx ``06/Dec/2026:03:47:32 +0300``."""
    if ":" not in text:
        return []
    out = []
    for m in _TS_NGINX.finditer(text):
        if m.group("mon").lower() in _MON3 and int(m.group("h")) < 24 and int(m.group("mi")) < 60 and int(m.group("s")) <= 60:
            out.append(Cand(m.start(), m.end(), "TIMESTAMP", "pdn"))
    for rx in (_TS_SPACE, _TS_RU):
        for m in rx.finditer(text):
            g = m.groupdict()
            if (1 <= int(g["mo"]) <= 12 and 1 <= int(g["d"]) <= 31 and int(g["h"]) < 24 and int(g["mi"]) < 60
                    and int(g.get("s") or 0) <= 60):
                out.append(Cand(m.start(), m.end(), "TIMESTAMP", "pdn"))
    return out


_DATE_EN = re.compile(
    r"(?<![\w/.\-])(?:"
    r"(?:%(mn)s)\.?[ ]+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?[ ]+\d{4}"
    r"|(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[ ]+(?:of[ ]+)?(?:%(mn)s)\.?,?[ ]+\d{4}"
    r"|(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/\d{4}"
    r")(?![\w/])(?!\.\d)" % {"mn": _MONTHS_EN}, _I)


def find_dates_en(text: str) -> list[Cand]:
    """``April 2, 2005`` / ``2 April 2005`` / US ``04/14/1992``."""
    if not any(c.isdigit() for c in text):
        return []
    return [Cand(m.start(), m.end(), "DATE", "pdn", {"en": True}) for m in _DATE_EN.finditer(text)]


# ---------------------------------------------------------------------------------------------
# identifiers
# ---------------------------------------------------------------------------------------------
_TB = r"(?<![\w\-/])"
_TA = r"(?![\w\-/])"
_TYPED_ID_ANY = re.compile(_TB + r"[A-Z]{2,6}[-_]\d{5,}(?:[-/]\d+)*" + _TA)
_UUID_URL = re.compile(r"(?<![0-9A-Za-z_\-])[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}(?![0-9A-Za-z_\-])")
_DIVISION_TOKEN = re.compile(r"(?<![\w\-])\d{3}-\d{3}(?![\w\-])")


def find_typed_id_any(text: str) -> list[Cand]:
    """``CLI-1234567``, ``CUST_123456789``: 2-6 capital letters, ``-`` or ``_``, at least 5 digits."""
    if "-" not in text and "_" not in text:
        return []
    return [Cand(m.start(), m.end(), "TYPED_ID", "pdn", {"any_prefix": True}) for m in _TYPED_ID_ANY.finditer(text)]


def find_uuid_url(text: str) -> list[Cand]:
    """UUID that may follow/precede ``/`` (URL paths)."""
    if "-" not in text:
        return []
    return [Cand(m.start(), m.end(), "UUID", "pdn") for m in _UUID_URL.finditer(text)]


def find_division_code(text: str) -> list[Cand]:
    """``123-456`` that is not a piece of a longer token (UUID, hash)."""
    if "-" not in text:
        return []
    return [Cand(m.start(), m.end(), "DIVISION_CODE", "pdn") for m in _DIVISION_TOKEN.finditer(text)]


# ---------------------------------------------------------------------------------------------
# addresses
# ---------------------------------------------------------------------------------------------
_RU_FULL = r"улица|проспект|проезд|переулок|площадь|шоссе|набережная|бульвар|тракт|аллея|линия"
_RU_ABBR = r"ул|просп|пр-т|пр-кт|пр|пер|пл|ш|наб|б-р"
_RU_WORDS = r"(?i:" + _RU_FULL + "|" + _RU_ABBR + ")"
_RU_NAME1 = r"[А-ЯЁ][а-яё\-]+"
_RU_NAME = (_RU_NAME1 + r"(?:(?:[ ](?:" + _RU_NAME1 + r"|\d+[а-я\-]*)){1,2}(?=[ ]*,|[ ]+\d))?")
_RU_PART = r"(?i:д|дом|корп|корпус|кор|к|стр|строение|кв|квартира|оф|офис|пом|помещение|лит|эт|этаж|подъезд)"
_RU_HOUSE = r"\d+(?:[-/]\d+)?[а-я]?(?!\d)"
_RU_STREET = (r"(?:" + _RU_WORDS + r"(?:\.[ ]*|[ ]+)" + _RU_NAME
              + r"|" + _RU_NAME1 + r"[ ](?i:" + _RU_FULL + r"))"
              r"(?=,?[ ]*(?:" + _RU_HOUSE + r"|(?i:д|дом)\b))")
_RU_TAIL = (r"(?:,?[ ]*" + _RU_HOUSE + r")?"
            r"(?:,?[ ]*" + _RU_PART + r"\.?[ ]*\d+[\wа-я/\-]*)*")
_RU_CITY = r"[А-ЯЁ][а-яё\-]+(?:[ \-][А-ЯЁ][а-яё\-]+)?"
_RU_PREFIX = (r"(?:\d{6},[ ]*)?"
              r"(?:(?:" + _RU_NAME1 + r"[ ](?:обл(?:\.|асть)|край|респ(?:\.|ублика)),[ ]*)?"
              r"(?:(?i:г|город|пгт|пос|с|д|дер)\.?[ ]*" + _RU_CITY + r",[ ]*|" + _RU_CITY + r",[ ]*))?")
_RU_ADDR = re.compile(r"(?<![\w])" + _RU_PREFIX + _RU_STREET + _RU_TAIL)

_EN_KIND = (r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way|Place|Pl|Square|"
            r"Terrace|Close|Crescent|Gardens|Park|Row|Hill|Grove)")
_EN_POST = r"(?:[A-Z]{2}[ ]\d{5}(?:-\d{4})?|[A-Z]{1,2}\d[A-Z\d]?[ ]\d[A-Z]{2})"
_EN_ADDR = re.compile(
    r"(?<![\w])(?:(?:Flat|Apt|Unit|Suite|Apartment)\.?[ ]\w+,[ ]*)?\d{1,5}[ ][A-Z][a-z]+(?:[ ][A-Z][a-z]+)?[ ]" + _EN_KIND
    + r"\.?,[ ]*[A-Z][a-z]+(?:[ ][A-Z][a-z]+)?,?[ ]" + _EN_POST
    + r"(?:,[ ]*(?:USA|UK|United[ ]Kingdom|United[ ]States|US|Canada|England))?(?!\w)")


def find_unlabeled_addresses(text: str) -> list[Cand]:
    """Russian addresses around a street word and US/UK ``12 Oak Lane, City, ST 12345`` addresses."""
    out = []
    if _HAS_STREET(text):
        for m in _RU_ADDR.finditer(text):
            s, e = m.span()
            while e > s and text[e - 1] in " ,.":
                e -= 1
            out.append(Cand(s, e, "ADDRESS", "regex", {"labeled": False}))
    if any(c.isdigit() for c in text):
        for m in _EN_ADDR.finditer(text):
            out.append(Cand(m.start(), m.end(), "ADDRESS", "regex", {"labeled": False}))
    return out


_STREET_QUICK = re.compile(r"ул|пр-?[тк]|просп|проезд|пер|пл|ш[. о]|наб|б-р|бульвар|тракт|аллея|линия|улиц", _I)


def _HAS_STREET(text: str) -> bool:
    return _STREET_QUICK.search(text) is not None


_ABBREV = {
    "г", "гор", "ул", "д", "дом", "кв", "корп", "к", "стр", "с", "оф", "пр", "пр-т", "пр-кт", "пл", "пер", "наб",
    "ш", "б-р", "обл", "р-н", "мкр", "п", "пос", "ст", "тер", "лит", "пом", "ком", "тел", "им", "ав", "эт",
    "ave", "st", "rd", "blvd", "dr", "ln", "apt", "ste", "no", "fl", "bldg", "hwy", "ct", "pl", "mt", "ft", "flat",
}
_SENT_END = re.compile(r"[.!?…](?=[ \t]+[A-ZА-ЯЁ])")
ADDRESS_MAX = 200


def cut_address(text: str, s: int, e: int) -> int:
    """New end of a labeled address text[s:e]: stop at a sentence end (not after an abbreviation), cap the length."""
    e = min(e, s + ADDRESS_MAX)
    for m in _SENT_END.finditer(text, s, e):
        k = m.start()
        w = k
        while w > s and (text[w - 1].isalnum() or text[w - 1] == "-"):
            w -= 1
        word = text[w:k].lower()
        if word in _ABBREV or (len(word) == 1 and word.isalpha()):
            continue
        e = k
        break
    while e > s and (text[e - 1].isspace() or text[e - 1] in ",;:"):
        e -= 1
    if e > s and text[e - 1] == "." and not (e - s >= 2 and text[e - 2].isalpha() and text[max(s, e - 4):e - 1].lower().strip(" ,.") in _ABBREV):
        e -= 1
    return e


def find_labeled_addresses(text: str) -> list[Cand]:
    """Labeled addresses (``Address: ...``) cut at the end of the sentence and capped in length."""
    out = []
    for c in P.find_labeled_addresses(text):
        e = cut_address(text, c.start, c.end)
        if e > c.start:
            out.append(Cand(c.start, e, c.type, c.source, c.meta))
    return out
