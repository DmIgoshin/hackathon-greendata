"""Format detectors of personal data (baseline rules) with optional checksum logic.

Every ``find_*`` function returns a list of ``Cand`` (start, end, type, source, meta) on the
ORIGINAL string. ``enhanced=True`` switches on checksum / label gating for numbers.
Priority between detectors is decided by the engine, not here.
"""
from __future__ import annotations

import ipaddress
import re
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

from . import checksums as cs


class Cand(NamedTuple):
    start: int
    end: int
    type: str
    source: str
    meta: dict | None = None


_I = re.IGNORECASE
_HAS_DIGIT = re.compile(r"\d").search

# ---------------------------------------------------------------------------------------------
# boundaries
# ---------------------------------------------------------------------------------------------
# a digit run is not cut: no digit before/after, also not through a single space or dash
_DB = r"(?<!\d)(?<!\d[ \-])"
_DA = r"(?!\d)(?![ \-]\d)"
# identifiers are not cut out of a longer token of letters/digits/_/-//
_TB = r"(?<![\w\-/])"
_TA = r"(?![\w\-/])"

# ---------------------------------------------------------------------------------------------
# labeled secrets
# ---------------------------------------------------------------------------------------------
_TAIL = r"""["']?[ \t]*[:=][ \t]*"""


def _digit_value(lo: int, hi: int) -> str:
    d = r"\d{%d,%d}" % (lo, hi)
    return r"""(?:"(?P<v1>%s)"|'(?P<v2>%s)'|(?P<v3>%s)(?![^\s,;}\])"']))""" % (d, d, d)


_SECRET_PATTERNS = [
    ("cvv", re.compile(r"(?<!\w)(?:cvv2?|cvc2?)" + _TAIL + _digit_value(3, 4), _I)),
    ("pin", re.compile(r"(?<!\w)(?:pin(?:[ \-]?(?:код|code))?|пин(?:[ \-]?код)?)" + _TAIL + _digit_value(4, 6), _I)),
    ("otp", re.compile(
        r"(?<!\w)(?:otp(?:[ \-]?(?:код|code))?|одноразовый[ ]код|код[ ]подтверждения|код[ ]из[ ](?:sms|смс))"
        + _TAIL + _digit_value(4, 8), _I)),
    ("password", re.compile(
        r"""(?<!\w)(?:password|пароль)""" + _TAIL
        + r"""(?:"(?P<v1>[^"\n]+)"|'(?P<v2>[^'\n]+)'|(?P<v3>[^\s,;"'][^\s,;]*))""", _I)),
]
_CARD_EXP = re.compile(
    r"(?<!\w)(?:exp(?:iry|ires)?|valid[ ]thru|срок[ ]действия(?:[ ]карты)?)" + _TAIL
    + r"""(?:["']?)(?P<v>(?:0[1-9]|1[0-2])[ ]?/[ ]?(?:\d{4}|\d{2})(?!\d))""", _I)


def _group_span(m: re.Match) -> tuple[int, int]:
    for name in ("v1", "v2", "v3", "v"):
        try:
            if m.group(name) is not None:
                return m.start(name), m.end(name)
        except IndexError:
            continue
    return m.start(), m.end()


def find_labeled_secrets(text: str) -> list[Cand]:
    """CVV / PIN / OTP / PASSWORD (type SECRET) and CARD_EXP: only the value is the span."""
    if ":" not in text and "=" not in text:
        return []
    out: list[Cand] = []
    for kind, rx in _SECRET_PATTERNS:
        for m in rx.finditer(text):
            s, e = _group_span(m)
            out.append(Cand(s, e, "SECRET", "pdn", {"kind": kind}))
    for m in _CARD_EXP.finditer(text):
        out.append(Cand(m.start("v"), m.end("v"), "CARD_EXP", "pdn"))
    return out


# ---------------------------------------------------------------------------------------------
# labeled addresses and coordinates
# ---------------------------------------------------------------------------------------------
_ADDR_LABEL = (r"(?:residential_address|registration_address|merchant_address|address"
               r"|адрес[ ]проживания|адрес[ ]регистрации|адрес[ ]торговой[ ]точки|адрес)")
_ADDRESS = re.compile(
    r"(?<!\w)" + _ADDR_LABEL + _TAIL + r"""(?:"(?P<q>(?:[^"\\\n]|\\.)+)"|(?P<u>[^;\n"][^;\n]*))""", _I)


def find_labeled_addresses(text: str) -> list[Cand]:
    """ADDRESS after a label; JSON values are taken without quotes, plain ones run to ; / newline."""
    if ":" not in text and "=" not in text:
        return []
    out = []
    for m in _ADDRESS.finditer(text):
        if m.group("q") is not None:
            s, e = m.start("q"), m.end("q")
        else:
            s, e = m.start("u"), m.end("u")
            while e > s and text[e - 1].isspace():
                e -= 1
        if e > s:
            out.append(Cand(s, e, "ADDRESS", "pdn", {"labeled": True}))
    return out


_NUM = r"[+-]?\d+(?:\.\d+)?"
_GEO_LABELED = re.compile(
    r"(?<!\w)(?P<lab>latitude|lat|широта|longitude|lon|долгота)" + _TAIL + r"(?P<v>" + _NUM + r")(?![\w.])", _I)
_GEO_PAIR = re.compile(r"(?<![\d.])(?P<a>[+-]?\d{1,2}\.\d+)[ \t]*[,;][ \t]*(?P<b>[+-]?\d{1,3}\.\d+)(?![\d.])")
_LAT_WORDS = ("lat", "latitude", "широта")


def _in_range(value: str, limit: int) -> bool:
    try:
        return abs(Decimal(value)) <= limit
    except InvalidOperation:
        return False


def find_geo(text: str) -> list[Cand]:
    """GEO: labeled lat/lon values and unlabeled ``lat, lon`` pairs with fractional parts."""
    out = []
    if (":" in text or "=" in text):
        for m in _GEO_LABELED.finditer(text):
            limit = 90 if m.group("lab").lower() in _LAT_WORDS else 180
            if _in_range(m.group("v"), limit):
                out.append(Cand(m.start("v"), m.end("v"), "GEO", "pdn", {"labeled": True}))
    if "." in text and ("," in text or ";" in text):
        for m in _GEO_PAIR.finditer(text):
            if _in_range(m.group("a"), 90) and _in_range(m.group("b"), 180):
                out.append(Cand(m.start(), m.end(), "GEO", "pdn", {"labeled": False}))
    return out


# ---------------------------------------------------------------------------------------------
# simple format detectors
# ---------------------------------------------------------------------------------------------
_EMAIL = re.compile(r"(?<![\w.%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_TYPED_ID = re.compile(
    _TB + r"(?:CIF|REP|BEN|ACC|DEP|CARD|MID|TERM|USR|LN|CORR|DOC|AML|ПП|КД)-\d+(?:[-/]\d+)*" + _TA)
_UUID = re.compile(_TB + r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}" + _TA)
_TS = re.compile(
    r"(?<![\d\-])(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})T(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})"
    r"(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})?(?![\d])")
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d)(?!\.\d)")
_IPV6 = re.compile(
    r"(?<![0-9A-Za-z:])(?:[0-9A-Fa-f]{0,4}:){2,7}(?:[0-9A-Fa-f]{1,4}|(?:\d{1,3}\.){3}\d{1,3})?(?![0-9A-Za-z:])")
_MONTHS = ("января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря")
_DATE_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_DATE_MON = r"(?:0?[1-9]|1[0-2])"
_DATE = re.compile(
    r"(?<![\d.\-/])(?:"
    r"%(d)s[./-]%(m)s[./-]\d{4}"
    r"|\d{4}-%(m)s-%(d)s"
    r"|%(d)s[  ]+(?:%(mn)s)[  ]+\d{4}"
    r")(?!\d)(?!\.\d)" % {"d": _DATE_DAY, "m": _DATE_MON, "mn": _MONTHS}, _I)


def find_email(text: str) -> list[Cand]:
    if "@" not in text:
        return []
    return [Cand(m.start(), m.end(), "EMAIL", "pdn") for m in _EMAIL.finditer(text)]


def find_typed_id(text: str) -> list[Cand]:
    if "-" not in text:
        return []
    return [Cand(m.start(), m.end(), "TYPED_ID", "pdn") for m in _TYPED_ID.finditer(text)]


def find_uuid(text: str) -> list[Cand]:
    if "-" not in text:
        return []
    return [Cand(m.start(), m.end(), "UUID", "pdn") for m in _UUID.finditer(text)]


def find_timestamp(text: str) -> list[Cand]:
    if "T" not in text:
        return []
    out = []
    for m in _TS.finditer(text):
        mo, d, h, mi, s = (int(m.group(g)) for g in ("mo", "d", "h", "mi", "s"))
        if 1 <= mo <= 12 and 1 <= d <= 31 and h <= 23 and mi <= 59 and s <= 60:
            out.append(Cand(m.start(), m.end(), "TIMESTAMP", "pdn"))
    return out


_VERSION_WORD = re.compile(r"(?<![A-Za-z])(?:version|версия|версии|версию|ver|release|релиз)\.?[ \t:=]*$", _I)
_PRERELEASE = re.compile(r"-(?:[A-Za-z]|\d+[A-Za-z])")


def ipv4_is_version(text: str, start: int, end: int) -> bool:
    """``v1.16.15.7``, ``version 1.2.3.4``, ``1.2.3.4-beta``: a version string, not an address."""
    if start > 0 and text[start - 1] in "vV" and (start < 2 or not text[start - 2].isalnum()):
        return True
    if _VERSION_WORD.search(text[max(0, start - 14):start]):
        return True
    return _PRERELEASE.match(text, end) is not None


_PHONE_LABEL = re.compile(r"(?<![^\W\d_])(?:тел|phone|моб|mob|tel|факс|fax|whatsapp|viber|вайбер|ватсап|звон)", _I)


def phone_labeled(text: str, start: int) -> bool:
    return _PHONE_LABEL.search(text, max(0, start - 25), start) is not None


def find_ipv4(text: str, enhanced: bool = False) -> list[Cand]:
    """IPV4. Enhanced: version strings (``v1.16.15.7``, ``version 1.2.3.4``, ``1.2.3.4-beta``) are not addresses."""
    if "." not in text:
        return []
    out = []
    for m in _IPV4.finditer(text):
        if all(int(p) <= 255 for p in m.group().split(".")):
            if enhanced and ipv4_is_version(text, m.start(), m.end()):
                continue
            out.append(Cand(m.start(), m.end(), "IPV4", "pdn"))
    return out


def find_ipv6(text: str) -> list[Cand]:
    if text.count(":") < 2:
        return []
    out = []
    for m in _IPV6.finditer(text):
        try:
            ipaddress.IPv6Address(m.group())
        except ValueError:
            continue
        out.append(Cand(m.start(), m.end(), "IPV6", "pdn"))
    return out


def find_date(text: str) -> list[Cand]:
    """DATE in the listed formats; day 1-31 and month 1-12 only (no calendar check)."""
    if not _HAS_DIGIT(text):
        return []
    return [Cand(m.start(), m.end(), "DATE", "pdn") for m in _DATE.finditer(text)]


# ---------------------------------------------------------------------------------------------
# labels near numbers (enhanced mode)
# ---------------------------------------------------------------------------------------------
_LB = r"(?<![^\W\d_])"
_LABELS = {
    "inn": re.compile(_LB + r"(?:инн|inn)", _I),
    "kpp": re.compile(_LB + r"(?:кпп|kpp)", _I),
    "snils": re.compile(_LB + r"(?:снилс|snils)", _I),
    "ogrn": re.compile(_LB + r"(?:огрн(?!ип)|ogrn(?!ip))", _I),
    "ogrnip": re.compile(_LB + r"(?:огрнип|ogrnip)", _I),
    "card": re.compile(_LB + r"(?:карт(?:а|ы|у|е|ой)|card)", _I),
    "account": re.compile(_LB + r"(?:сч[её]т[а-яё]*|р/с|account|acct)", _I),
    "passport": re.compile(_LB + r"(?:паспорт[а-яё]*|passport|серия|серии)", _I),
}
LABEL_WINDOW = 25
_LIKE = re.compile(r"-(?:like|подобн)", _I)


def label_end(kind: str, text: str, start: int) -> int:
    """End offset (inside the window) of the last label of ``kind`` within 25 chars before ``start``, or -1."""
    window = text[max(0, start - LABEL_WINDOW):start]
    last = -1
    for m in _LABELS[kind].finditer(window):
        if _LIKE.match(window, m.end()):
            continue  # "SNILS-like number": the word describes the number, it does not label it
        last = m.end()
    return last


# ---------------------------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------------------------
_PHONE = re.compile(
    r"(?<![\w+])(?:\+7|[78])[ \-]?(?:\(\d{3}\)|\d{3})[ \-]?\d{3}[ \-]?\d{2}[ \-]?\d{2}(?!\d)")
_SNILS = re.compile(_DB + r"(?:\d{11}|\d{3}-\d{3}-\d{3} \d{2})" + _DA)
_DIVISION = re.compile(r"(?<![\d\-])\d{3}-\d{3}(?![\d\-])")
_ACCOUNT = re.compile(_DB + r"\d(?: ?\d){19}" + _DA)
_CARD = re.compile(_DB + r"(?:\d{16,19}|(?P<a>\d{4})(?P<sep>[ \-])\d{4}(?P=sep)\d{4}(?P=sep)\d{4}(?:(?P=sep)\d{1,3})?)" + _DA)
_OGRN = re.compile(_DB + r"\d{13}" + _DA)
_OGRNIP = re.compile(_DB + r"\d{15}" + _DA)
_PASSPORT = re.compile(_DB + r"(?:\d{10}|\d{4} \d{6}|\d{2} \d{2} \d{6})" + _DA)
_INN = re.compile(_DB + r"(?:\d{12}|\d{10})" + _DA)
_KPP = re.compile(r"(?<![0-9A-Za-z])\d{4}[0-9A-Z]{2}\d{3}(?![0-9A-Za-z])")
_INN_BEFORE_SLASH = re.compile(r"(?<!\d)(?:\d{12}|\d{10})/$")

_ACCOUNT_PREFIXES = {"30", "31", "32", "40", "41", "42", "43", "44", "45", "47", "20", "60"}
_CURRENCIES = {"810", "840", "978", "156", "392", "826", "756", "643", "398", "933", "985", "344", "702", "203",
               "949", "000"}


def _only_digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def find_phone(text: str, enhanced: bool) -> list[Cand]:
    """PHONE: +7 / 7 / 8 plus exactly 10 digits (so a 9-digit KPP is never a phone).
    Enhanced: a solid 11-digit number is a phone only after a phone label (otherwise SNILS or nothing)."""
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _PHONE.finditer(text):
        raw = m.group()
        if enhanced and raw.isdigit() and len(raw) == 11:
            if label_end("snils", text, m.start()) >= 0 or not phone_labeled(text, m.start()):
                continue
        out.append(Cand(m.start(), m.end(), "PHONE", "pdn"))
    return out


def _gate(text: str, s: int, e: int, typ: str, kind: str, valid: bool, enhanced: bool) -> Cand | None:
    """Baseline: accept always. Enhanced: accept when checksum valid or a label is close in front."""
    if not enhanced:
        return Cand(s, e, typ, "pdn")
    labeled = label_end(kind, text, s) >= 0
    if valid or labeled:
        return Cand(s, e, typ, "checksum" if valid else "pdn", {"checksum": valid, "labeled": labeled})
    return None


def find_snils(text: str, enhanced: bool) -> list[Cand]:
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _SNILS.finditer(text):
        c = _gate(text, m.start(), m.end(), "SNILS", "snils", cs.snils_valid(_only_digits(m.group())), enhanced)
        if c:
            out.append(c)
    return out


def find_division_code(text: str) -> list[Cand]:
    if "-" not in text:
        return []
    return [Cand(m.start(), m.end(), "DIVISION_CODE", "pdn") for m in _DIVISION.finditer(text)]


def find_account(text: str, enhanced: bool) -> list[Cand]:
    """ACCOUNT: 20 digits. Enhanced: needs a label or a plausible balance-account/currency layout."""
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _ACCOUNT.finditer(text):
        digits = _only_digits(m.group())
        if not enhanced:
            out.append(Cand(m.start(), m.end(), "ACCOUNT", "pdn"))
            continue
        labeled = label_end("account", text, m.start()) >= 0
        plausible = digits[:2] in _ACCOUNT_PREFIXES and digits[5:8] in _CURRENCIES
        if labeled or plausible:
            out.append(Cand(m.start(), m.end(), "ACCOUNT", "pdn", {"checksum": None, "labeled": labeled}))
    return out


def find_card(text: str, enhanced: bool) -> list[Cand]:
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _CARD.finditer(text):
        c = _gate(text, m.start(), m.end(), "CARD", "card", cs.luhn_valid(_only_digits(m.group())), enhanced)
        if c:
            out.append(c)
    return out


def find_ogrn(text: str, enhanced: bool) -> list[Cand]:
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _OGRN.finditer(text):
        c = _gate(text, m.start(), m.end(), "OGRN", "ogrn", cs.ogrn_valid(m.group()), enhanced)
        if c:
            out.append(c)
    return out


def find_ogrnip(text: str, enhanced: bool) -> list[Cand]:
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _OGRNIP.finditer(text):
        c = _gate(text, m.start(), m.end(), "OGRNIP", "ogrnip", cs.ogrnip_valid(m.group()), enhanced)
        if c:
            out.append(c)
    return out


def find_passport(text: str, enhanced: bool) -> list[Cand]:
    """PASSPORT. Baseline: any of the three layouts. Enhanced: spaced layouts always; a solid
    10-digit number only when a passport label is closer than an INN label (otherwise it is INN
    material, see ``find_inn``)."""
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _PASSPORT.finditer(text):
        raw = m.group()
        if enhanced and raw.isdigit():
            pl = label_end("passport", text, m.start())
            if pl < 0 or pl < label_end("inn", text, m.start()):
                continue
            out.append(Cand(m.start(), m.end(), "PASSPORT", "pdn", {"checksum": None, "labeled": True}))
            continue
        out.append(Cand(m.start(), m.end(), "PASSPORT", "pdn",
                        {"checksum": None, "labeled": label_end("passport", text, m.start()) >= 0} if enhanced else None))
    return out


def find_inn(text: str, enhanced: bool) -> list[Cand]:
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _INN.finditer(text):
        raw = m.group()
        if not enhanced:
            out.append(Cand(m.start(), m.end(), "INN", "pdn"))
            continue
        valid = cs.inn10_valid(raw) if len(raw) == 10 else cs.inn12_valid(raw)
        il = label_end("inn", text, m.start())
        if len(raw) == 10 and label_end("passport", text, m.start()) > il:
            continue  # passport label is closer: this is a passport
        if valid or il >= 0:
            out.append(Cand(m.start(), m.end(), "INN", "checksum" if valid else "pdn",
                            {"checksum": valid, "labeled": il >= 0}))
    return out


def find_kpp(text: str, enhanced: bool) -> list[Cand]:
    """KPP (no checksum). Enhanced: only after a КПП/KPP label or right after an INN and ``/``."""
    if not _HAS_DIGIT(text):
        return []
    out = []
    for m in _KPP.finditer(text):
        if not enhanced:
            out.append(Cand(m.start(), m.end(), "KPP", "pdn"))
            continue
        labeled = label_end("kpp", text, m.start()) >= 0
        after_inn = False
        if m.start() > 0 and text[m.start() - 1] == "/":
            after_inn = _INN_BEFORE_SLASH.search(text, max(0, m.start() - 13), m.start()) is not None
        if labeled or after_inn:
            out.append(Cand(m.start(), m.end(), "KPP", "pdn",
                            {"checksum": None, "labeled": labeled, "after_inn": after_inn}))
    return out
