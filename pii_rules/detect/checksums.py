"""Checksums of Russian identifiers and card numbers, plus generators of valid ones.

All validators take a string of digits (no separators) and return ``bool``.
Generators take an optional ``random.Random`` so test data are reproducible.
"""
from __future__ import annotations

import random as _random
import re

_INN10_W = (2, 4, 10, 3, 5, 9, 4, 6, 8)
_INN12_W1 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
_INN12_W2 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)


def _digits(s: str) -> list[int] | None:
    if not s.isascii() or not s.isdigit():
        return None
    return [int(c) for c in s]


def _inn_digit(d: list[int], weights: tuple[int, ...]) -> int:
    return sum(a * b for a, b in zip(d, weights)) % 11 % 10


def inn10_valid(s: str) -> bool:
    """INN of a legal entity (10 digits): (sum of d[i]*w[i] mod 11) mod 10 equals the last digit."""
    d = _digits(s)
    return d is not None and len(d) == 10 and _inn_digit(d, _INN10_W) == d[9]


def inn12_valid(s: str) -> bool:
    """INN of a person (12 digits): two check digits, 11th and 12th, each (weighted sum mod 11) mod 10."""
    d = _digits(s)
    if d is None or len(d) != 12:
        return False
    return _inn_digit(d, _INN12_W1) == d[10] and _inn_digit(d, _INN12_W2) == d[11]


def _snils_check(d: list[int]) -> int:
    total = sum(v * (9 - i) for i, v in enumerate(d[:9]))
    if total < 100:
        return total
    if total in (100, 101):
        return 0
    total %= 101
    return 0 if total == 100 else total


def snils_valid(s: str) -> bool:
    """SNILS (11 digits): sum of d[i]*(9-i) over the first 9 digits, then the mod 101 rule.

    sum < 100 -> check = sum; sum in (100, 101) -> 00; otherwise sum mod 101 (100 -> 00).
    Numbers not above 001-001-998 carry no checksum check, so they are always accepted.
    """
    d = _digits(s)
    if d is None or len(d) != 11:
        return False
    if int(s[:9]) <= 1001998:
        return True
    return _snils_check(d) == int(s[9:])


def ogrn_valid(s: str) -> bool:
    """OGRN (13 digits): (first 12 digits mod 11), last digit of the remainder equals the 13th digit."""
    d = _digits(s)
    return d is not None and len(d) == 13 and int(s[:12]) % 11 % 10 == d[12]


def ogrnip_valid(s: str) -> bool:
    """OGRNIP (15 digits): (first 14 digits mod 13), last digit of the remainder equals the 15th digit."""
    d = _digits(s)
    return d is not None and len(d) == 15 and int(s[:14]) % 13 % 10 == d[14]


def luhn_valid(s: str) -> bool:
    """Luhn check for bank cards (any length 12-19)."""
    d = _digits(s)
    if d is None or not 12 <= len(d) <= 19:
        return False
    total = 0
    for i, v in enumerate(reversed(d)):
        if i % 2:
            v *= 2
            if v > 9:
                v -= 9
        total += v
    return total % 10 == 0


def kpp_valid(s: str) -> bool:
    """KPP has no checksum: only the shape (4 digits, 2 digits/uppercase ASCII letters, 3 digits)."""
    return re.fullmatch(r"\d{4}[0-9A-Z]{2}\d{3}", s) is not None


# ---- generators of valid numbers (fictional, random) -----------------------------------------

def _rng(rng: _random.Random | None) -> _random.Random:
    return rng or _random


def _rand_digits(n: int, rng) -> str:
    return "".join(str(rng.randrange(10)) for _ in range(n))


def make_inn10(rng: _random.Random | None = None) -> str:
    """Random valid 10-digit INN."""
    r = _rng(rng)
    base = [int(c) for c in str(r.randrange(1, 10)) + _rand_digits(8, r)]
    return "".join(map(str, base)) + str(_inn_digit(base, _INN10_W))


def make_inn12(rng: _random.Random | None = None) -> str:
    """Random valid 12-digit INN."""
    r = _rng(rng)
    base = [int(c) for c in str(r.randrange(1, 10)) + _rand_digits(9, r)]
    base.append(_inn_digit(base, _INN12_W1))
    base.append(_inn_digit(base, _INN12_W2))
    return "".join(map(str, base))


def make_snils(rng: _random.Random | None = None) -> str:
    """Random valid 11-digit SNILS above 001-001-998 (so the checksum really applies)."""
    r = _rng(rng)
    while True:
        body = _rand_digits(9, r)
        if int(body) > 1001998:
            break
    return body + "%02d" % _snils_check([int(c) for c in body])


def make_ogrn(rng: _random.Random | None = None) -> str:
    """Random valid 13-digit OGRN."""
    r = _rng(rng)
    body = r.choice("15") + _rand_digits(11, r)
    return body + str(int(body) % 11 % 10)


def make_ogrnip(rng: _random.Random | None = None) -> str:
    """Random valid 15-digit OGRNIP."""
    r = _rng(rng)
    body = "3" + _rand_digits(13, r)
    return body + str(int(body) % 13 % 10)


def make_card(prefix: str = "4", length: int = 16, rng: _random.Random | None = None) -> str:
    """Random Luhn-valid card number of ``length`` digits starting with ``prefix``."""
    r = _rng(rng)
    body = prefix + _rand_digits(length - len(prefix) - 1, r)
    for check in range(10):
        if luhn_valid(body + str(check)):
            return body + str(check)
    raise AssertionError("unreachable")
