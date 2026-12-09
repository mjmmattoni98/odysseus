"""Figures in a research report that its sources do not state.

A model writing a report can invent a statistic or misremember one. Every
amount the report prints has to appear in the research evidence (rounded as
written: "12%" for a source's 12.4%), or follow by simple arithmetic from
amounts that do: a sum, difference, product, ratio or percentage of two of
them, which the report may compute itself. Anything else is flagged so the
reader can check it before relying on it. A diagnostic only: the report is
never changed.
"""

from __future__ import annotations

import bisect
import re
from decimal import Decimal, InvalidOperation
from typing import Dict, Iterable, List

_NUMBER = re.compile(r"(?<!\w)[+\-−]?\d+(?:[.,]\d+)*(?!\w)")

# Text that holds numbers which are not facts: code, links, citation
# markers, numbered list items and headings, and numeric dates.
_NOT_FIGURES = [
    re.compile(r"```[\s\S]*?```|`[^`\n]*`"),
    re.compile(r"\]\([^)\s]*\)|https?://\S+|www\.\S+"),
    re.compile(r"\[\^?\d+(?:\s*[,–-]\s*\d+)*\]"),
    re.compile(r"(?m)^\s*(?:[-*+]\s+)?\d+[.)](?=\s)"),
    re.compile(r"(?m)^(\s*#+\s*)\d+(?:\.\d+)*\.?(?=\s)"),
    re.compile(r"(?<![\w/.-])\d{4}-\d{1,2}-\d{1,2}(?![\w/.-])"),
    re.compile(r"(?<![\w/.-])\d{1,2}[/.]\d{1,2}[/.]\d{2,4}(?![\w/.-])"),
]

# Small whole numbers count the report's own items ("3 options", "top 5").
_SMALL_COUNT = 10
# Most established amounts tried as operands, and the largest percentage
# accepted: a percentage of thousands is a large amount in disguise.
_MAX_OPERANDS = 150
_MAX_PERCENT = 1000
_MAX_WARNINGS = 30


def parse_number(token: str) -> Decimal:
    """The value of a number as printed, in either locale's notation.

    "1.234,56" and "1,234.56" are both 1234.56; a single separator followed
    by exactly three digits groups thousands ("1.000", "1,000"), unless the
    number starts with "0" ("0,125"). Raises ValueError for anything that is
    not one number, such as a version string or an address.
    """
    token = token.replace("−", "-").removeprefix("+")
    if not re.fullmatch(r"-?\d[\d.,]*", token):
        raise ValueError("Not a numeric token")
    if "," in token and "." in token:
        decimal = "," if token.rfind(",") > token.rfind(".") else "."
        token = token.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in token:
        if token.lstrip("-").startswith("0,") or len(token.rsplit(",", 1)[1]) != 3:
            token = token.replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "." in token and len(token.rsplit(".", 1)[1]) == 3 and not token.lstrip("-").startswith("0."):
        token = token.replace(".", "")
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise ValueError("Ambiguous number") from exc
    if not value.is_finite():
        raise ValueError("Nonfinite number")
    return abs(value)


def _without_non_figures(text: str) -> str:
    for pattern in _NOT_FIGURES:
        text = pattern.sub(lambda m: m.group(1) if m.lastindex else " ", text)
    return text


def _numbers(text: str):
    """Each figure of ``text`` as (value, as written, where)."""
    for match in _NUMBER.finditer(text):
        try:
            yield parse_number(match.group()), match.group(), match.span()
        except ValueError:
            continue


def _tolerance(value: Decimal) -> float:
    """Half a unit of the last digit written: "8.3" stands for 8.25 to 8.35."""
    return 0.5 * 10.0 ** min(value.as_tuple().exponent, 0) + 1e-9 * float(value)


def _near(value: Decimal, sorted_values: List[float]) -> bool:
    target, tolerance = float(value), _tolerance(value)
    index = bisect.bisect_left(sorted_values, target - tolerance)
    return index < len(sorted_values) and sorted_values[index] <= target + tolerance


def _results(operands: Iterable[Decimal]) -> List[float]:
    """Sums, differences, products, ratios and percentages of two operands."""
    values = sorted((float(v) for v in operands), reverse=True)[:_MAX_OPERANDS]
    results: List[float] = []
    for a in values:
        for b in values:
            results += (a + b, abs(a - b), a * b)
            if b:
                results.append(a / b)
                results += [p for p in (a / b * 100, abs(a - b) / b * 100) if p <= _MAX_PERCENT]
    results.sort()
    return results


def unsupported_figures(report: str, evidence: str) -> List[Dict[str, str]]:
    """The report's figures that the evidence neither states nor implies.

    Each is ``{"figure": as written, "context": the words around it}``, once
    per value, in report order.
    """
    text = _without_non_figures(str(report or ""))
    known = sorted(float(value) for value, _, _ in _numbers(_without_non_figures(str(evidence or ""))))
    # Each figure keyed by value and written precision: "12" and "12.0" are
    # the same value, but evidence of 12.4 supports only the first.
    figures = []
    for value, raw, (start, end) in _numbers(text):
        key = (value, value.as_tuple().exponent)
        after = text[end:end + 2].lstrip()
        count = value == value.to_integral_value() and value <= _SMALL_COUNT and not after.startswith("%")
        figures.append((key, raw, start, end, count))

    established = {key for key, _, _, _, _ in figures if _near(key[0], known)}
    # A small count is an operand when the evidence has it, never a warning;
    # the same number written as "7%" elsewhere is still checked
    pending = {key for key, _, _, _, count in figures if not count} - established
    # Arithmetic on established figures, up to three steps (line costs, then
    # their total, then a share of it)
    for _ in range(3):
        if not pending or not established:
            break
        results = _results(value for value, _ in established)
        derived = {key for key in pending if _near(key[0], results)}
        if not derived:
            break
        established |= derived
        pending -= derived

    warnings, seen = [], set()
    for key, raw, start, end, count in figures:
        if count or key not in pending or key in seen:
            continue
        seen.add(key)
        context = " ".join(text[max(0, start - 60):end + 60].split())
        warnings.append({"figure": raw, "context": context})
        if len(warnings) >= _MAX_WARNINGS:
            break
    return warnings
