"""Read a filing's type, fiscal year and period end date from its first pages."""

from __future__ import annotations

import re
from datetime import date
from typing import NamedTuple

_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
_DATE = rf"({'|'.join(_MONTHS)})\s+(\d{{1,2}})\s*,?\s*(20\d\d)"
# The cover gives the SEC's ZIP code just before the form. Other text can mention forms too.
_FORM = re.compile(r"\b20549\b.{0,80}?\bform\s*(10|8|20|40|6)\s*[-–]?\s*([kqf])\b", re.I)
# Allows quotes and brackets before "ended", as in: fifty-two-week period ("fiscal year") ended
_PERIOD = re.compile(
    rf"\b(?:year|period|quarter|weeks|months)[\s\"'“”’)]{{1,6}}ended:?\s+{_DATE}", re.I
)
_REPORT_DATE = re.compile(rf"\bdate\s+of\s+report\b.{{0,60}}?{_DATE}", re.I)
_QUARTER = r"(?:first|second|third|fourth)[\s-]+quarter"
_EARNINGS = re.compile(
    rf"\b(20\d\d)\s+{_QUARTER}|\b{_QUARTER}\s+(?:fiscal\s+)?(20\d\d)|\bfiscal\s+(20\d\d)\s+results",
    re.I,
)
_PAGES = 3


class Filing(NamedTuple):
    """What a document is. Any field can be empty when the text doesn't say."""

    filing_type: str  # "10-K", "10-Q", "8-K", ..., "earnings", or ""
    fiscal_year: int | None
    # The day the reported period ended; for an 8-K, the date of the event.
    period_end: date | None = None


def _to_date(match: re.Match[str]) -> date | None:
    try:
        return date(int(match[3]), _MONTHS.index(match[1].lower()) + 1, int(match[2]))
    except ValueError:  # e.g. "February 30"
        return None


def detect_filing(pages: list[str]) -> Filing:
    """Read the filing type, fiscal year and period end date from the first pages.

    The year is the one the reporting period ends in (for an 8-K, the report
    date; for an earnings release, the year in its headline). Companies number
    fiscal years differently: Ulta calls the year ended January 28, 2023 "fiscal
    2022". The period end date is unambiguous, so use it when the year isn't.
    """
    text = re.sub(r"[*#_|\s]+", " ", " ".join(pages[:_PAGES]))

    form = _FORM.search(text)
    filing_type = f"{form[1]}-{form[2]}".upper() if form else ""
    if not form and (earnings := _EARNINGS.search(text)):
        # A release compares the period with earlier ones: the latest date is its own.
        ends = [d for m in _PERIOD.finditer(text) if (d := _to_date(m))]
        return Filing(
            "earnings", int(next(g for g in earnings.groups() if g)), max(ends, default=None)
        )

    event = filing_type in ("8-K", "6-K")
    found = (_REPORT_DATE if event else _PERIOD).search(text)
    if not found:
        return Filing(filing_type, None)
    period_end = _to_date(found)
    year = int(found[3])
    # A 52/53-week year can end a few days into January: still the year before.
    if not event and found[1].lower() == "january" and int(found[2]) <= 7:
        year -= 1
    return Filing(filing_type, year, period_end)


def describe_filing(filing_type: str, fiscal_year: int | None, period_end: date | None) -> str:
    """One line for a list of filings an LLM chooses from."""
    when = f"{period_end:%B} {period_end.day}, {period_end.year}" if period_end else ""
    if filing_type == "earnings":
        text = f"Earnings release, headline year {fiscal_year or 'unknown'}"
        return f"{text}, period ended {when}" if when else text
    if filing_type in ("8-K", "6-K"):
        return f"{filing_type} (event report), {when or fiscal_year or 'date unknown'}"
    kind = {"10-K": " (annual report)", "10-Q": " (quarterly report)"}.get(filing_type, "")
    return f"{filing_type or 'Filing'}{kind}, period ended {when or fiscal_year or 'unknown'}"
