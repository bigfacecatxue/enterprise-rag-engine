"""Read a filing's type and fiscal year from its first pages."""

from __future__ import annotations

import re

_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
_DATE = rf"({'|'.join(_MONTHS)})\s+(\d{{1,2}})\s*,?\s*(20\d\d)"
# The cover gives the SEC's ZIP code just before the form. Other text can mention forms too.
_FORM = re.compile(r"\b20549\b.{0,80}?\bform\s*(10|8|20|40|6)\s*[-–]?\s*([kqf])\b", re.I)
_PERIOD = re.compile(rf"\b(?:year|period|quarter|weeks|months)\s+ended:?\s+{_DATE}", re.I)
_REPORT_DATE = re.compile(rf"\bdate\s+of\s+report\b.{{0,60}}?{_DATE}", re.I)
_QUARTER = r"(?:first|second|third|fourth)[\s-]+quarter"
_EARNINGS = re.compile(
    rf"\b(20\d\d)\s+{_QUARTER}|\b{_QUARTER}\s+(?:fiscal\s+)?(20\d\d)|\bfiscal\s+(20\d\d)\s+results",
    re.I,
)
_PAGES = 3


def detect_filing(pages: list[str]) -> tuple[str, int | None]:
    """Return (filing type, fiscal year).

    The type is "10-K", "10-Q", "8-K", ..., "earnings", or "" if unknown. The year
    is the one the reporting period ends in (for an 8-K, the report date; for an
    earnings release, the year in its headline), or None if the text doesn't say.
    Some companies number their fiscal years differently.
    """
    text = re.sub(r"[*#_|\s]+", " ", " ".join(pages[:_PAGES]))

    form = _FORM.search(text)
    filing_type = f"{form[1]}-{form[2]}".upper() if form else ""
    if not form and (earnings := _EARNINGS.search(text)):
        return "earnings", int(next(g for g in earnings.groups() if g))

    event = filing_type in ("8-K", "6-K")
    date = (_REPORT_DATE if event else _PERIOD).search(text)
    if not date:
        return filing_type, None
    month, day, year = date[1].lower(), int(date[2]), int(date[3])
    # A 52/53-week year can end a few days into January: still the year before.
    if not event and month == "january" and day <= 7:
        year -= 1
    return filing_type, year
