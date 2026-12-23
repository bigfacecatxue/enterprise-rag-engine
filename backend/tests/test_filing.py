"""Tests for reading what a filing is from its first pages."""

from datetime import date

import pytest

from rag_engine.ingestion.chunker import create_chunks
from rag_engine.ingestion.filing import describe_filing, detect_filing

SEC = "SECURITIES AND EXCHANGE COMMISSION\nWashington, D.C. 20549\n"


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        ([SEC + "**FORM 10-K**", "For the year ended **December 31, 2022**"],
         ("10-K", 2022, date(2022, 12, 31))),
        ([SEC + "Form 10-K For the fiscal year ended January 28, 2023"],
         ("10-K", 2023, date(2023, 1, 28))),
        ([SEC + "Form 10-K For the fiscal year ended January 1, 2023"],
         ("10-K", 2022, date(2023, 1, 1))),
        ([SEC + "FORM 10-Q For the quarterly period ended June 30, 2023"],
         ("10-Q", 2023, date(2023, 6, 30))),
        ([SEC + "FORM 8-K Date of Report (Date of earliest event reported): July 1, 2022"],
         ("8-K", 2022, date(2022, 7, 1))),
        (["Acme Reports First-Quarter 2023 Results. See our Form 10-Q."],
         ("earnings", 2023, None)),
        (["Acme 2023 Second-Quarter sales grew. See our filings with the Securities and "
          "Exchange Commission, including Current Reports on Form 8-K."],
         ("earnings", 2023, None)),
        (["Acme 2023 Second-Quarter reported sales growth of 6%"], ("earnings", 2023, None)),
        (["Acme Announces Fourth Quarter Fiscal 2022 Results for the fifty-two-week period "
          "(\u201cfiscal year\u201d) ended January 28, 2023 compared to the year ended "
          "January 29, 2022"], ("earnings", 2022, date(2023, 1, 28))),
        (["Acme reports fiscal 2023 results. Twelve Months Ended June 30, 2022: ... "
          "Twelve Months Ended June 30, 2023"], ("earnings", 2023, date(2023, 6, 30))),
        (["Our strategy for the year"], ("", None, None)),
        ([], ("", None, None)),
    ],
)
def test_detect_filing(pages, expected):
    assert detect_filing(pages) == expected


def test_chunks_carry_filing_type_and_year():
    page = SEC + "Form 10-K For the fiscal year ended December 31, 2022"
    meta = create_chunks([page], "d", "a.pdf")[0].metadata
    assert (meta.filing_type, meta.fiscal_year) == ("10-K", 2022)
    assert meta.period_end == date(2022, 12, 31)


@pytest.mark.parametrize(
    ("filing", "expected"),
    [
        (("10-K", 2023, date(2023, 1, 28)), "10-K (annual report), period ended January 28, 2023"),
        (("10-Q", 2022, None), "10-Q (quarterly report), period ended 2022"),
        (("8-K", 2022, date(2022, 7, 1)), "8-K (event report), July 1, 2022"),
        (("earnings", 2022, date(2023, 1, 28)),
         "Earnings release, headline year 2022, period ended January 28, 2023"),
        (("earnings", 2023, None), "Earnings release, headline year 2023"),
        (("", None, None), "Filing, period ended unknown"),
    ],
)
def test_describe_filing(filing, expected):
    assert describe_filing(*filing) == expected
