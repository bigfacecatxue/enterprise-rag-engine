"""Tests for reading filing type and fiscal year from a document's first pages."""

import pytest

from rag_engine.ingestion.chunker import create_chunks
from rag_engine.ingestion.filing import detect_filing

SEC = "SECURITIES AND EXCHANGE COMMISSION\nWashington, D.C. 20549\n"


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        ([SEC + "**FORM 10-K**", "For the year ended **December 31, 2022**"], ("10-K", 2022)),
        ([SEC + "Form 10-K For the fiscal year ended January 28, 2023"], ("10-K", 2023)),
        ([SEC + "Form 10-K For the fiscal year ended January 1, 2023"], ("10-K", 2022)),
        ([SEC + "FORM 10-Q For the quarterly period ended June 30, 2023"], ("10-Q", 2023)),
        ([SEC + "FORM 8-K Date of Report (Date of earliest event reported): July 1, 2022"],
         ("8-K", 2022)),
        (["Acme Reports First-Quarter 2023 Results. See our Form 10-Q."], ("earnings", 2023)),
        (["Acme 2023 Second-Quarter sales grew. See our filings with the Securities and "
          "Exchange Commission, including Current Reports on Form 8-K."], ("earnings", 2023)),
        (["Acme 2023 Second-Quarter reported sales growth of 6%"], ("earnings", 2023)),
        (["Our strategy for the year"], ("", None)),
        ([], ("", None)),
    ],
)
def test_detect_filing(pages, expected):
    assert detect_filing(pages) == expected


def test_chunks_carry_filing_type_and_year():
    page = SEC + "Form 10-K For the fiscal year ended December 31, 2022"
    meta = create_chunks([page], "d", "a.pdf")[0].metadata
    assert (meta.filing_type, meta.fiscal_year) == ("10-K", 2022)
