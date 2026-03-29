"""Tests for table linearization utilities."""

from rag_engine.utils.table import (
    _clean_cell,
    linearize_table,
    linearize_tables_in_text,
)


# --- _clean_cell tests ---


def test_clean_cell_br_and_bold():
    assert _clean_cell("**$**<br>**1,560**") == "$ 1,560"


def test_clean_cell_plain():
    assert _clean_cell("Revenue") == "Revenue"


def test_clean_cell_empty():
    assert _clean_cell("") == ""


def test_clean_cell_bold_only():
    assert _clean_cell("**Total**") == "Total"


def test_clean_cell_br_year():
    """Year split across <br> should rejoin."""
    assert _clean_cell("**202**<br>**2**") == "202 2"


# --- linearize_table tests ---


def test_linearize_table_basic():
    table = "| Item | Amount |\n|---|---|\n| Revenue | $100M |"
    result = linearize_table(table)
    assert "Item: Revenue" in result
    assert "Amount: $100M" in result


def test_linearize_table_multiple_rows():
    table = (
        "| Item | 2022 | 2021 |\n"
        "|---|---|---|\n"
        "| Revenue | $100M | $90M |\n"
        "| Cost | $50M | $45M |"
    )
    result = linearize_table(table)
    assert "Item: Revenue" in result
    assert "2022: $100M" in result
    assert "Item: Cost" in result
    assert "2021: $45M" in result


def test_linearize_table_cleans_br_and_bold():
    table = (
        "| **Item** | **Amount** |\n"
        "|---|---|\n"
        "|**$**<br>**1,560**|**Net**<br>**Sales**|"
    )
    result = linearize_table(table)
    assert "1,560" in result
    assert "<br>" not in result
    assert "**" not in result


def test_linearize_table_empty_cells_skipped():
    table = "| Item | Amount | |\n|---|---|---|\n| Revenue | $100M | |"
    result = linearize_table(table)
    assert "Item: Revenue" in result
    assert "Amount: $100M" in result


def test_linearize_table_no_separator():
    """Table without separator row should still produce output."""
    table = "| Revenue | $100M |\n| Cost | $50M |"
    result = linearize_table(table)
    assert "Revenue" in result
    assert "$100M" in result


# --- linearize_tables_in_text tests ---


def test_linearize_tables_in_text_mixed():
    text = (
        "# Summary\n\n"
        "Revenue grew significantly.\n\n"
        "| Item | Amount |\n|---|---|\n| Revenue | $100M |\n\n"
        "The company performed well."
    )
    result = linearize_tables_in_text(text)
    assert "# Summary" in result
    assert "Revenue grew significantly." in result
    assert "Item: Revenue" in result
    assert "Amount: $100M" in result
    assert "The company performed well." in result
    # Table pipes should be gone
    assert "|---|" not in result


def test_linearize_tables_in_text_no_tables():
    text = "Just plain text without any tables."
    assert linearize_tables_in_text(text) == text


def test_linearize_tables_in_text_multiple_tables():
    text = (
        "| A | B |\n|---|---|\n| 1 | 2 |\n\n"
        "Some text\n\n"
        "| X | Y |\n|---|---|\n| 3 | 4 |"
    )
    result = linearize_tables_in_text(text)
    assert "A: 1" in result
    assert "X: 3" in result
    assert "Some text" in result
