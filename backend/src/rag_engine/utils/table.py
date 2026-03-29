"""Table linearization utilities for markdown tables.

Converts markdown tables to natural language for better embedding quality.
Shared by both the embedder (strip_markdown_for_embedding) and eval metrics
(_strip_markdown).
"""

from __future__ import annotations

import re


def _clean_cell(cell: str) -> str:
    """Clean a markdown table cell value.

    Removes <br> tags, bold/italic markers, and normalizes whitespace.
    Joins <br>-split fragments: |**$**<br>**1,560**| → $1,560
    """
    # Remove <br> tags (join fragments without space)
    cell = re.sub(r"<br\s*/?>", " ", cell)
    # Remove bold/italic markers
    cell = re.sub(r"\*{1,3}", "", cell)
    # Remove other HTML tags
    cell = re.sub(r"<[^>]+>", " ", cell)
    # Collapse whitespace
    return " ".join(cell.split()).strip()


def _is_separator_row(line: str) -> bool:
    """Check if a line is a markdown table separator (|---|---|)."""
    stripped = line.strip().strip("|")
    return bool(stripped) and all(
        c in "-: " for c in stripped.replace("|", "")
    )


def linearize_table(table_block: str) -> str:
    """Convert a markdown table block to linearized natural language.

    Example:
        | Item | Amount | Year |
        |---|---|---|
        | Revenue | $100M | 2022 |

    Becomes: "Item: Revenue, Amount: $100M, Year: 2022"
    """
    lines = [l.strip() for l in table_block.strip().split("\n") if l.strip()]
    if not lines:
        return table_block

    # Parse rows: split by |, strip each cell
    rows: list[list[str]] = []
    separator_idx: int | None = None

    for i, line in enumerate(lines):
        if _is_separator_row(line):
            separator_idx = i
            continue
        cells = [_clean_cell(c) for c in line.split("|")]
        # Remove empty first/last from leading/trailing |
        if cells and not cells[0]:
            cells = cells[1:]
        if cells and not cells[-1]:
            cells = cells[:-1]
        if any(c for c in cells):  # skip all-empty rows
            rows.append(cells)

    if not rows:
        return table_block

    # First row is headers (if separator was found after it)
    if separator_idx is not None and separator_idx <= 1 and len(rows) >= 2:
        headers = rows[0]
        data_rows = rows[1:]
    else:
        # No clear header/separator pattern — just linearize as-is
        return " ".join(
            ", ".join(c for c in row if c) for row in rows
        )

    # Linearize: pair headers with data values
    linearized_rows: list[str] = []
    for row in data_rows:
        pairs: list[str] = []
        for j, val in enumerate(row):
            if not val:
                continue
            if j < len(headers) and headers[j]:
                pairs.append(f"{headers[j]}: {val}")
            else:
                pairs.append(val)
        if pairs:
            linearized_rows.append(", ".join(pairs))

    return ". ".join(linearized_rows) if linearized_rows else table_block


def linearize_tables_in_text(text: str) -> str:
    """Find markdown table blocks in text and replace with linearized form.

    A table block is a contiguous run of lines where each non-empty line
    starts and ends with |.
    """
    lines = text.split("\n")
    result_parts: list[str] = []
    table_lines: list[str] = []
    in_table = False

    def flush_table() -> None:
        if table_lines:
            table_block = "\n".join(table_lines)
            result_parts.append(linearize_table(table_block))
            table_lines.clear()

    for line in lines:
        stripped = line.strip()
        is_table_line = (
            bool(stripped)
            and stripped.startswith("|")
            and stripped.endswith("|")
        )

        if is_table_line:
            in_table = True
            table_lines.append(line)
        elif in_table and not stripped:
            # Empty line while in table — could be between table rows
            # Flush the table and add the blank line
            flush_table()
            in_table = False
            result_parts.append(line)
        else:
            if in_table:
                flush_table()
                in_table = False
            result_parts.append(line)

    flush_table()
    return "\n".join(result_parts)
