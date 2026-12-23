from unittest.mock import patch

from rag_engine.ingestion.parser import generate_document_id


def test_generate_document_id_deterministic():
    """Same inputs should produce the same ID."""
    id1 = generate_document_id("/path/to/file.pdf", "TestCorp")
    id2 = generate_document_id("/path/to/file.pdf", "TestCorp")
    assert id1 == id2


def test_generate_document_id_different_inputs():
    """Different inputs should produce different IDs."""
    id1 = generate_document_id("/path/to/file1.pdf", "TestCorp")
    id2 = generate_document_id("/path/to/file2.pdf", "TestCorp")
    assert id1 != id2


def test_generate_document_id_uses_filename_only():
    """Different directories but same filename+company should produce same ID."""
    id1 = generate_document_id("/dir1/file.pdf", "TestCorp")
    id2 = generate_document_id("/dir2/file.pdf", "TestCorp")
    assert id1 == id2


@patch("pymupdf4llm.to_markdown")
def test_parse_pdf_returns_texts(mock_to_md):
    """parse_pdf should return page texts from pymupdf4llm."""
    from rag_engine.ingestion.parser import parse_pdf

    mock_to_md.return_value = [
        {"text": "# Page 1\n\nFirst paragraph."},
        {"text": "# Page 2\n\nSecond paragraph."},
    ]
    result = parse_pdf("/fake/path.pdf")

    assert len(result) == 2
    assert "First paragraph." in result[0]
    assert "Second paragraph." in result[1]
    mock_to_md.assert_called_once_with("/fake/path.pdf", page_chunks=True)


@patch("pymupdf4llm.to_markdown")
def test_parse_pdf_without_any_text(mock_to_md):
    """A PDF with no text at all yields no pages."""
    from rag_engine.ingestion.parser import parse_pdf

    mock_to_md.return_value = [
        {"text": "   "},
        {"text": ""},
    ]
    result = parse_pdf("/fake/path.pdf")

    assert result == []


@patch("pymupdf4llm.to_markdown")
def test_parse_pdf_keeps_blank_pages_in_position(mock_to_md):
    """Dropping a blank page would shift every later citation."""
    from rag_engine.ingestion.parser import parse_pdf

    mock_to_md.return_value = [{"text": "one"}, {"text": ""}, {"text": "three"}]
    assert parse_pdf("/fake/path.pdf") == ["one", "", "three"]
