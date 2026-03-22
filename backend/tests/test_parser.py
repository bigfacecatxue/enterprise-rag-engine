from unittest.mock import MagicMock, patch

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


def test_parse_pdf_returns_texts():
    """parse_pdf should return page texts from pdfplumber."""
    from rag_engine.ingestion.parser import parse_pdf

    mock_page1 = MagicMock()
    mock_page1.extract_text.return_value = "First paragraph."
    mock_page2 = MagicMock()
    mock_page2.extract_text.return_value = "Second paragraph."

    mock_pdf = MagicMock()
    mock_pdf.pages = [mock_page1, mock_page2]
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)

    with patch("pdfplumber.open", return_value=mock_pdf):
        result = parse_pdf("/fake/path.pdf")

    assert len(result) == 2
    assert result[0] == "First paragraph."
    assert result[1] == "Second paragraph."


def test_parse_pdf_filters_empty():
    """parse_pdf should skip pages with only whitespace."""
    from rag_engine.ingestion.parser import parse_pdf

    mock_page1 = MagicMock()
    mock_page1.extract_text.return_value = "   "
    mock_page2 = MagicMock()
    mock_page2.extract_text.return_value = None

    mock_pdf = MagicMock()
    mock_pdf.pages = [mock_page1, mock_page2]
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)

    with patch("pdfplumber.open", return_value=mock_pdf):
        result = parse_pdf("/fake/path.pdf")

    assert result == []
