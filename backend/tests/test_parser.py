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
    """parse_pdf should return page texts from pdfminer."""
    mock_text_elem = MagicMock()
    mock_text_elem.get_text.return_value = "First paragraph."

    mock_page = MagicMock()
    mock_page.__iter__ = MagicMock(return_value=iter([mock_text_elem]))

    with patch("pdfminer.high_level.extract_pages", return_value=[mock_page]):
        from pdfminer.layout import LTTextContainer

        # Make isinstance check pass
        mock_text_elem.__class__ = LTTextContainer
        from rag_engine.ingestion.parser import parse_pdf

        result = parse_pdf("/fake/path.pdf")

    assert len(result) == 1
    assert "First paragraph." in result[0]


def test_parse_pdf_filters_empty():
    """parse_pdf should skip pages with only whitespace."""
    mock_text_elem = MagicMock()
    mock_text_elem.get_text.return_value = "   "

    mock_page = MagicMock()
    mock_page.__iter__ = MagicMock(return_value=iter([mock_text_elem]))

    with patch("pdfminer.high_level.extract_pages", return_value=[mock_page]):
        from pdfminer.layout import LTTextContainer

        mock_text_elem.__class__ = LTTextContainer
        from rag_engine.ingestion.parser import parse_pdf

        result = parse_pdf("/fake/path.pdf")

    assert result == []
