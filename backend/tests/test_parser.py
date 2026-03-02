import sys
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
    """parse_pdf should return text strings from elements."""
    mock_el1 = MagicMock()
    mock_el1.__str__ = lambda self: "First paragraph."
    mock_el2 = MagicMock()
    mock_el2.__str__ = lambda self: "Second paragraph."

    mock_module = MagicMock()
    mock_module.partition_pdf.return_value = [mock_el1, mock_el2]

    with patch.dict(sys.modules, {"unstructured.partition.pdf": mock_module}):
        from rag_engine.ingestion.parser import parse_pdf

        result = parse_pdf("/fake/path.pdf")

    assert result == ["First paragraph.", "Second paragraph."]
    mock_module.partition_pdf.assert_called_once_with(
        filename="/fake/path.pdf", strategy="hi_res"
    )


def test_parse_pdf_filters_empty():
    """parse_pdf should skip empty elements."""
    mock_el1 = MagicMock()
    mock_el1.__str__ = lambda self: "Content."
    mock_el2 = MagicMock()
    mock_el2.__str__ = lambda self: "   "

    mock_module = MagicMock()
    mock_module.partition_pdf.return_value = [mock_el1, mock_el2]

    with patch.dict(sys.modules, {"unstructured.partition.pdf": mock_module}):
        from rag_engine.ingestion.parser import parse_pdf

        result = parse_pdf("/fake/path.pdf")

    assert result == ["Content."]
