"""Citations must show every page an expanded source covers."""

import pytest

from rag_engine.llm.generator import format_context
from rag_engine.models.schemas import ChunkMetadata, SearchResult


@pytest.mark.parametrize(
    ("pages", "label"), [([], "Page: 59"), ([59], "Page: 59"), ([58, 59, 60], "Page: 58-60")]
)
def test_context_header_shows_page_span(pages, label):
    meta = ChunkMetadata(
        document_id="d", source_file="f.pdf", page_number=59, page_numbers=pages
    )
    context = format_context([SearchResult(chunk_id="c", text="t", score=1.0, metadata=meta)])
    assert f"{label})" in context
