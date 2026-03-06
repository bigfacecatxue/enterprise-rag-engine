"""Parent-child chunking for RAG."""

import hashlib
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_engine.models.schemas import Chunk, ChunkMetadata


def create_chunks(
    texts: list[str],
    document_id: str,
    source_file: str,
    company_name: str = "",
    parent_chunk_size: int = 2048,
    child_chunk_size: int = 512,
    child_chunk_overlap: int = 50,
) -> list[Chunk]:
    """Create parent-child chunks from parsed text elements.

    Parents (~2048 chars) provide context, children (~512 chars) enable precise retrieval.
    Page numbers are tracked via character offsets in the concatenated text.
    """
    if not texts:
        return []

    # Build page boundaries from text elements
    # Each element from unstructured roughly maps to a page section
    full_text = "\n\n".join(texts)

    # Track page boundaries: approximate page = every N elements
    # For unstructured output, elements already have implicit ordering
    element_offsets: list[tuple[int, int]] = []  # (start, element_index)
    offset = 0
    for i, t in enumerate(texts):
        element_offsets.append((offset, i))
        offset += len(t) + 2  # +2 for "\n\n"

    def _page_for_offset(char_offset: int) -> int:
        """Estimate page number from character offset (1-indexed)."""
        page = 1
        for start, idx in element_offsets:
            if start <= char_offset:
                # Rough heuristic: every ~10 elements ≈ 1 page
                page = (idx // 10) + 1
            else:
                break
        return page

    # Create parent chunks
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=0,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    parent_texts = parent_splitter.split_text(full_text)

    # Create child chunks from each parent
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Chunk] = []
    parent_offset = 0

    def _deterministic_uuid(seed: str) -> str:
        """Generate a deterministic UUID from a seed string."""
        return str(uuid.UUID(hashlib.md5(seed.encode()).hexdigest()))

    for i, parent_text in enumerate(parent_texts):
        parent_uuid = _deterministic_uuid(f"{document_id}_p_{i}_{parent_text[:64]}")
        page_num = _page_for_offset(parent_offset)

        # Store parent chunk
        parent_chunk = Chunk(
            id=parent_uuid,
            text=parent_text,
            metadata=ChunkMetadata(
                document_id=document_id,
                source_file=source_file,
                company_name=company_name,
                page_number=page_num,
                chunk_type="parent",
                parent_id=None,
            ),
        )
        chunks.append(parent_chunk)

        # Split parent into children
        child_texts = child_splitter.split_text(parent_text)
        for j, child_text in enumerate(child_texts):
            child_uuid = _deterministic_uuid(f"{document_id}_c_{i}_{j}_{child_text[:64]}")
            child_chunk = Chunk(
                id=child_uuid,
                text=child_text,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    source_file=source_file,
                    company_name=company_name,
                    page_number=page_num,
                    chunk_type="child",
                    parent_id=parent_chunk.id,
                ),
            )
            chunks.append(child_chunk)

        parent_offset += len(parent_text) + 2

    return chunks
