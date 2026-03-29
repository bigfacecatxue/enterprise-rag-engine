from unittest.mock import MagicMock, patch

import numpy as np

from rag_engine.ingestion.embedder import strip_markdown_for_embedding


# --- strip_markdown_for_embedding tests ---


def test_strip_markdown_for_embedding_table():
    md = "| Revenue | 2022 |\n|---|---|\n| Total | 100 |"
    result = strip_markdown_for_embedding(md)
    assert "|" not in result
    assert "---" not in result
    assert "Revenue" in result
    assert "100" in result


def test_strip_markdown_for_embedding_mixed_content():
    md = "# Summary\n\n**Revenue** grew to $1B.\n\n| Year | Amount |\n|---|---|\n| 2024 | $1B |"
    result = strip_markdown_for_embedding(md)
    assert "Summary" in result
    assert "Revenue" in result
    assert "$1B" in result
    assert "|" not in result
    assert "#" not in result
    assert "**" not in result


def test_strip_markdown_for_embedding_plain_text():
    text = "Revenue was $1 billion in fiscal year 2024."
    assert strip_markdown_for_embedding(text) == text


def test_strip_markdown_for_embedding_linearizes_table():
    md = "| Item | Amount |\n|---|---|\n| Revenue | $100M |"
    result = strip_markdown_for_embedding(md)
    assert "Item: Revenue" in result
    assert "Amount: $100M" in result
    assert "|" not in result


def test_strip_markdown_for_embedding_cleans_br_in_table():
    md = "| **Item** | **Amount** |\n|---|---|\n|**Net**<br>**Sales**|**$**<br>**1,560**|"
    result = strip_markdown_for_embedding(md)
    assert "1,560" in result
    assert "<br>" not in result
    assert "**" not in result


# --- Embedder tests ---


def test_embed_texts_returns_list_of_lists(mock_embedder):
    """embed_texts should return a list of float lists."""
    result = mock_embedder.embed_texts(["hello"])
    assert isinstance(result, list)
    assert isinstance(result[0], list)
    assert len(result[0]) == 1024


def test_embed_sparse_returns_indices_and_values(mock_embedder):
    """embed_sparse should return dicts with indices and values."""
    result = mock_embedder.embed_sparse(["hello"])
    assert isinstance(result, list)
    assert "indices" in result[0]
    assert "values" in result[0]


def test_embed_query_returns_flat_list(mock_embedder):
    """embed_query should return a single flat list of floats."""
    result = mock_embedder.embed_query("hello")
    assert isinstance(result, list)
    assert len(result) == 1024


def test_embed_query_sparse_returns_dict(mock_embedder):
    """embed_query_sparse should return a dict with indices and values."""
    result = mock_embedder.embed_query_sparse("hello")
    assert isinstance(result, dict)
    assert "indices" in result
    assert "values" in result


@patch("rag_engine.ingestion.embedder.settings")
def test_embedder_lazy_loads_dense(mock_settings):
    """Dense model should not be loaded until first use."""
    mock_settings.embedding_model = "test-model"
    mock_settings.sparse_model = "test-sparse"

    from rag_engine.ingestion.embedder import Embedder

    embedder = Embedder(dense_model="test-model", sparse_model="test-sparse")
    assert embedder._dense_model is None  # Not loaded yet

    mock_instance = MagicMock()
    mock_instance.embed.return_value = iter([np.array([0.1] * 1024)])

    with patch("fastembed.TextEmbedding", return_value=mock_instance) as mock_te:
        embedder._load_dense()
        assert embedder._dense_model is not None
        mock_te.assert_called_once_with(model_name="test-model")


@patch("rag_engine.ingestion.embedder.settings")
def test_embedder_lazy_loads_sparse(mock_settings):
    """Sparse model should not be loaded until first use."""
    mock_settings.embedding_model = "test-model"
    mock_settings.sparse_model = "test-sparse"

    from rag_engine.ingestion.embedder import Embedder

    embedder = Embedder(dense_model="test-model", sparse_model="test-sparse")
    assert embedder._sparse_model is None

    mock_instance = MagicMock()

    with patch("fastembed.SparseTextEmbedding", return_value=mock_instance) as mock_ste:
        embedder._load_sparse()
        assert embedder._sparse_model is not None
        mock_ste.assert_called_once_with(model_name="test-sparse")
