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
    assert len(result[0]) == 384


def test_embed_query_returns_flat_list(mock_embedder):
    """embed_query should return a single flat list of floats."""
    result = mock_embedder.embed_query("hello")
    assert isinstance(result, list)
    assert len(result) == 384


@patch("rag_engine.ingestion.embedder.settings")
def test_embedder_lazy_loads_dense_via_fastembed(mock_settings):
    """Models in FastEmbed's supported list should use the FastEmbed backend."""
    mock_settings.embedding_model = "BAAI/bge-small-en-v1.5"

    from rag_engine.ingestion.embedder import Embedder

    embedder = Embedder(dense_model="BAAI/bge-small-en-v1.5")
    assert embedder._dense_model is None

    fake_te_class = MagicMock()
    fake_te_class.list_supported_models.return_value = [
        {"model": "BAAI/bge-small-en-v1.5", "dim": 384},
    ]
    fake_instance = MagicMock()
    fake_instance.embed.return_value = iter([np.array([0.1] * 384)])
    fake_te_class.return_value = fake_instance

    with patch("fastembed.TextEmbedding", fake_te_class):
        embedder._load_dense()
        assert embedder._dense_model is fake_instance
        assert embedder._dense_backend == "fastembed"
        fake_te_class.assert_called_once_with(model_name="BAAI/bge-small-en-v1.5")


@patch("rag_engine.ingestion.embedder.settings")
def test_embedder_falls_back_to_sentence_transformers_for_unknown_model(
    mock_settings,
):
    """Models outside FastEmbed's supported list (e.g. finance-tuned HF
    models) should load via sentence-transformers."""
    mock_settings.embedding_model = "FinLang/finance-embeddings-investopedia"

    from rag_engine.ingestion.embedder import Embedder

    embedder = Embedder(dense_model="FinLang/finance-embeddings-investopedia")
    assert embedder._dense_model is None

    mock_st_instance = MagicMock()
    with patch(
        "sentence_transformers.SentenceTransformer", return_value=mock_st_instance,
    ) as mock_st:
        embedder._load_dense()
        assert embedder._dense_model is mock_st_instance
        assert embedder._dense_backend == "st"
        mock_st.assert_called_once_with("FinLang/finance-embeddings-investopedia")
