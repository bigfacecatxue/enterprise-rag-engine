from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Where chunks are stored and searched. turbopuffer is a cloud service: the
    # text of your documents and questions leaves this machine.
    vector_store: Literal["qdrant", "turbopuffer"] = "qdrant"
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    turbopuffer_api_key: str = ""
    turbopuffer_region: str = "aws-ca-central-1"
    log_level: str = "info"

    # Embedding models. Embedder auto-detects backend: the Voyage API for
    # "voyage-*" models (filing text leaves this machine), FastEmbed for models
    # in its supported list (e.g. BAAI/bge-*), sentence-transformers for
    # HuggingFace finetunes (e.g. finance-tuned models if/when needed).
    embedding_model: str = "voyage-4-large"
    sparse_model: str = "Qdrant/bm25"
    # "rerank-*" models use the Voyage API; others run here as cross-encoders.
    # Don't pair BAAI/bge-reranker-v2-m3 with Voyage embeddings: on FinanceBench
    # it makes their ranking worse.
    rerank_enabled: bool = True
    rerank_model: str = "rerank-3"

    # Voyage AI: the first 200M tokens per model are free. The client stops
    # before passing this budget; the gap is a safety margin.
    voyage_api_key: str = ""
    voyage_token_budget: int = 190_000_000
    voyage_usage_file: str = ".voyage_usage.json"

    # Chunking
    chunk_size: int = 2000
    chunk_overlap: int = 200
    parent_chunk_size: int = 8000

    # Ingestion
    ingestion_batch_size: int = Field(32, gt=0)

    # Parse cache
    parse_cache_dir: str = ".parse_cache"
    parse_cache_enabled: bool = True

    # Contextual embeddings
    contextual_embedding_enabled: bool = False
    contextual_model: str = "claude-sonnet-4-6"
    contextual_max_tokens: int = 200
    contextual_threads: int = 5
    context_cache_dir: str = ".context_cache"

    # Query expansion
    query_expansion_enabled: bool = True
    query_expansion_model: str = "claude-haiku-4-5"
    query_expansion_max_tokens: int = 256

    # Filing selection: when a question names a company, Claude reads it and the
    # company's filing list and picks where to look. Part of the results comes
    # from the picked filings, the rest from all of them, so a wrong pick can't
    # hide the answer. On FinanceBench this found more evidence in the right
    # filing (129 to 135 of 150 in the top 5) and broke none.
    filing_selection_enabled: bool = True
    filing_selection_model: str = "claude-haiku-5-5"
    filing_selection_max_tokens: int = 2048
    filing_selection_share: float = Field(0.6, ge=0, le=1)

    # Retrieval
    collection_name: str = "documents"
    retrieval_top_k: int = 50
    rerank_top_n: int = 5  # sources sent to the LLM, with or without reranking
    # For local rerankers. 1 is fastest and lightest on a CPU (no padding); use
    # about 32 on a GPU.
    rerank_batch_size: int = Field(1, ge=1)
    # How much the dense ranking counts against keyword search when the two
    # are fused (1.0 = equally).
    rrf_dense_weight: float = Field(1.0, gt=0)
    # Neighbour expansion radius: each reranked child is expanded to
    # [seq-R, seq+R] children within the same document. R=0 disables.
    # R=2 (5-child windows) wins pass@5/@10 vs the old fixed-bucket parents
    # on FinanceBench; see backend/eval/PARENT_CHILD_RESEARCH.md.
    expand_radius: int = 2

    # LLM (answer generation)
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-4-6"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.0

    # Evaluation
    # All eval LLM calls run on the Claude subscription through Claude Code.
    eval_model: str = "claude-sonnet-5-5"
    eval_effort: str = "medium"
    eval_llm_cache_dir: str = "eval/llm_cache"
    eval_rerank_cache: str = "eval/rerank_cache.db"
    eval_data_path: str = "eval/data"
    eval_results_dir: str = "eval/results"
    eval_concurrency: int = 5

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
