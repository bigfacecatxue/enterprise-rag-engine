from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    log_level: str = "info"

    # Embedding models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50
    parent_chunk_size: int = 2048

    # Retrieval
    collection_name: str = "documents"
    retrieval_top_k: int = 50
    rerank_top_n: int = 5

    # LLM (answer generation)
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-4-20250514"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.0

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
