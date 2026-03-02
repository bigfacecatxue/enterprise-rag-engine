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

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
