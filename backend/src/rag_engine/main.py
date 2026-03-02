from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient

from rag_engine.api.routes import health, ingest, query
from rag_engine.config import settings
from rag_engine.llm.generator import AnswerGenerator


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.qdrant = AsyncQdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
    )
    app.state.generator = AnswerGenerator()
    yield
    await app.state.qdrant.close()


app = FastAPI(title="Enterprise RAG Engine", lifespan=lifespan)

app.include_router(health.router)
app.include_router(query.router)
app.include_router(ingest.router)
