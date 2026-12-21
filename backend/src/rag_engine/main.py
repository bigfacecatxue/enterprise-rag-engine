from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from rag_engine.api.routes import health, ingest, query
from rag_engine.llm.generator import AnswerGenerator
from rag_engine.store import create_store


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.store = create_store()
    app.state.generator = AnswerGenerator()
    yield
    await app.state.store.close()


app = FastAPI(title="Enterprise RAG Engine", lifespan=lifespan)

app.include_router(health.router)
app.include_router(query.router)
app.include_router(ingest.router)
