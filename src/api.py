import time
import asyncio
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.retrieve import HybridRetriever
from src.llm_answer import answer
from src.logger import log_query

# ── startup / shutdown ────────────────────────────────────────────────────────

retriever: HybridRetriever | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the retriever once at startup, release on shutdown."""
    global retriever
    loop = asyncio.get_event_loop()
    # HybridRetriever loads models — run in thread pool so it doesn't block
    retriever = await loop.run_in_executor(
        None, lambda: HybridRetriever(use_rerank=True, use_expand=True)
    )
    yield
    retriever = None


# ── app ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="GeoInsight RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── schemas ───────────────────────────────────────────────────────────────────

class AskReq(BaseModel):
    question: str
    k: int = 5
    expand: bool = True    # toggle query expansion per request


class AskResp(BaseModel):
    answer: str
    sources: list
    latency: dict


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "retriever_loaded": retriever is not None}


@app.post("/ask", response_model=AskResp)
async def ask(req: AskReq):
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not ready")

    loop = asyncio.get_event_loop()

    # retrieval — blocking (FAISS + BM25 + optional Ollama expand)
    t0 = time.time()
    hits = await loop.run_in_executor(
        None,
        partial(retriever.search, req.question, req.k)
    )
    ret_lat = round(time.time() - t0, 2)

    # LLM answer — blocking (Ollama HTTP call)
    t1 = time.time()
    out = await loop.run_in_executor(
        None,
        partial(answer, req.question, hits)
    )
    llm_lat = round(time.time() - t1, 2)

    # log to SQLite — blocking but fast, run in executor to stay non-blocking
    await loop.run_in_executor(
        None,
        partial(log_query, req.question, out, hits, ret_lat, llm_lat)
    )

    sources = [
        {"rank": i + 1, "source": h["source_name"], "url": h["source_url"]}
        for i, h in enumerate(hits)
    ]

    return AskResp(
        answer=out,
        sources=sources,
        latency={"retrieval": ret_lat, "llm": llm_lat, "total": ret_lat + llm_lat},
    )