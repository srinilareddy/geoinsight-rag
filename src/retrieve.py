import os
import json
import requests
import numpy as np
import faiss
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv

load_dotenv()

EMB_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EXPAND_MODEL = os.getenv("OLLAMA_MODEL", "mistral:7b")

EXPAND_PROMPT = """Generate 2 alternative search queries for the question below.
Each query should rephrase or expand the question to improve document retrieval.
Reply with ONLY the 2 queries, one per line, no numbering, no explanation.

Question: {question}"""


def tokenize(text: str) -> list:
    return [t for t in text.lower().split() if t]


def rrf_scores(ranked_lists: list, k: int = RRF_K) -> dict:
    """
    Reciprocal Rank Fusion across multiple ranked lists.
    Each list is a dict of {doc_id: score}.
    Returns merged {doc_id: rrf_score}.
    """
    scores = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(
            sorted(ranked, key=ranked.get, reverse=True), start=1
        ):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def expand_query(question: str) -> list:
    """
    Use local Ollama to generate 2 alternative queries.
    Returns original + variants. Falls back to original only on failure.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": EXPAND_MODEL,
                "prompt": EXPAND_PROMPT.format(question=question),
                "stream": False,
                "options": {"temperature": 0.4, "num_predict": 80},
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()
        variants = [q.strip() for q in raw.splitlines() if q.strip()][:2]
        return [question] + variants
    except Exception:
        # if Ollama is slow or fails, just use the original query
        return [question]


class HybridRetriever:
    def __init__(self, use_rerank: bool = True, use_expand: bool = True):
        self.chunks = json.loads(
            Path("data/index/chunks.json").read_text(encoding="utf-8")
        )
        self.faiss = faiss.read_index("data/index/faiss.index")
        self.embedder = SentenceTransformer(EMB_MODEL)

        self.tokens = json.loads(
            Path("data/index/bm25_tokens.json").read_text(encoding="utf-8")
        )
        self.bm25 = BM25Okapi(self.tokens)

        self.use_rerank = use_rerank
        self.reranker = CrossEncoder(RERANK_MODEL) if use_rerank else None

        self.use_expand = use_expand

        # embedding cache — avoids re-encoding identical queries
        self._emb_cache: dict = {}

    def _encode(self, query: str) -> np.ndarray:
        if query not in self._emb_cache:
            self._emb_cache[query] = (
                self.embedder
                .encode([query], normalize_embeddings=True)
                .astype("float32")
            )
        return self._emb_cache[query]

    def _search_one(self, query: str, cand: int) -> tuple:
        """Run dense + sparse retrieval for a single query string."""
        # dense
        qv = self._encode(query)
        vscores, vids = self.faiss.search(qv, cand)
        vec = {int(i): float(s) for i, s in zip(vids[0], vscores[0])}

        # sparse
        bms = np.array(self.bm25.get_scores(tokenize(query)))
        top_bm_ids = bms.argsort()[-cand:][::-1]
        bm = {int(i): float(bms[i]) for i in top_bm_ids}

        return vec, bm

    def search(self, query: str, k: int = 5, cand: int = 30) -> list:
        # ── query expansion ──────────────────────────────────────────────────
        queries = expand_query(query) if self.use_expand else [query]

        # ── retrieve for each query variant ─────────────────────────────────
        all_ranked_lists = []
        for q in queries:
            vec, bm = self._search_one(q, cand)
            all_ranked_lists.extend([vec, bm])

        # ── RRF fusion across all lists ──────────────────────────────────────
        fused = rrf_scores(all_ranked_lists)
        scored = sorted(fused.items(), key=lambda x: x[1], reverse=True)

        # ── build candidate items ────────────────────────────────────────────
        items = []
        for cid, rrf_score in scored[:max(k, 20)]:
            it = dict(self.chunks[cid])
            it["_id"] = cid
            it["_rrf"] = round(rrf_score, 6)
            items.append(it)

        # ── cross-encoder reranking ──────────────────────────────────────────
        if self.use_rerank and self.reranker:
            pairs = [(query, it["text"]) for it in items]
            rs = self.reranker.predict(pairs)
            for it, r in zip(items, rs):
                it["_rerank"] = float(r)
            items.sort(key=lambda x: x.get("_rerank", 0.0), reverse=True)

        return items[:k]