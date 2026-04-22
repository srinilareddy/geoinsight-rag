import json
from pathlib import Path
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMB_MODEL = "BAAI/bge-large-en-v1.5"

def tokenize(text: str):
    return [t for t in text.lower().split() if t]

def main():
    chunks = json.loads(Path("data/processed/chunks.json").read_text(encoding="utf-8"))
    texts = [c["text"] for c in chunks]

    embedder = SentenceTransformer(EMB_MODEL)
    emb = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    emb = np.array(emb).astype("float32")

    dim = emb.shape[1]
    fidx = faiss.IndexFlatIP(dim)
    fidx.add(emb)

    tokenized = [tokenize(t) for t in texts]
    _ = BM25Okapi(tokenized)  # built at query time too

    Path("data/index").mkdir(parents=True, exist_ok=True)
    faiss.write_index(fidx, "data/index/faiss.index")
    Path("data/index/chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    Path("data/index/bm25_tokens.json").write_text(json.dumps(tokenized), encoding="utf-8")
    print(f"Saved index. chunks={len(chunks)} dim={dim}")

if __name__ == "__main__":
    main()
