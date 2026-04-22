from src.retrieve import HybridRetriever
from src.llm_answer import answer

if __name__ == "__main__":
    r = HybridRetriever(use_rerank=True)
    q = input("Ask: ").strip()
    hits = r.search(q, k=5)

    print("\nTop sources:")
    for i, h in enumerate(hits, start=1):
        print(f"[{i}] {h['source_name']} (rerank={h.get('_rerank',0):.3f}, hybrid={h.get('_hybrid',0):.3f})")

    print("\nAnswer:\n")
    print(answer(q, hits))
