import json
import time
from pathlib import Path
from src.retrieve import HybridRetriever
from src.llm_answer import answer
from src.llm_judge import judge


def main():
    qs = json.loads(Path("eval/eval_questions.json").read_text())
    r = HybridRetriever(use_rerank=True)

    ks = [1, 3, 5]
    hits_at = {k: 0 for k in ks}
    retrieval_lat = []
    llm_lat = []

    results = []

    for item in qs:
        q = item["question"]
        expected = item["expected_source"]

        # retrieval
        t0 = time.time()
        hits = r.search(q, k=max(ks))
        t1 = time.time()
        retrieval_lat.append(t1 - t0)

        # recall
        sources = [h["source_name"] for h in hits]
        for k in ks:
            if expected in sources[:k]:
                hits_at[k] += 1

        # generate answer
        t2 = time.time()
        ans = answer(q, hits[:5])
        t3 = time.time()
        llm_lat.append(t3 - t2)

        # judge
        scores = judge(q, ans, hits[:5])

        results.append({
            "question": q,
            "expected_source": expected,
            "retrieved_sources": sources,
            "answer": ans,
            "faithfulness": scores["faithfulness"],
            "relevance": scores["relevance"],
            "reason": scores["reason"],
            "retrieval_latency": round(t1 - t0, 2),
            "llm_latency": round(t3 - t2, 2),
        })

        print(f"\nQ: {q}")
        print(f"  Faithfulness: {scores['faithfulness']}/5")
        print(f"  Relevance:    {scores['relevance']}/5")
        print(f"  Reason: {scores['reason']}")

    # summary
    total = len(qs)
    print("\n--- Recall@k ---")
    for k in ks:
        print(f"  Recall@{k}: {hits_at[k]}/{total} = {hits_at[k]/total:.2f}")

    avg_faith = sum(r["faithfulness"] for r in results if r["faithfulness"]) / total
    avg_relev = sum(r["relevance"] for r in results if r["relevance"]) / total
    print(f"\n--- Answer Quality ---")
    print(f"  Avg faithfulness: {avg_faith:.2f}/5")
    print(f"  Avg relevance:    {avg_relev:.2f}/5")

    print(f"\n--- Latency ---")
    print(f"  Avg retrieval: {sum(retrieval_lat)/len(retrieval_lat):.2f}s")
    print(f"  Avg LLM:       {sum(llm_lat)/len(llm_lat):.2f}s")

    # save full results to JSON for the dashboard later
    Path("eval/results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"\nFull results saved to eval/results.json")


if __name__ == "__main__":
    main()