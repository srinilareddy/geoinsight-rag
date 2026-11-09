import json
import time
from pathlib import Path

from src.retrieve import HybridRetriever
from src.llm_answer import answer
from src.llm_judge import judge


EVAL_FILE = Path("eval/eval_questions.json")
OUTPUT_FILE = Path("eval/dense_vs_hybrid.json")

TOP_K = 5

# Operational definition:
# faithfulness < 4/5 = answer contains meaningful unsupported content
HALLUCINATION_THRESHOLD = 4


class DenseOnlyRetriever:
    """
    Baseline retriever:
    - BGE embeddings
    - FAISS only

    No:
    - BM25
    - RRF
    - query expansion
    - cross-encoder reranking
    """

    def __init__(self):
        # Reuse the loading/embedding code already implemented
        # inside HybridRetriever.
        self.base = HybridRetriever(
            use_rerank=False,
            use_expand=False
        )

    def search(self, query: str, k: int = 5):
        # Encode query with the exact same embedding model
        qv = self.base._encode(query)

        # Search only the FAISS index
        scores, ids = self.base.faiss.search(qv, k)

        results = []

        for cid, score in zip(ids[0], scores[0]):
            if cid < 0:
                continue

            item = dict(self.base.chunks[int(cid)])
            item["_id"] = int(cid)
            item["_dense_score"] = float(score)

            results.append(item)

        return results


def is_hallucinated(faithfulness):
    if faithfulness is None:
        return None

    return faithfulness < HALLUCINATION_THRESHOLD


def evaluate_configuration(name, retriever, questions):
    print("\n" + "=" * 75)
    print(f"CONFIGURATION: {name}")
    print("=" * 75)

    results = []

    for i, item in enumerate(questions, 1):
        question = item["question"]
        expected_source = item["expected_source"]

        print(f"\n[{i}/{len(questions)}]")
        print(question)

        # ----------------------------
        # Retrieval
        # ----------------------------
        t0 = time.time()
        hits = retriever.search(question, k=TOP_K)
        retrieval_latency = time.time() - t0

        # ----------------------------
        # Answer generation
        # ----------------------------
        t1 = time.time()
        generated_answer = answer(question, hits)
        llm_latency = time.time() - t1

        # ----------------------------
        # Existing LLM judge
        # ----------------------------
        scores = judge(
            question,
            generated_answer,
            hits
        )

        faithfulness = scores.get("faithfulness")
        relevance = scores.get("relevance")

        hallucinated = is_hallucinated(faithfulness)

        retrieved_sources = [
            h["source_name"]
            for h in hits
        ]

        correct_source_found = (
            expected_source in retrieved_sources
        )

        result = {
            "question": question,
            "expected_source": expected_source,
            "retrieved_sources": retrieved_sources,
            "source_hit_at_5": correct_source_found,

            "answer": generated_answer,

            "faithfulness": faithfulness,
            "relevance": relevance,
            "hallucinated": hallucinated,

            "retrieval_latency": round(
                retrieval_latency, 3
            ),

            "llm_latency": round(
                llm_latency, 3
            ),

            # Store contexts because we will use
            # these later for citation evaluation
            "contexts": [
                {
                    "citation_number": j,
                    "source_name": h["source_name"],
                    "source_url": h.get("source_url", ""),
                    "text": h["text"]
                }
                for j, h in enumerate(hits, 1)
            ]
        }

        results.append(result)

        print(
            f"Faithfulness={faithfulness}/5 | "
            f"Relevance={relevance}/5 | "
            f"Hallucinated={hallucinated} | "
            f"SourceHit={correct_source_found} | "
            f"Retrieval={retrieval_latency:.2f}s"
        )

    return results


def summarize(name, results):
    total = len(results)

    valid_faithfulness = [
        r["faithfulness"]
        for r in results
        if r["faithfulness"] is not None
    ]

    valid_relevance = [
        r["relevance"]
        for r in results
        if r["relevance"] is not None
    ]

    hallucinated = [
        r
        for r in results
        if r["hallucinated"] is True
    ]

    source_hits = sum(
        1 for r in results
        if r["source_hit_at_5"]
    )

    avg_faithfulness = (
        sum(valid_faithfulness)
        / len(valid_faithfulness)
        if valid_faithfulness
        else 0
    )

    avg_relevance = (
        sum(valid_relevance)
        / len(valid_relevance)
        if valid_relevance
        else 0
    )

    avg_retrieval = (
        sum(r["retrieval_latency"] for r in results)
        / total
    )

    avg_llm = (
        sum(r["llm_latency"] for r in results)
        / total
    )

    hallucination_rate = (
        len(hallucinated)
        / total
        * 100
    )

    recall_at_5 = (
        source_hits
        / total
        * 100
    )

    return {
        "configuration": name,

        "questions": total,

        "source_hits_at_5": source_hits,
        "recall_at_5_percent": round(
            recall_at_5, 2
        ),

        "avg_faithfulness": round(
            avg_faithfulness, 2
        ),

        "avg_relevance": round(
            avg_relevance, 2
        ),

        "hallucinated_answers": len(
            hallucinated
        ),

        "hallucination_rate_percent": round(
            hallucination_rate, 2
        ),

        "avg_retrieval_latency": round(
            avg_retrieval, 3
        ),

        "avg_llm_latency": round(
            avg_llm, 3
        )
    }


def main():
    questions = json.loads(
        EVAL_FILE.read_text(encoding="utf-8")
    )

    print(
        f"\nLoaded {len(questions)} evaluation questions."
    )

    # ----------------------------------
    # Dense-only baseline
    # ----------------------------------
    dense_retriever = DenseOnlyRetriever()

    dense_results = evaluate_configuration(
        "dense_only",
        dense_retriever,
        questions
    )

    # ----------------------------------
    # Full hybrid system
    # ----------------------------------
    hybrid_retriever = HybridRetriever(
        use_rerank=True,
        use_expand=True
    )

    hybrid_results = evaluate_configuration(
        "hybrid",
        hybrid_retriever,
        questions
    )

    dense_summary = summarize(
        "dense_only",
        dense_results
    )

    hybrid_summary = summarize(
        "hybrid",
        hybrid_results
    )

    dense_rate = (
        dense_summary[
            "hallucination_rate_percent"
        ]
    )

    hybrid_rate = (
        hybrid_summary[
            "hallucination_rate_percent"
        ]
    )

    absolute_reduction = (
        dense_rate - hybrid_rate
    )

    if dense_rate > 0:
        relative_reduction = (
            absolute_reduction
            / dense_rate
            * 100
        )
    else:
        relative_reduction = 0

    output = {
        "evaluation_definition": {
            "questions": len(questions),

            "top_k": TOP_K,

            "hallucination_definition":
                "Faithfulness score below 4/5",

            "dense_only":
                "BGE embeddings + FAISS only",

            "hybrid":
                "Query expansion + FAISS + BM25 + "
                "RRF + cross-encoder reranking"
        },

        "dense_only": {
            "summary": dense_summary,
            "results": dense_results
        },

        "hybrid": {
            "summary": hybrid_summary,
            "results": hybrid_results
        },

        "comparison": {
            "absolute_hallucination_rate_reduction":
                round(absolute_reduction, 2),

            "relative_hallucination_reduction_percent":
                round(relative_reduction, 2)
        }
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            output,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n")
    print("=" * 75)
    print("FINAL DENSE VS HYBRID RESULTS")
    print("=" * 75)

    print("\nDENSE ONLY")
    print(
        f"Recall@5: "
        f"{dense_summary['recall_at_5_percent']}%"
    )
    print(
        f"Faithfulness: "
        f"{dense_summary['avg_faithfulness']}/5"
    )
    print(
        f"Relevance: "
        f"{dense_summary['avg_relevance']}/5"
    )
    print(
        f"Hallucinations: "
        f"{dense_summary['hallucinated_answers']}"
        f"/{dense_summary['questions']}"
    )
    print(
        f"Hallucination rate: "
        f"{dense_summary['hallucination_rate_percent']}%"
    )
    print(
        f"Retrieval latency: "
        f"{dense_summary['avg_retrieval_latency']}s"
    )

    print("\nHYBRID")
    print(
        f"Recall@5: "
        f"{hybrid_summary['recall_at_5_percent']}%"
    )
    print(
        f"Faithfulness: "
        f"{hybrid_summary['avg_faithfulness']}/5"
    )
    print(
        f"Relevance: "
        f"{hybrid_summary['avg_relevance']}/5"
    )
    print(
        f"Hallucinations: "
        f"{hybrid_summary['hallucinated_answers']}"
        f"/{hybrid_summary['questions']}"
    )
    print(
        f"Hallucination rate: "
        f"{hybrid_summary['hallucination_rate_percent']}%"
    )
    print(
        f"Retrieval latency: "
        f"{hybrid_summary['avg_retrieval_latency']}s"
    )

    print("\nIMPROVEMENT")
    print(
        "Absolute hallucination-rate reduction: "
        f"{absolute_reduction:.2f} percentage points"
    )
    print(
        "Relative hallucination reduction: "
        f"{relative_reduction:.2f}%"
    )

    print(
        f"\nFull results saved to: "
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()