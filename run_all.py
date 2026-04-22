"""
run_all.py — GeoInsight full pipeline runner

Runs every stage in order:
  1. Ingest       — download PDFs + scrape HTML
  2. Build corpus — chunk all documents
  3. Index        — build FAISS + BM25 index
  4. Eval         — retrieval + LLM judge scoring
  5. Summary      — print final report card

Usage:
  python run_all.py              # full pipeline
  python run_all.py --skip-ingest  # skip download (data already present)
  python run_all.py --eval-only    # just run eval on existing index
"""

import argparse
import json
import sys
import time
from pathlib import Path

# ── helpers ──────────────────────────────────────────────────────────────────

def banner(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def step(msg: str):
    print(f"\n  › {msg}")

def ok(msg: str):
    print(f"  ✓ {msg}")

def fail(msg: str):
    print(f"  ✗ {msg}")
    sys.exit(1)

# ── stages ───────────────────────────────────────────────────────────────────

def stage_ingest():
    banner("STAGE 1 — Ingest")
    step("Downloading PDFs and scraping HTML sources...")
    t0 = time.time()
    try:
        from src.ingest import main as ingest_main
        ingest_main()
        ok(f"Ingest complete ({time.time()-t0:.1f}s)")
    except Exception as e:
        fail(f"Ingest failed: {e}")


def stage_build_corpus():
    banner("STAGE 2 — Build corpus")
    step("Chunking documents (1200 chars, 200 overlap)...")
    t0 = time.time()
    try:
        from src.build_corpus import main as corpus_main
        corpus_main()
        chunks_path = Path("data/processed/chunks.json")
        chunks = json.loads(chunks_path.read_text())
        ok(f"Built {len(chunks)} chunks ({time.time()-t0:.1f}s)")
    except Exception as e:
        fail(f"Build corpus failed: {e}")


def stage_index():
    banner("STAGE 3 — Index")
    step("Building FAISS vector index + BM25 token index...")
    t0 = time.time()
    try:
        from src.index import main as index_main
        index_main()
        ok(f"Index built ({time.time()-t0:.1f}s)")
    except Exception as e:
        fail(f"Index failed: {e}")


def stage_eval():
    banner("STAGE 4 — Evaluation")
    step("Running retrieval + LLM judge scoring...")

    qs_path = Path("eval/eval_questions.json")
    if not qs_path.exists():
        fail("eval/eval_questions.json not found")

    qs = json.loads(qs_path.read_text())
    step(f"Loaded {len(qs)} eval questions")

    try:
        from src.retrieve import HybridRetriever
        from src.llm_answer import answer
        from src.llm_judge import judge
    except ImportError as e:
        fail(f"Import error: {e}")

    retriever = HybridRetriever(use_rerank=True)
    ks = [1, 3, 5]
    hits_at = {k: 0 for k in ks}
    results = []
    retrieval_lats = []
    llm_lats = []

    for i, item in enumerate(qs, 1):
        q = item["question"]
        expected = item["expected_source"]
        print(f"\n  [{i}/{len(qs)}] {q[:70]}...")

        # retrieval
        t0 = time.time()
        hits = retriever.search(q, k=max(ks))
        ret_lat = time.time() - t0
        retrieval_lats.append(ret_lat)

        sources = [h["source_name"] for h in hits]
        for k in ks:
            if expected in sources[:k]:
                hits_at[k] += 1

        # answer
        t1 = time.time()
        ans = answer(q, hits[:5])
        llm_lat = time.time() - t1
        llm_lats.append(llm_lat)

        # judge
        scores = judge(q, ans, hits[:5])
        faith = scores["faithfulness"]
        relev = scores["relevance"]

        print(f"       Faithfulness: {faith}/5 | Relevance: {relev}/5 | "
              f"Ret: {ret_lat:.2f}s | LLM: {llm_lat:.2f}s")

        results.append({
            "question": q,
            "expected_source": expected,
            "retrieved_sources": sources,
            "answer": ans,
            "faithfulness": faith,
            "relevance": relev,
            "reason": scores["reason"],
            "retrieval_latency": round(ret_lat, 2),
            "llm_latency": round(llm_lat, 2),
        })

    # save results
    Path("eval").mkdir(exist_ok=True)
    Path("eval/results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    ok(f"Results saved to eval/results.json")

    return results, hits_at, retrieval_lats, llm_lats


def print_report_card(results, hits_at, retrieval_lats, llm_lats):
    banner("FINAL REPORT CARD")

    total = len(results)
    valid_faith = [r["faithfulness"] for r in results if r["faithfulness"]]
    valid_relev = [r["relevance"] for r in results if r["relevance"]]

    avg_faith = sum(valid_faith) / len(valid_faith) if valid_faith else 0
    avg_relev = sum(valid_relev) / len(valid_relev) if valid_relev else 0
    avg_ret   = sum(retrieval_lats) / len(retrieval_lats)
    avg_llm   = sum(llm_lats) / len(llm_lats)

    print(f"""
  Retrieval
  ─────────────────────────────────
  Recall@1 : {hits_at[1]:>3}/{total}  ({hits_at[1]/total:.0%})
  Recall@3 : {hits_at[3]:>3}/{total}  ({hits_at[3]/total:.0%})
  Recall@5 : {hits_at[5]:>3}/{total}  ({hits_at[5]/total:.0%})

  Answer Quality (LLM judge)
  ─────────────────────────────────
  Avg faithfulness : {avg_faith:.2f} / 5
  Avg relevance    : {avg_relev:.2f} / 5

  Latency
  ─────────────────────────────────
  Avg retrieval    : {avg_ret:.2f}s
  Avg LLM          : {avg_llm:.2f}s
  Avg total        : {avg_ret + avg_llm:.2f}s

  Questions evaluated : {total}
  Results saved to    : eval/results.json
""")

    # flag any poor performers
    poor = [r for r in results
            if (r["faithfulness"] or 5) < 3 or (r["relevance"] or 5) < 3]
    if poor:
        print(f"  ⚠  {len(poor)} question(s) scored below 3/5 — review in Streamlit eval tab:")
        for r in poor:
            print(f"     - {r['question'][:70]}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GeoInsight full pipeline runner")
    parser.add_argument("--skip-ingest", action="store_true",
                        help="Skip download/scrape (use existing raw data)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip ingest/corpus/index, just run eval")
    args = parser.parse_args()

    total_t0 = time.time()

    if args.eval_only:
        results, hits_at, ret_lats, llm_lats = stage_eval()
    else:
        if not args.skip_ingest:
            stage_ingest()
        stage_build_corpus()
        stage_index()
        results, hits_at, ret_lats, llm_lats = stage_eval()

    print_report_card(results, hits_at, ret_lats, llm_lats)

    total = time.time() - total_t0
    mins, secs = divmod(int(total), 60)
    print(f"  Total pipeline time: {mins}m {secs}s\n")


if __name__ == "__main__":
    main()