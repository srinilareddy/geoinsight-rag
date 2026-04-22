import time
import json
from pathlib import Path
import streamlit as st
from src.retrieve import HybridRetriever
from src.llm_answer import answer_stream
from src.logger import log_query, log_feedback, recent_queries, feedback_stats

st.set_page_config(page_title="GeoInsight RAG", layout="wide")
st.title("🌍 GeoInsight — RAG Climate Intelligence Assistant")


@st.cache_resource
def get_retriever():
    return HybridRetriever(use_rerank=True, use_expand=True)


retriever = get_retriever()

tab1, tab2, tab3 = st.tabs(["Ask", "Eval Results", "Query History"])

# ── TAB 1: live Q&A ───────────────────────────────────────────────────────────
with tab1:
    q = st.text_input("Ask a question about the indexed reports:", "")
    k = st.slider("Top-K chunks", 3, 10, 5)

    if st.button("Ask") and q.strip():
        # retrieval
        t0 = time.time()
        with st.spinner("Searching documents..."):
            hits = retriever.search(q, k=k)
        ret_lat = round(time.time() - t0, 2)

        # stream answer — collect tokens for logging
        st.subheader("Answer")
        t1 = time.time()
        tokens = []

        def _stream():
            for token in answer_stream(q, hits):
                tokens.append(token)
                yield token

        st.write_stream(_stream())
        llm_lat = round(time.time() - t1, 2)

        # full answer assembled from streamed tokens
        full_answer = "".join(tokens)

        # log to SQLite
        query_id = log_query(q, full_answer, hits, ret_lat, llm_lat)

        # store in session for feedback buttons
        st.session_state["last_query_id"] = query_id
        st.session_state["last_hits"] = hits
        st.session_state["last_lats"] = (ret_lat, llm_lat)

    # feedback + latency + sources — persisted across reruns
    if "last_hits" in st.session_state:
        hits = st.session_state["last_hits"]
        ret_lat, llm_lat = st.session_state["last_lats"]
        query_id = st.session_state["last_query_id"]

        col1, col2, col3 = st.columns([1, 1, 8])
        with col1:
            if st.button("👍", key="up"):
                log_feedback(query_id, 1)
                st.success("Thanks!")
        with col2:
            if st.button("👎", key="down"):
                log_feedback(query_id, -1)
                st.warning("Thanks — noted.")

        st.caption(
            f"Retrieval: {ret_lat}s | LLM: {llm_lat}s | Total: {ret_lat + llm_lat}s"
        )

        st.subheader("Sources")
        for i, h in enumerate(hits, start=1):
            with st.expander(
                f"[{i}] {h['source_name']} (rerank={h.get('_rerank', 0):.3f})"
            ):
                st.write(h["text"][:2500] + ("..." if len(h["text"]) > 2500 else ""))
                st.caption(h["source_url"])

# ── TAB 2: eval results ───────────────────────────────────────────────────────
with tab2:
    results_path = Path("eval/results.json")

    if not results_path.exists():
        st.info("No eval results yet. Run `python run_all.py` first.")
    else:
        results = json.loads(results_path.read_text())
        total = len(results)

        avg_faith = sum(r["faithfulness"] for r in results if r["faithfulness"]) / total
        avg_relev = sum(r["relevance"] for r in results if r["relevance"]) / total
        avg_llm_lat = sum(r["llm_latency"] for r in results) / total

        ks = [1, 3, 5]
        hits_at = {k: 0 for k in ks}
        for r in results:
            for k in ks:
                if r["expected_source"] in r["retrieved_sources"][:k]:
                    hits_at[k] += 1

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Recall@1", f"{hits_at[1]/total:.0%}")
        c2.metric("Recall@3", f"{hits_at[3]/total:.0%}")
        c3.metric("Recall@5", f"{hits_at[5]/total:.0%}")
        c4.metric("Avg faithfulness", f"{avg_faith:.2f}/5")
        c5.metric("Avg relevance", f"{avg_relev:.2f}/5")
        c6.metric("Avg LLM latency", f"{avg_llm_lat:.2f}s")

        st.divider()
        st.subheader("Per-question breakdown")
        for r in results:
            faith = r["faithfulness"] or "?"
            relev = r["relevance"] or "?"
            hit = r["expected_source"] in r["retrieved_sources"][:5]
            status = "✅" if hit else "❌"
            with st.expander(f"{status} {r['question']}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Faithfulness:** {faith}/5")
                    st.markdown(f"**Relevance:** {relev}/5")
                    st.markdown(f"**Judge reason:** {r['reason']}")
                with col2:
                    st.markdown(f"**Expected:** `{r['expected_source']}`")
                    st.markdown(f"**Retrieved:** {', '.join(r['retrieved_sources'][:3])}")
                    st.markdown(f"**Latency:** {r['retrieval_latency']}s | {r['llm_latency']}s")
                st.markdown("**Answer:**")
                st.write(r["answer"])

# ── TAB 3: query history ──────────────────────────────────────────────────────
with tab3:
    st.subheader("Feedback summary")
    stats = feedback_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total queries", stats["total"])
    c2.metric("👍 Thumbs up", stats["thumbs_up"] or 0)
    c3.metric("👎 Thumbs down", stats["thumbs_down"] or 0)

    st.divider()
    st.subheader("Recent queries")
    rows = recent_queries(limit=50)
    if not rows:
        st.info("No queries logged yet. Ask something in the Ask tab.")
    else:
        for row in rows:
            feedback_icon = {1: "👍", -1: "👎"}.get(row["feedback"], "—")
            with st.expander(
                f"{feedback_icon} {row['ts'][:19]}  |  {row['question'][:80]}"
            ):
                st.markdown(f"**Answer:** {row['answer'][:500]}...")
                sources = json.loads(row["sources"])
                st.markdown("**Sources:** " + ", ".join(s["source"] for s in sources))
                st.caption(
                    f"Retrieval: {row['retrieval_lat']}s | "
                    f"LLM: {row['llm_lat']}s | "
                    f"Feedback: {feedback_icon}"
                )