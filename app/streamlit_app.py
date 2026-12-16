import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_processing import (
    SUPPORTED_EXTENSIONS,
    delete_raw_document,
    list_raw_documents,
    process_raw_documents,
)
from src.evaluation import evaluate_answer_relevance, evaluate_retrieval, load_eval_dataset
from src.rag_pipeline import answer_query
from src.utils import ensure_dir, file_extension, load_config, sanitize_filename, save_json
from src.vector_store import build_and_persist_vector_store, get_index_stats

st.set_page_config(
    page_title="Enterprise RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    st.set_option("server.fileWatcherType", "poll")
except Exception:
    pass

cfg = load_config()
raw_dir = cfg["paths"]["raw_documents_dir"]
eval_dir = cfg["paths"]["evaluation_dir"]
vs_dir = cfg["paths"]["vector_store_dir"]
ensure_dir(raw_dir)
ensure_dir(eval_dir)
ensure_dir(vs_dir)

PROVIDER_DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "extractive": "extractive-grounded-v1",
    "ollama": "llama2",
    "openai": "gpt-4o-mini",
    "openai_compatible": "llama-3.1-8b-instant",
}

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "last_response" not in st.session_state:
    st.session_state["last_response"] = None

st.title("Enterprise RAG System with Hybrid Retrieval & Evaluation")
st.caption("Hybrid Dense (FAISS) + Lexical (BM25) search with RRF fusion, grounded citations, and live evaluation.")

stats = get_index_stats()
raw_docs = list_raw_documents(raw_dir)

# Sidebar controls — every control below is wired into retrieval, generation, or indexing
with st.sidebar:
    st.header("System Controls")
    search_mode = st.selectbox(
        "Retrieval Mode",
        options=["hybrid", "dense", "lexical"],
        index=["hybrid", "dense", "lexical"].index(cfg["retrieval"].get("search_mode", "hybrid")),
    )
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=20, value=int(cfg["retrieval"].get("top_k", 5)))
    use_threshold = st.checkbox("Filter by minimum score", value=False)
    score_threshold = st.slider("Min Score Threshold", 0.0, 1.0, 0.25, 0.05) if use_threshold else None

    st.divider()
    st.subheader("LLM / Synthesis")
    providers = ["gemini", "extractive", "ollama", "openai", "openai_compatible"]
    default_prov = cfg["llm"].get("provider", "gemini")
    provider = st.selectbox(
        "Provider",
        options=providers,
        index=providers.index(default_prov) if default_prov in providers else 0,
        help="'extractive' works offline with zero API keys. Select ollama/openai/openai_compatible for generative LLMs.",
    )
    model_default = (
        cfg["llm"].get("model")
        if provider == default_prov
        else PROVIDER_DEFAULT_MODELS.get(provider, "extractive-grounded-v1")
    )
    model_name = st.text_input("Model Name", value=model_default)
    temperature = st.slider("Temperature", 0.0, 1.0, float(cfg["llm"].get("temperature", 0.2)), 0.05)

    st.divider()
    st.subheader("Chunking Settings")
    chunk_size = st.number_input("Chunk size", min_value=100, max_value=2000, value=int(cfg["chunking"]["chunk_size"]))
    chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=1000, value=int(cfg["chunking"]["chunk_overlap"]))
    st.caption(f"Embedder: `{cfg['embeddings']['model_name']}`")

# Top KPI bar
k1, k2, k3, k4 = st.columns(4)
k1.metric("Raw Documents", len(raw_docs))
k2.metric("Indexed Chunks", stats["num_chunks"])
k3.metric("Search Mode", search_mode.upper())
k4.metric("Active Provider", provider)

tab_chat, tab_kb, tab_eval = st.tabs(["Ask & Citations", "Knowledge Base", "Evaluation Studio"])

with tab_chat:
    col_q, col_clear = st.columns([5, 1])
    with col_q:
        question = st.text_input(
            "Ask a question across your indexed documents",
            value=cfg["ui"]["default_question"],
            key="question_input",
        )
    with col_clear:
        st.write("")
        st.write("")
        if st.button("Clear History", use_container_width=True):
            st.session_state["chat_history"] = []
            st.session_state["last_response"] = None
            st.rerun()

    if st.button("Get Answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        elif not stats["index_exists"]:
            st.warning("Vector index is empty. Go to the Knowledge Base tab and click 'Process & Build Index' first.")
        else:
            with st.spinner("Retrieving context and generating grounded answer..."):
                try:
                    res = answer_query(
                        query=question,
                        top_k=int(top_k),
                        search_mode=search_mode,
                        score_threshold=score_threshold,
                        provider=provider,
                        model=model_name,
                        temperature=float(temperature),
                        chat_history=st.session_state["chat_history"],
                    )
                    st.session_state["last_response"] = res
                    st.session_state["chat_history"].append({"role": "user", "content": question})
                    st.session_state["chat_history"].append({"role": "assistant", "content": res["answer"]})
                except Exception as e:
                    st.error(f"Error answering query: {e}")

    res = st.session_state.get("last_response")
    if res:
        m = res.get("metrics", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieval Latency", f"{m.get('retrieval_ms', 0):.1f} ms")
        c2.metric("Generation Latency", f"{m.get('generation_ms', 0):.1f} ms")
        c3.metric("Chunks Retrieved", m.get("num_retrieved", 0))
        c4.metric("Grounded Citations", len(res.get("grounded_citations", [])))

        st.markdown("### Answer")
        st.markdown(res["answer"])

        if res.get("retrieved"):
            with st.expander("Retrieved Chunks & Relevance Breakdown", expanded=True):
                chunks_df = pd.DataFrame([
                    {
                        "Hybrid Score": round(c["score"], 4),
                        "Dense": round(c.get("dense_score", 0.0), 4),
                        "Lexical": round(c.get("lexical_score", 0.0), 4),
                        "Source": c["metadata"].get("source"),
                        "Page": c["metadata"].get("page"),
                        "Chunk ID": c["metadata"].get("chunk_id"),
                        "Preview": c["text"][:320],
                    }
                    for c in res["retrieved"]
                ])
                st.dataframe(chunks_df, use_container_width=True)

    if len(st.session_state["chat_history"]) > 2:
        with st.expander("Conversation History"):
            for turn in st.session_state["chat_history"][:-2]:
                role_label = "You" if turn["role"] == "user" else "Assistant"
                st.markdown(f"**{role_label}:** {turn['content']}")

with tab_kb:
    st.subheader("Upload Documents")
    uploaded = st.file_uploader(
        "Select PDF, DOCX, TXT, MD, CSV, or JSON files",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Save Uploaded Files"):
        saved_names = []
        for up in uploaded:
            try:
                safe_name = sanitize_filename(up.name)
                if file_extension(safe_name) not in SUPPORTED_EXTENSIONS:
                    st.warning(f"Skipped unsupported file: {up.name}")
                    continue
                save_path = Path(raw_dir).resolve() / safe_name
                with open(save_path, "wb") as f:
                    f.write(up.getbuffer())
                saved_names.append(safe_name)
            except Exception as e:
                st.error(f"Failed to save {up.name}: {e}")
        if saved_names:
            st.success(f"Saved {len(saved_names)} file(s): {', '.join(saved_names)}")
            st.rerun()

    st.divider()
    col_docs, col_build = st.columns([2, 1])
    with col_docs:
        st.subheader("Documents in Knowledge Base")
        if raw_docs:
            docs_df = pd.DataFrame(raw_docs)
            st.dataframe(docs_df, use_container_width=True)
            del_choice = st.selectbox("Select document to remove", options=[d["source"] for d in raw_docs])
            if st.button("Delete Selected Document"):
                if delete_raw_document(raw_dir, del_choice):
                    st.success(f"Deleted {del_choice}. Rebuild index to update search.")
                    st.rerun()
        else:
            st.info("No documents found in data/raw_documents yet.")

    with col_build:
        st.subheader("Build Vector Index")
        st.write(f"Indexed sources: **{stats['num_sources']}**")
        st.write(f"Total chunks: **{stats['num_chunks']}**")
        if st.button("Process & Build Index", type="primary", use_container_width=True):
            if int(chunk_overlap) >= int(chunk_size):
                st.error("Chunk overlap must be strictly less than chunk size.")
            else:
                with st.spinner("Extracting, cleaning, chunking, and embedding..."):
                    t0 = time.perf_counter()
                    chunks = process_raw_documents(
                        chunk_size_override=int(chunk_size),
                        chunk_overlap_override=int(chunk_overlap),
                    )
                    build_and_persist_vector_store(chunks)
                    dur = time.perf_counter() - t0
                st.success(f"Built hybrid index with {len(chunks)} chunks in {dur:.2f}s")
                st.rerun()

with tab_eval:
    dataset_path = os.path.join(eval_dir, "dataset.json")
    dataset_items = load_eval_dataset(dataset_path)

    with st.expander(f"Evaluation Dataset ({len(dataset_items)} items)", expanded=False):
        if dataset_items:
            st.dataframe(pd.DataFrame(dataset_items), use_container_width=True)
        else:
            st.info("No dataset items found in data/evaluation/dataset.json.")

        with st.form("add_eval_item"):
            new_q = st.text_input("Add test question")
            available_srcs = [d["source"] for d in raw_docs]
            new_srcs = st.multiselect("Relevant sources", options=available_srcs)
            new_gt = st.text_area("Ground truth answer (optional)")
            if st.form_submit_button("Append to dataset.json"):
                if new_q.strip() and new_srcs:
                    dataset_items.append({
                        "question": new_q.strip(),
                        "relevant_sources": new_srcs,
                        "ground_truth": new_gt.strip(),
                    })
                    save_json(dataset_items, dataset_path)
                    st.success("Added evaluation item to dataset.json")
                    st.rerun()
                else:
                    st.warning("Question and at least one relevant source are required.")

    eval_c1, eval_c2 = st.columns(2)
    with eval_c1:
        st.subheader("Retrieval Benchmark")
        if st.button("Run Retrieval Evaluation", use_container_width=True):
            if not stats["index_exists"]:
                st.warning("Build the vector index first.")
            else:
                df_ret = evaluate_retrieval(top_k=int(top_k), search_mode=search_mode)
                if df_ret.empty:
                    st.warning("Evaluation dataset is empty.")
                else:
                    st.session_state["eval_ret_df"] = df_ret

        if "eval_ret_df" in st.session_state:
            df_ret = st.session_state["eval_ret_df"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Recall@5", f"{df_ret['Recall@5'].mean():.2%}")
            m2.metric("MRR", f"{df_ret['MRR'].mean():.3f}")
            m3.metric("NDCG@5", f"{df_ret['NDCG@5'].mean():.3f}")
            m4.metric("Avg Latency", f"{df_ret['Latency_s'].mean() * 1000:.1f} ms")
            st.dataframe(df_ret, use_container_width=True)

            metric_cols = ["Recall@1", "Recall@3", "Recall@5", "HitRate@5", "MRR", "NDCG@3", "NDCG@5", "Precision@3", "Precision@5"]
            summary = df_ret[metric_cols].mean().reset_index()
            summary.columns = ["Metric", "Score"]
            fig = px.bar(summary, x="Metric", y="Score", range_y=[0, 1.05], title="Average Retrieval Metrics")
            st.plotly_chart(fig, use_container_width=True)

    with eval_c2:
        st.subheader("End-to-End Answer Quality")
        if st.button("Run Answer Quality Evaluation", use_container_width=True):
            if not stats["index_exists"]:
                st.warning("Build the vector index first.")
            else:
                with st.spinner("Running end-to-end RAG evaluation..."):
                    try:
                        df_ans = evaluate_answer_relevance(
                            top_k=int(top_k),
                            search_mode=search_mode,
                            provider=provider,
                            model=model_name,
                        )
                        if df_ans.empty:
                            st.warning("Evaluation dataset is empty.")
                        else:
                            st.session_state["eval_ans_df"] = df_ans
                    except Exception as e:
                        st.error(f"Answer evaluation failed: {e}")

        if "eval_ans_df" in st.session_state:
            df_ans = st.session_state["eval_ans_df"]
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Faithfulness", f"{df_ans['Faithfulness'].mean():.2%}")
            a2.metric("Answer Rel.", f"{df_ans['Answer_Relevance'].mean():.2%}")
            a3.metric("Correctness", f"{df_ans['Answer_Correctness'].mean():.2%}")
            a4.metric("Citations", f"{df_ans['Citation_Accuracy'].mean():.2%}")
            st.dataframe(df_ans, use_container_width=True)

            q_cols = ["Context_Relevance", "Answer_Relevance", "Faithfulness", "Answer_Correctness", "Citation_Accuracy"]
            q_summary = df_ans[q_cols].mean().reset_index()
            q_summary.columns = ["Metric", "Score"]
            fig_q = px.bar(q_summary, x="Metric", y="Score", range_y=[0, 1.05], title="Average RAG Answer Quality")
            st.plotly_chart(fig_q, use_container_width=True)

            st.download_button(
                "Download Answer Eval CSV",
                data=df_ans.to_csv(index=False).encode("utf-8"),
                file_name="rag_answer_eval_report.csv",
                mime="text/csv",
            )
