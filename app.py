"""
Streamlit RAG Bot — Agentic UI with persistent chat sessions
"""

import streamlit as st
from datetime import datetime
from rag_engine import RAGEngine, ChatSession, ENABLE_SESSION_HISTORY

st.set_page_config(
    page_title="Newsletter RAG Bot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""<style>
.source-card {
    background: #1e1e2e; border-left: 3px solid #7c3aed;
    border-radius: 6px; padding: 10px 14px; margin: 6px 0; font-size: 0.85rem;
}
.source-card a { color: #a78bfa; text-decoration: none; }
.source-card a:hover { text-decoration: underline; }
.source-meta { color: #9ca3af; font-size: 0.78rem; margin-top: 3px; }
.score-badge {
    display: inline-block; background: #7c3aed22; color: #a78bfa;
    border-radius: 4px; padding: 1px 6px; font-size: 0.72rem; margin-left: 6px;
}
</style>""", unsafe_allow_html=True)

# ── Engine (cached) ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG engine (first run ~2 min, subsequent ~15s)...")
def load_engine():
    return RAGEngine()

engine = load_engine()

# ── Session state ───────────────────────────────────────────────────────────────
if "session" not in st.session_state:
    st.session_state.session = engine.new_session()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_hits" not in st.session_state:
    st.session_state.last_hits = []

# Load shared session from URL param (runs once per browser session)
if ENABLE_SESSION_HISTORY and "url_session_checked" not in st.session_state:
    st.session_state.url_session_checked = True
    shared_id = st.query_params.get("session")
    if shared_id:
        loaded = engine.load_session(shared_id)
        if loaded:
            st.session_state.session = loaded
            st.session_state.messages = [
                {"role": m["role"], "content": m["content"]}
                for m in loaded.messages
            ]

def _load_session(session_id: str):
    loaded = engine.load_session(session_id)
    if loaded:
        st.session_state.session = loaded
        st.session_state.messages = [
            {"role": m["role"], "content": m["content"]}
            for m in loaded.messages
        ]
        st.session_state.last_hits = []

def _new_session():
    st.session_state.session = engine.new_session()
    st.session_state.messages = []
    st.session_state.last_hits = []

def _fmt_dt(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return dt.strftime("%-d %b %H:%M")
    except Exception:
        return iso[:16]

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 RAG Bot")
    st.caption("Lenny's · Nate's · Aakash G's")

    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        _new_session()
        st.rerun()

    sessions = engine.list_sessions()
    if sessions:
        st.divider()
        st.markdown("**Recent Chats**")
        current_id = st.session_state.session.id
        for s in sessions:
            is_current = s["id"] == current_id
            label = ("▶ " if is_current else "") + s["title"][:40]
            tip = f"{_fmt_dt(s['updated'])} · {s['count']} msgs"
            btn_type = "primary" if is_current else "secondary"
            if st.button(label, key=f"sess_{s['id']}", help=tip,
                         use_container_width=True, type=btn_type):
                if not is_current:
                    _load_session(s["id"])
                    st.rerun()

    st.divider()

    all_sources = engine.get_sources_list()
    st.subheader("Filter by Source")
    selected_sources = [s for s in all_sources if st.checkbox(s, value=True, key=f"src_{s}")]

    st.subheader("Filter by Date")
    c1, c2 = st.columns(2)
    date_from = c1.text_input("From", placeholder="2024-01-01")
    date_to   = c2.text_input("To",   placeholder="2026-12-31")

    st.divider()
    st.subheader("Settings")
    show_sources = st.toggle("Show source excerpts", value=True)
    top_k_label  = st.slider("Sources to cite", 3, 10, 6)
    use_hyde     = st.toggle("HyDE (smarter search)", value=True,
                             help="Hypothetical Document Embedding — improves recall on vague questions. Adds ~0.5s.")
    agentic      = st.toggle("Agentic RAG", value=True,
                             help="Classifies query type and uses adaptive multi-step retrieval. Best for complex/comparative questions.")

    st.divider()

    # Share current chat
    if ENABLE_SESSION_HISTORY and st.button("📤 Share this chat", use_container_width=True):
        session = st.session_state.session
        engine.save_session(session)
        st.query_params["session"] = session.id
        st.success("URL updated — copy it from your browser's address bar to share.")

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_hits = []
        st.session_state.session.messages = []
        engine.save_session(st.session_state.session)
        st.rerun()

    st.divider()
    st.caption(f"**{engine.chunk_count():,}** chunks indexed")
    st.caption("Hybrid BM25 + Vector · HyDE · Cross-encoder · DeepSeek V3")

    # Admin panel
    with st.expander("⚙️ Admin"):
        st.caption("Rebuilds search indices from HF Hub. Use after uploading new newsletter data.")
        if st.button("🔄 Rebuild Index", use_container_width=True):
            with st.spinner("Downloading & rebuilding indices (~45s)..."):
                engine.rebuild_index()
            st.cache_resource.clear()
            st.success("Index rebuilt. Reloading...")
            st.rerun()

# ── Main ─────────────────────────────────────────────────────────────────────────
st.title("📚 Newsletter & Podcast RAG Bot")
st.caption(
    "Ask anything across Lenny's Newsletter/Podcast, Nate's Newsletter, and Aakash G's Newsletter. "
    "Powered by hybrid search, HyDE, cross-encoder reranking, and DeepSeek V3."
)

# ── Chat history ─────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Example prompts ──────────────────────────────────────────────────────────────
examples = [
    "What are the best strategies for product-led growth?",
    "Compare Lenny's and Nate's advice on hiring",
    "How should PMs think about AI features in products?",
    "What does Lenny say about pricing strategy?",
    "Summarize key retention insights across all sources",
]

with st.expander("💡 Example questions", expanded=len(st.session_state.messages) == 0):
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state._prefill = ex
            st.rerun()

prompt = st.chat_input("Ask anything about the newsletters and podcasts...")

if hasattr(st.session_state, "_prefill") and st.session_state._prefill:
    prompt = st.session_state._prefill
    del st.session_state._prefill

# ── Query handling ────────────────────────────────────────────────────────────────
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]
        active_sources = selected_sources if selected_sources else None

        # Query classification
        query_meta = None
        if agentic:
            with st.spinner("Classifying query..."):
                query_meta = engine.classify_query(prompt)

        # Spinner label by query type
        type_labels = {
            "comparative": "Comparative retrieval → Reranking...",
            "exploratory": "Multi-angle retrieval → Reranking...",
            "complex":     "Sub-query decomposition → Reranking...",
        }
        spinner_label = type_labels.get(
            getattr(query_meta, "type", "simple"),
            "HyDE → Hybrid search → Reranking..." if use_hyde else "Hybrid search → Reranking...",
        )

        with st.spinner(spinner_label):
            token_stream, hits, query_meta = engine.stream_query(
                question=prompt,
                chat_history=history,
                sources=active_sources,
                date_from=date_from.strip(),
                date_to=date_to.strip(),
                use_hyde=use_hyde,
                query_meta=query_meta,
            )

        # Query type indicator (non-simple only)
        if agentic and query_meta.type != "simple":
            badge_colors = {
                "comparative": "#2563eb",
                "exploratory": "#059669",
                "complex":     "#dc2626",
            }
            color = badge_colors.get(query_meta.type, "#6b7280")
            n_passes = len(query_meta.retrieval_steps)
            st.markdown(
                f'<span style="background:{color};color:white;border-radius:4px;'
                f'padding:2px 8px;font-size:0.72rem;font-weight:600;">'
                f'{query_meta.type} · {n_passes} retrieval pass{"es" if n_passes != 1 else ""}</span>',
                unsafe_allow_html=True,
            )

        answer = st.write_stream(token_stream)

        # Source cards
        if show_sources and hits:
            st.divider()
            st.markdown(f"**{len(hits)} sources retrieved:**")
            for i, h in enumerate(hits[:top_k_label], 1):
                label = h.source + (f" · {h.sub_source}" if h.sub_source else "")
                score_str = f"{h.score:.2f}" if h.score <= 1.0 else f"{h.score:.1f}"
                title_html = (
                    f'<a href="{h.url}" target="_blank">{h.title or h.filename}</a>'
                    if h.url else (h.title or h.filename)
                )
                section_html = (
                    f"<br><span style='color:#6b7280'>Section: {h.section}</span>"
                    if h.section else ""
                )
                st.markdown(
                    f"""<div class="source-card">
                    <strong>[{i}]</strong> {title_html}
                    <span class="score-badge">score: {score_str}</span>
                    <div class="source-meta">{label} &nbsp;·&nbsp; {h.date}{section_html}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
                with st.expander(f"View excerpt [{i}]", expanded=False):
                    st.markdown(h.text[:800] + ("…" if len(h.text) > 800 else ""))

        st.session_state.last_hits = hits

    st.session_state.messages.append({"role": "assistant", "content": answer})

    # ── Persist session ────────────────────────────────────────────────────────
    session = st.session_state.session
    if session.title == "New Chat" and prompt:
        session.title = prompt[:60]

    session.messages.append({
        "role": "user",
        "content": prompt,
        "query_type": query_meta.type if query_meta else "",
    })
    session.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": [
            {"title": h.title, "url": h.url, "source": h.source, "date": h.date, "score": h.score}
            for h in hits
        ],
    })
    engine.save_session(session)
