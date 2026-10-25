"""
Agentic RAG engine — v2
Query type: simple | comparative | exploratory | complex
Strategy: single-pass | entity retrieval | multi-angle | sub-query decomposition
Persistence: /data/chat_sessions/ (HF Spaces) or ./chat_sessions/ (local)
"""

import os, re, time, pickle, json, uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Generator

import numpy as np
import torch
import faiss
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()

IS_HF_SPACE = bool(os.getenv("SPACE_ID"))
DATA_ROOT = Path("/data" if IS_HF_SPACE else ".")
SESSIONS_DIR = DATA_ROOT / "chat_sessions"
# Shared persistence requires external access control and a trusted single user.
# Keep disabled until authenticated ownership checks exist for multi-user hosting.
ENABLE_SESSION_HISTORY = os.getenv("RAG_ENABLE_SESSION_HISTORY", "false").lower() == "true"

def _session_path(session_id: str) -> Path:
    # Reject absolute paths, separators, traversal, and non-canonical UUID spellings.
    parsed = uuid.UUID(session_id)
    if str(parsed) != session_id:
        raise ValueError("Invalid session ID")
    path = SESSIONS_DIR / f"{session_id}.json"
    if path.resolve().parent != SESSIONS_DIR.resolve():
        raise ValueError("Session path escapes the session directory")
    return path


FAISS_INDEX_PATH = str(DATA_ROOT / "faiss.index")
BM25_CACHE_PATH  = str(DATA_ROOT / "bm25_cache.pkl")
META_CACHE_PATH  = str(DATA_ROOT / "metadata.pkl")
CHROMA_DB_PATH   = os.getenv("CHROMA_DB_PATH", "./chroma_db")
HF_DATASET_REPO  = os.getenv("HF_DATASET_REPO", "your-hf-username/newsletter-rag-data")

EMBED_MODEL    = "BAAI/bge-small-en-v1.5"
RERANK_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RETRIEVE = 30
TOP_K_RERANK   = 8
RRF_K          = 60
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ── Prompts ───────────────────────────────────────────────────────────────────

CLASSIFY_PROMPT = """\
Classify this search query for a newsletter/podcast RAG system. Return ONLY valid JSON with no markdown fences.

Query: {query}

{{
  "type": "<simple|comparative|exploratory|complex>",
  "entities": ["<entity1>", "<entity2>"],
  "sub_queries": ["<focused sub-question 1>", "<focused sub-question 2>"],
  "step_back": "<broader version of the question>"
}}

Types:
- simple: direct fact lookup, quote, definition ("Who is X?", "What is Y?", "What did Z say about W?")
- comparative: comparing 2+ entities ("X vs Y", "Compare A and B", "X or Y?")
- exploratory: broad topic ("Best practices for X", "Tell me about Y", "Summary of Z")
- complex: multi-hop reasoning, cross-source synthesis ("How does X relate to Y in context of Z?")

For simple: entities=[], sub_queries=[], step_back=""
For comparative: fill entities (max 3), sub_queries=[]
For exploratory/complex: fill sub_queries (max 3), entities=[]
Always fill step_back for exploratory/complex."""

HYDE_SYSTEM = (
    "You are a product management and startup expert. "
    "Write a 2-3 sentence answer to the question as if drawn from a newsletter or podcast. "
    "Be specific and dense with domain terminology. For semantic search purposes only."
)

SYSTEM_PROMPT = """\
You are a world-class research analyst with access to newsletters and podcasts on product management, AI, startups, and growth — including Lenny's Newsletter & Podcast, Nate's Newsletter, and Aakash G's Newsletter.

Generate GREAT INSIGHTS, not just summaries:

**For simple/factual questions** — be precise, cite sources, include direct quotes when available.
**For comparative questions** — compare perspectives side-by-side, highlight agreements AND contradictions, give a synthesis.
**For exploratory questions** — structure with clear sections, surface patterns across sources, highlight actionable takeaways.
**For complex questions** — build reasoning step by step, connect cross-source insights, surface non-obvious connections.

Always:
- Name specific authors, episodes, article titles when known
- Cite inline as [Author/Publication, Date]
- Ground every claim in the provided context — never invent facts
- End with a **## Sources** section listing all cited sources"""

# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    chunk_id: str
    text: str
    title: str
    source: str
    sub_source: str
    date: str
    url: str
    filename: str
    section: str
    score: float


@dataclass
class QueryMeta:
    type: str = "simple"
    entities: list = field(default_factory=list)
    sub_queries: list = field(default_factory=list)
    step_back: str = ""
    retrieval_steps: list = field(default_factory=list)


@dataclass
class ChatSession:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = "New Chat"
    created: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    messages: list = field(default_factory=list)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _get_device() -> str:
    if torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return "cuda"
    return "cpu"


def _tokenize(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text.lower()).split()


# ── Engine ────────────────────────────────────────────────────────────────────

class RAGEngine:
    def __init__(self):
        self.device = _get_device()
        print(f"Mode: {'HF Spaces' if IS_HF_SPACE else 'Local'} | Device: {self.device}")

        print("Loading embedding model...")
        self.embed_model = SentenceTransformer(EMBED_MODEL, device=self.device)
        self.embed_model.max_seq_length = 512

        print("Loading reranker...")
        self.reranker = CrossEncoder(RERANK_MODEL, max_length=512, device=self.device)

        self.llm = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        )

        if IS_HF_SPACE:
            self._init_cloud()
        else:
            self._init_local()

        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Local init (ChromaDB) ─────────────────────────────────────────────────

    def _init_local(self):
        import chromadb
        from chromadb.config import Settings
        print("Connecting to ChromaDB...")
        client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = client.get_collection("rag_newsletter")
        print(f"Connected. {self.collection.count():,} chunks indexed.")
        self._load_or_build_bm25_local()

    def _load_or_build_bm25_local(self):
        local_bm25 = "./bm25_cache.pkl"
        if os.path.exists(local_bm25):
            print("Loading BM25 from cache...")
            with open(local_bm25, "rb") as f:
                cache = pickle.load(f)
            self.bm25 = cache["bm25"]
            self._bm25_ids = cache["ids"]
            self._id_to_meta = cache["metas"]
            self._id_to_doc = cache["docs"]
            print(f"BM25 loaded: {len(self._bm25_ids):,} docs")
        else:
            self._build_bm25_from_chroma()

    def _build_bm25_from_chroma(self):
        print("Building BM25 from ChromaDB...")
        all_data = self.collection.get(include=["documents", "metadatas"])
        ids = all_data["ids"]
        self._bm25_ids = ids
        self._id_to_doc = dict(zip(ids, all_data["documents"]))
        self._id_to_meta = dict(zip(ids, all_data["metadatas"]))
        self.bm25 = BM25Okapi([_tokenize(d) for d in all_data["documents"]])
        with open("./bm25_cache.pkl", "wb") as f:
            pickle.dump({"bm25": self.bm25, "ids": ids,
                         "metas": self._id_to_meta, "docs": self._id_to_doc}, f)

    # ── Cloud init (FAISS + HF) ────────────────────────────────────────────────

    def _init_cloud(self):
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        if (os.path.exists(FAISS_INDEX_PATH) and
                os.path.exists(BM25_CACHE_PATH) and
                os.path.exists(META_CACHE_PATH)):
            print("Loading indices from persistent storage...")
            self._load_cloud_indices()
        elif self._download_prebuilt_indices():
            pass  # loaded inside the method
        else:
            print("Falling back: building indices from parquet...")
            self._build_cloud_indices()

    def _download_prebuilt_indices(self) -> bool:
        """Download pre-built FAISS/BM25/metadata from HF Hub → /data/. ~45s."""
        import shutil
        from huggingface_hub import hf_hub_download
        try:
            hf_token = os.getenv("HUGGINGFACE_TOKEN")
            files = [
                ("indices/faiss.index",   FAISS_INDEX_PATH),
                ("indices/bm25_cache.pkl", BM25_CACHE_PATH),
                ("indices/metadata.pkl",  META_CACHE_PATH),
            ]
            for remote, dest in files:
                print(f"  Downloading {remote}...")
                cached = hf_hub_download(
                    repo_id=HF_DATASET_REPO, filename=remote,
                    repo_type="dataset", token=hf_token,
                )
                shutil.copy(cached, dest)
            self._load_cloud_indices()
            return True
        except Exception as e:
            print(f"Pre-built download failed ({e}), will build from parquet.")
            return False

    def _load_cloud_indices(self):
        self.faiss_index = faiss.read_index(FAISS_INDEX_PATH)
        with open(BM25_CACHE_PATH, "rb") as f:
            d = pickle.load(f)
        self.bm25 = d["bm25"]
        self._bm25_ids = d["ids"]
        with open(META_CACHE_PATH, "rb") as f:
            d = pickle.load(f)
        self._id_to_meta = d["metas"]
        self._id_to_doc = d["docs"]
        print(f"Loaded {len(self._bm25_ids):,} chunks.")

    def _build_cloud_indices(self):
        import pandas as pd
        from huggingface_hub import hf_hub_download
        hf_token = os.getenv("HUGGINGFACE_TOKEN")
        print("Downloading embeddings parquet from HF Hub...")
        parquet_path = hf_hub_download(
            repo_id=HF_DATASET_REPO, filename="embeddings.parquet",
            repo_type="dataset", token=hf_token,
        )
        df = pd.read_parquet(parquet_path)
        print(f"Loaded {len(df):,} chunks from parquet.")

        embeddings = np.array(df["embedding"].tolist(), dtype=np.float32)
        faiss.normalize_L2(embeddings)
        self.faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        self.faiss_index.add(embeddings)

        ids = df["id"].tolist()
        self._bm25_ids = ids
        self._id_to_doc = dict(zip(ids, df["text"].tolist()))
        self._id_to_meta = {
            row["id"]: {k: row[k] for k in ("source", "sub_source", "date", "url", "title", "filename", "section")}
            for _, row in df.iterrows()
        }
        print("Building BM25...")
        self.bm25 = BM25Okapi([_tokenize(d) for d in df["text"].tolist()])

        print("Saving indices to persistent storage...")
        faiss.write_index(self.faiss_index, FAISS_INDEX_PATH)
        with open(BM25_CACHE_PATH, "wb") as f:
            pickle.dump({"bm25": self.bm25, "ids": ids}, f)
        with open(META_CACHE_PATH, "wb") as f:
            pickle.dump({"metas": self._id_to_meta, "docs": self._id_to_doc}, f)
        print("Indices saved. Future restarts will load instantly.")

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _embed(self, text: str) -> np.ndarray:
        return self.embed_model.encode(text, normalize_embeddings=True)

    def _embed_query(self, query: str) -> np.ndarray:
        return self._embed(f"Represent this sentence for searching relevant passages: {query}")

    def _hyde_vec(self, query: str) -> np.ndarray:
        try:
            resp = self.llm.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "system", "content": HYDE_SYSTEM},
                           {"role": "user", "content": query}],
                temperature=0.1, max_tokens=120,
            )
            hyp = resp.choices[0].message.content.strip()
            hyp_vec = self._embed(hyp)
            q_vec = self._embed_query(query)
            avg = (q_vec + hyp_vec) / 2.0
            return avg / np.linalg.norm(avg)
        except Exception:
            return self._embed_query(query)

    # ── Query classification ──────────────────────────────────────────────────

    def classify_query(self, query: str) -> QueryMeta:
        try:
            resp = self.llm.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(query=query)}],
                temperature=0.1, max_tokens=250,
            )
            raw = resp.choices[0].message.content.strip()
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = re.sub(r"```[a-z]*\n?", "", raw).strip().rstrip("`").strip()
            data = json.loads(raw)
            return QueryMeta(
                type=data.get("type", "simple"),
                entities=data.get("entities", []),
                sub_queries=data.get("sub_queries", []),
                step_back=data.get("step_back", ""),
            )
        except Exception as e:
            print(f"classify_query failed: {e}")
            return QueryMeta(type="simple")

    # ── Search primitives ─────────────────────────────────────────────────────

    def _vector_search(self, qvec: np.ndarray, n: int) -> list[str]:
        if IS_HF_SPACE:
            q = np.array([qvec], dtype=np.float32)
            faiss.normalize_L2(q)
            _, indices = self.faiss_index.search(q, n)
            return [self._bm25_ids[i] for i in indices[0] if i >= 0]
        else:
            for attempt in range(3):
                try:
                    results = self.collection.query(
                        query_embeddings=[qvec.tolist()],
                        n_results=min(n, self.collection.count()),
                        include=["metadatas"],
                    )
                    return results["ids"][0]
                except Exception:
                    if attempt == 2: raise
                    time.sleep(1)
            return []

    def _bm25_search(self, query: str, n: int) -> list[str]:
        scores = self.bm25.get_scores(_tokenize(query))
        return [self._bm25_ids[i] for i in scores.argsort()[::-1][:n]]

    def _rrf(self, *ranked_lists: list[str], k: int = RRF_K) -> list[str]:
        scores: dict[str, float] = {}
        for ranked in ranked_lists:
            for rank, id_ in enumerate(ranked):
                scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores, key=scores.__getitem__, reverse=True)

    # ── Single-query retrieval pass ───────────────────────────────────────────

    def _retrieve_for_query(self, query: str, use_hyde: bool = True) -> tuple[list[str], list[str]]:
        qvec = self._hyde_vec(query) if use_hyde else self._embed_query(query)
        return self._vector_search(qvec, TOP_K_RETRIEVE), self._bm25_search(query, TOP_K_RETRIEVE)

    # ── Adaptive multi-strategy retrieval ─────────────────────────────────────

    def retrieve(
        self,
        query: str,
        meta: QueryMeta,
        sources: list[str] | None = None,
        date_from: str = "",
        date_to: str = "",
        use_hyde: bool = True,
    ) -> list[SearchResult]:
        all_ranked: list[list[str]] = []
        steps: list[str] = []

        if meta.type == "comparative" and meta.entities:
            # Separate retrieval per entity + original query
            for entity in meta.entities[:3]:
                focused = f"{query} — specifically about {entity}"
                v, b = self._retrieve_for_query(focused, use_hyde)
                all_ranked.extend([v, b])
                steps.append(f"Entity: {entity}")
            v, b = self._retrieve_for_query(query, use_hyde=False)
            all_ranked.extend([v, b])
            steps.append("Combined view")

        elif meta.type in ("exploratory", "complex"):
            # Original query
            v, b = self._retrieve_for_query(query, use_hyde)
            all_ranked.extend([v, b])
            steps.append(f"Main: {query[:50]}")
            # Sub-questions
            for sq in meta.sub_queries[:3]:
                v, b = self._retrieve_for_query(sq, use_hyde)
                all_ranked.extend([v, b])
                steps.append(f"Sub: {sq[:50]}")
            # Step-back broadening
            if meta.step_back:
                v, b = self._retrieve_for_query(meta.step_back, use_hyde=False)
                all_ranked.extend([v, b])
                steps.append(f"Broad: {meta.step_back[:50]}")

        else:  # simple / fallback
            v, b = self._retrieve_for_query(query, use_hyde)
            all_ranked.extend([v, b])
            steps.append("Single pass")

        meta.retrieval_steps = steps
        fused_ids = self._rrf(*all_ranked)

        hits: list[SearchResult] = []
        seen: set[str] = set()
        for id_ in fused_ids:
            if id_ in seen:
                continue
            seen.add(id_)
            m = self._id_to_meta.get(id_)
            doc = self._id_to_doc.get(id_)
            if not m or not doc:
                continue
            src = m.get("source", "")
            date = m.get("date", "")
            if sources and src not in sources: continue
            if date_from and date and date < date_from: continue
            if date_to and date and date > date_to: continue
            hits.append(SearchResult(
                chunk_id=id_, text=doc, title=m.get("title", ""),
                source=src, sub_source=m.get("sub_source", ""),
                date=date, url=m.get("url", ""),
                filename=m.get("filename", ""), section=m.get("section", ""),
                score=0.0,
            ))
            if len(hits) >= TOP_K_RETRIEVE:
                break
        return hits

    # ── Rerank ────────────────────────────────────────────────────────────────

    def rerank(self, query: str, hits: list[SearchResult]) -> list[SearchResult]:
        if not hits:
            return hits
        scores = self.reranker.predict([(query, h.text) for h in hits])
        for h, s in zip(hits, scores):
            h.score = float(s)
        return sorted(hits, key=lambda x: x.score, reverse=True)[:TOP_K_RERANK]

    # ── Generation ────────────────────────────────────────────────────────────

    def _build_context(self, hits: list[SearchResult]) -> str:
        parts = []
        for i, h in enumerate(hits, 1):
            label = h.source + (f" ({h.sub_source})" if h.sub_source else "")
            header = f"[{i}] {h.title} | {label} | {h.date}"
            if h.url: header += f" | {h.url}"
            if h.section: header += f"\nSection: {h.section}"
            parts.append(f"{header}\n\n{h.text}")
        return "\n\n---\n\n".join(parts)

    def stream_query(
        self,
        question: str,
        chat_history: list[dict] | None = None,
        sources: list[str] | None = None,
        date_from: str = "",
        date_to: str = "",
        use_hyde: bool = True,
        query_meta: QueryMeta | None = None,
    ) -> tuple[Generator[str, None, None], list[SearchResult], QueryMeta]:
        if query_meta is None:
            query_meta = self.classify_query(question)

        hits = self.retrieve(question, query_meta, sources=sources,
                             date_from=date_from, date_to=date_to, use_hyde=use_hyde)
        top_hits = self.rerank(question, hits)
        context = self._build_context(top_hits)

        type_hint = {
            "comparative": "\n\nThis is a COMPARATIVE question. Compare entities directly, highlight agreements and contradictions, give your synthesis.",
            "exploratory": "\n\nThis is an EXPLORATORY question. Structure with clear sections, surface patterns, highlight actionable takeaways.",
            "complex": "\n\nThis is a COMPLEX question. Build your reasoning step by step, connect cross-source insights.",
        }.get(query_meta.type, "")

        user_msg = (
            f"Use the following excerpts to answer the question. "
            f"Cite sources inline as [Source, Date].{type_hint}\n\n"
            f"=== CONTEXT ===\n{context}\n\n"
            f"=== QUESTION ===\n{question}"
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if chat_history:
            messages.extend(chat_history[-6:])
        messages.append({"role": "user", "content": user_msg})

        stream = self.llm.chat.completions.create(
            model=DEEPSEEK_MODEL, messages=messages,
            temperature=0.2, max_tokens=2000, stream=True,
        )

        def token_gen():
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        return token_gen(), top_hits, query_meta

    # ── Session management ────────────────────────────────────────────────────

    def list_sessions(self) -> list[dict]:
        if not ENABLE_SESSION_HISTORY:
            return []
        sessions = []
        try:
            for path in sorted(SESSIONS_DIR.glob("*.json"),
                                key=lambda p: p.stat().st_mtime, reverse=True)[:20]:
                try:
                    if _session_path(path.stem) != path:
                        continue
                    with open(path) as f:
                        s = json.load(f)
                    if not isinstance(s, dict) or s.get("id") != path.stem:
                        continue
                    sessions.append({
                        "id": s["id"],
                        "title": s.get("title", "Untitled"),
                        "updated": s.get("updated", ""),
                        "count": len(s.get("messages", [])),
                    })
                except Exception:
                    pass
        except Exception:
            pass
        return sessions

    def load_session(self, session_id: str) -> ChatSession | None:
        if not ENABLE_SESSION_HISTORY:
            return None
        try:
            path = _session_path(session_id)
        except (ValueError, TypeError, AttributeError):
            return None
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("id") != session_id:
            return None
        if not isinstance(data.get("messages", []), list):
            return None
        return ChatSession(
            id=data["id"],
            title=data.get("title", "Untitled"),
            created=data.get("created", ""),
            updated=data.get("updated", ""),
            messages=data.get("messages", []),
        )

    def save_session(self, session: ChatSession) -> None:
        if not ENABLE_SESSION_HISTORY:
            return
        path = _session_path(session.id)
        session.updated = datetime.utcnow().isoformat()
        with open(path, "w") as f:
            json.dump({
                "id": session.id,
                "title": session.title,
                "created": session.created,
                "updated": session.updated,
                "messages": session.messages,
            }, f, indent=2)

    def new_session(self) -> ChatSession:
        return ChatSession()

    # ── Misc ──────────────────────────────────────────────────────────────────

    def rebuild_index(self) -> None:
        """Delete cached indices and re-download pre-built from HF Hub."""
        for p in [FAISS_INDEX_PATH, BM25_CACHE_PATH, META_CACHE_PATH]:
            if os.path.exists(p):
                os.remove(p)
                print(f"Removed {p}")
        self._init_cloud()

    def get_sources_list(self) -> list[str]:
        return sorted({
            m.get("source", "") for m in self._id_to_meta.values() if m.get("source")
        })

    def chunk_count(self) -> int:
        return len(self._bm25_ids)
