---
title: Newsletter RAG Bot
emoji: 📚
colorFrom: purple
colorTo: blue
sdk: docker
pinned: true
---

<div align="center">

# 📚 Newsletter RAG Bot

**Query, brainstorm, and extract insights from newsletters you've subscribed to — all in one place.**

*A personal knowledge retrieval system. Not a content distribution tool.*

</div>

---

## 🧠 The Problem This Solves

I spend a lot of time reading newsletters on product management, AI, startups, and growth. Over time the knowledge compounds — but **retrieving it when you actually need it is painfully hard**:

- You remember reading something about *pricing strategy* but can't find which issue
- You want to *validate an idea* against what experts have said across dozens of articles
- You want to *compare perspectives* from multiple authors on the same topic
- You want to *brainstorm* using everything you've learned — not just what you can remember in the moment

This idea came from seeing how [Twitter/X's Grok](https://x.com/i/grok) lets you query and brainstorm from your own bookmarks. **LinkedIn and Substack have no equivalent feature.** So I built one for the newsletters I find most insightful.

---

## 💡 Why Not ChatGPT / Gemini Gems / Custom GPTs?

| Tool | Limitation |
|------|-----------|
| Custom GPT (OpenAI) | File upload cap — cannot index 1,200+ articles at once |
| Gemini Gems | Same constraint — context window and file count limits |
| NotebookLM | Works well for a handful of docs; breaks down at 1,200+ |
| **This RAG bot** | Indexes all 1,212 files, 31,962 chunks, full hybrid search |

---

## 📰 Data Sources

| Newsletter | Author | Topics |
|-----------|--------|--------|
| **Lenny's Newsletter & Podcast** | Lenny Rachitsky | Product management, growth, careers |
| **Nate's Newsletter** | Nate | AI, startups, product strategy |
| **Aakash G's Newsletter** | Aakash Gupta | AI products, consumer apps, mental models |

**Total indexed: 1,212 articles & podcast transcripts → 31,962 searchable chunks**

---

## 🔒 The Full Pipeline — Subscription Required at Every Step

This system is deliberately designed so that **only subscribers can run it**. It is not possible to use this tool to access content you haven't paid for. Here is the complete flow:

```
Step 1 — Subscribe
  └─► Pay for the newsletter on Substack or the author's site
      (Lenny's, Nate's, Aakash G's, etc.)

Step 2 — Download your own content
  └─► Use: github.com/Karthikram398/Substack-downloader
      ├─ Authenticates with YOUR Substack login via Playwright
      ├─ Can only access posts your account has permission to read
      ├─ Cannot bypass paywalls — technically impossible
      └─ Downloads markdown files to your local machine only

Step 3 — Ingest & index locally
  └─► python ingest.py
      └─ Parses your local markdown files → embeds → ChromaDB

Step 4 — Export to your private HuggingFace dataset
  └─► python export_to_hf.py
      └─ Uploads to YOUR private HF dataset repo — not shared publicly

Step 5 — Deploy your own Space
  └─► Your own HuggingFace Space with your own API keys
      └─ Only you (or who you give access to) can use it
```

**The downloader is the enforcement mechanism:** it uses Playwright browser automation to log in to Substack with your credentials. It downloads exactly and only what your subscription entitles you to — the same content you see when logged in to Substack in your browser. If you're not subscribed, the tool cannot access the post. There is no workaround.

---

## ⚙️ How It Works (Technical)

```
User Question
      │
      ▼
┌─────────────────────────────────────────────────────┐
│  Query Classifier (DeepSeek)                         │
│                                                       │
│  simple      → "What did Lenny say about pricing?"   │
│  comparative → "Compare X vs Y"                      │
│  exploratory → "Best practices for retention"        │
│  complex     → "How does X affect Y given Z?"        │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────┐
│  Adaptive Retrieval Strategy                          │
│                                                       │
│  simple      → single HyDE pass                      │
│  comparative → separate retrieval per entity         │
│  exploratory → original + sub-questions + step-back  │
│  complex     → decompose into sub-queries, retrieve  │
│                each independently, merge             │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌──────────────────┐    ┌──────────────────┐
│  Vector Search   │    │   BM25 Keyword   │
│  (FAISS + BGE)   │    │   Search         │
└────────┬─────────┘    └────────┬─────────┘
         └──────────┬────────────┘
                    ▼
         ┌──────────────────┐
         │  RRF Fusion      │  ← Reciprocal Rank Fusion
         │  (top-30 merged) │
         └────────┬─────────┘
                  ▼
         ┌──────────────────┐
         │  Cross-Encoder   │  ← ms-marco-MiniLM-L-6-v2
         │  Rerank (top-8)  │
         └────────┬─────────┘
                  ▼
         ┌──────────────────┐
         │  DeepSeek V3     │  ← Streaming with citations
         │  Generation      │
         └────────┬─────────┘
                  ▼
         Answer + Source Cards
```

### Key Techniques

| Technique | What It Does | Why It Matters |
|-----------|-------------|----------------|
| **HyDE** | Generates a hypothetical answer, embeds it, averages with query vector | Improves recall for vague or conceptual questions |
| **Hybrid Search** | BM25 (keyword) + FAISS (semantic) in parallel | Each catches what the other misses |
| **RRF** | Reciprocal Rank Fusion — merges two ranked lists | Robust fusion without needing score normalisation |
| **Cross-Encoder Rerank** | Scores every (query, chunk) pair directly | More precise than cosine similarity alone |
| **Agentic Query Classification** | Routes each question to the right retrieval strategy | Comparative questions need different handling than factual ones |
| **Persistent Sessions** | Optional disk history, disabled by default | Trusted single-user deployments may explicitly enable it |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Embeddings** | `BAAI/bge-small-en-v1.5` (384-dim, runs locally) |
| **Vector Store** | FAISS IndexFlatIP (cloud) / ChromaDB (local dev) |
| **Keyword Search** | BM25Okapi via `rank-bm25` |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **LLM** | DeepSeek V3 (`deepseek-chat`) — streaming |
| **Index Storage** | HuggingFace Dataset (embeddings + pre-built indices) |
| **Persistent Storage** | HuggingFace Spaces Pro `/data/` (50 GB) |
| **UI** | Streamlit |
| **Deployment** | HuggingFace Spaces (Docker) |

---

## 🚀 Self-Hosting Guide

### Prerequisites

- Paid subscriptions to the newsletters you want to index
- Python 3.11+
- A [DeepSeek API key](https://platform.deepseek.com/) (~$0.001 per query)
- A [HuggingFace account](https://huggingface.co/) with a write-access token

### Step 1 — Clone & configure

```bash
git clone https://github.com/Karthikram398/newsletter-rag-bot.git
cd newsletter-rag-bot

cp .env.example .env
# Edit .env and fill in your API keys
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt        # local dev (includes ChromaDB)
# or
pip install -r requirements_hf.txt     # HF Spaces (FAISS, no ChromaDB)
```

### Step 3 — Download your newsletter content

Use [Substack-downloader](https://github.com/Karthikram398/Substack-downloader) to download newsletters you are subscribed to:

```bash
# The downloader logs in with your Substack credentials via Playwright
# It can only access posts your account is entitled to read
python login.py                        # authenticate once
python download.py --url https://your-newsletter.substack.com
```

Downloaded markdown files will be organised into folders by domain name. Place these folders in the project root and update `SOURCE_MAP` in `ingest.py` to match your folder names:

```python
SOURCE_MAP = {
    "your-newsletter.substack.com": "Your Newsletter Name",
    "another-newsletter.substack.com": "Another Newsletter",
}
```

### Step 4 — Ingest and index

```bash
# Parse markdown → chunk → embed → ChromaDB
python ingest.py

# Export ChromaDB → parquet → upload to your HF dataset
python export_to_hf.py

# Pre-build FAISS + BM25 indices → upload to HF Hub (speeds up cold start)
python build_and_upload_indices.py
```

### Step 5 — Run locally

```bash
streamlit run app.py
# Open http://localhost:8501
```

### Step 6 — Deploy to HuggingFace Spaces

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) — choose **Docker** SDK
2. Set the following Space secrets (Settings → Variables and secrets):

| Secret | Value |
|--------|-------|
| `DEEPSEEK_API_KEY` | Your DeepSeek key |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com/v1` |
| `DEEPSEEK_MODEL` | `deepseek-chat` |
| `HUGGINGFACE_TOKEN` | Your HF token |
| `HF_DATASET_REPO` | `your-username/your-dataset-repo` |
| `SPACE_ID` | `your-username/your-space-name` |

3. Push `Dockerfile`, `app.py`, `rag_engine.py`, and `requirements.txt` to your Space repo

---

## 📁 Repository Structure

```
newsletter-rag-bot/
│
├── app.py                      # Streamlit UI — chat, session management, source cards
├── rag_engine.py               # Agentic RAG engine — query classification, retrieval, generation
├── ingest.py                   # Ingestion pipeline — parse markdown → chunk → embed → ChromaDB
├── export_to_hf.py             # Export ChromaDB → parquet → upload to your HF dataset
├── build_and_upload_indices.py # Pre-build FAISS/BM25 indices, upload to HF Hub
│
├── Dockerfile                  # HuggingFace Spaces Docker config
├── requirements.txt            # Local dev dependencies (includes ChromaDB)
├── requirements_hf.txt         # HF Spaces dependencies (FAISS only, no ChromaDB)
├── .env.example                # Template for environment variables
└── .gitignore                  # Excludes .env, data files, large binaries
```

> **Note:** Raw newsletter files, embeddings, and API keys are **not** included in this repository. All content stays on your local machine or in your own private HuggingFace dataset.

---

## ⚖️ Legal & Ethical Position

**This is a personal knowledge retrieval tool, not a content distribution system.**

### Why this is not piracy

1. **Subscription is a hard requirement at the download step.** The [Substack-downloader](https://github.com/Karthikram398/Substack-downloader) authenticates using your own Substack login via Playwright. It downloads exactly what your subscription entitles you to — identical to reading the post in your browser while logged in. If you are not subscribed, the tool returns no content. There is no technical workaround.

2. **All downloaded content stays private.** Files are saved only to your local machine. This repository contains zero newsletter content — only the code that processes it. Your HuggingFace dataset (where embeddings are stored) should be kept private.

3. **No redistribution.** This system is designed for one person querying their own reading history. The URL is not shared publicly. There is no multi-user access or content browsing mode.

4. **Analogous to personal use cases that are well-established:**
   - Highlighting and annotating a book you bought
   - Building a personal index over your own PDF library
   - Saving browser bookmarks and searching across them
   - Exporting your own Kindle notes for personal study

5. **The same content is accessible to me right now in my browser.** This tool changes only how I *retrieve* and *query* it — not whether I have access to it.

### If you fork this

- Only index newsletters you are personally subscribed to
- Keep your HuggingFace dataset private
- Do not share the running URL publicly
- Do not redistribute newsletter content

---

## 🙏 Acknowledgements

- [Lenny Rachitsky](https://www.lennysnewsletter.com/) — Lenny's Newsletter & Podcast
- [Nate's Newsletter](https://natesnewsletter.substack.com/)
- [Aakash Gupta](https://www.news.aakashg.com/) — Aakash G's Newsletter
- [Substack-downloader](https://github.com/Karthikram398/Substack-downloader) — tool used to archive subscribed newsletters as markdown files
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) — embedding model
- [DeepSeek](https://www.deepseek.com/) — LLM for generation
- [HuggingFace Spaces](https://huggingface.co/spaces) — hosting

## Security defaults and migration

Both upload scripts require the destination dataset to be verified private immediately before each upload. New datasets created by `export_to_hf.py` default to private. An existing public dataset is rejected; changing source code does not change an existing dataset's visibility or remove earlier copies. Review dataset access in Hugging Face before another export. Metadata indices also contain article text.

Disk chat listing, loading, saving, and URL sharing are disabled by default. Current conversation state stays within the current Streamlit browser session. Existing server-side chat files are left in place but are not exposed through these methods by default. Set `RAG_ENABLE_SESSION_HISTORY=true` only behind a verified, trusted single-user access boundary. This setting restores shared history; it does not add authentication, per-user isolation, or revocable share grants.

Enabled history accepts canonical UUID session IDs and requires the stored JSON ID to match its filename. Traversal, absolute paths, alternative UUID spellings, mismatched IDs, malformed JSON, and session symlinks escaping the session directory are rejected.

These changes need deployment to take effect in a running Space. Hosting access controls, API spending limits, exposed credentials, and prior dataset visibility still require separate review. The application loads pickle index artifacts, so the configured dataset and caches must remain trusted; this patch does not replace pickle serialization.

Offline boundary tests use synthetic data and no model downloads or subscriber content:

```bash
python -m unittest discover -s tests -p 'test_security_boundaries.py' -v
```

The tests execute the actual persistence methods and upload call paths in isolation with stub service clients. Full Streamlit or hosted deployment integration is not covered.
