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

[![Live Demo](https://img.shields.io/badge/Live%20Demo-HuggingFace%20Spaces-blue?style=for-the-badge&logo=huggingface)](https://kram398-newsletter-rag.hf.space)
[![Private Repo](https://img.shields.io/badge/Repo-Private-red?style=for-the-badge&logo=github)](https://github.com/Karthikram398/newsletter-rag-bot)

</div>

---

## 🧠 The Problem This Solves

I spend a lot of time reading newsletters on product management, AI, startups, and growth. Over time, the knowledge compounds — but **retrieving it when you actually need it is painfully hard**:

- You remember reading something about _pricing strategy_ but can't find which issue
- You want to _validate an idea_ against what experts have said across dozens of articles
- You want to _compare perspectives_ from multiple authors on the same topic
- You want to _brainstorm_ using everything you've learned — not just what you can remember

This problem inspired me after seeing [Twitter's Grok](https://x.com/i/grok) feature, which lets you query and brainstorm from your own bookmarks. **LinkedIn and Substack have no such feature.** So I built one.

---

## 💡 Why Not ChatGPT / Gemini Gems / Custom GPTs?

| Tool | Limitation |
|------|-----------|
| Custom GPT | File upload limit — cannot index 1,200+ files at once |
| Gemini Gems | Same problem — context window and file count caps |
| NotebookLM | Good for a few docs; falls apart at 1,200+ articles |
| This RAG bot | Indexes all 1,212 files, 31,962 chunks, full hybrid search |

---

## 📰 Data Sources

| Newsletter | Focus Areas | Download Method |
|-----------|------------|----------------|
| **Lenny's Newsletter & Podcast** | Product management, growth, career | Lenny's own data export |
| **Nate's Newsletter** | AI, startups, product strategy | Substack downloader — see [substack-dl](https://github.com/Karthikram398/substack-dl) |
| **Aakash G's Newsletter** | AI products, consumer apps, mental models | Substack downloader — see [substack-dl](https://github.com/Karthikram398/substack-dl) |

> **Total indexed: 1,212 articles & podcast transcripts → 31,962 searchable chunks**

All content is sourced from **newsletters I have personally, legally paid for**. See [Legal Disclaimer](#-legal-disclaimer) below.

---

## 🔗 Live Demo

**[https://kram398-newsletter-rag.hf.space](https://kram398-newsletter-rag.hf.space)**

- No login required
- First cold start takes ~45 seconds (loading pre-built indices)
- Full hybrid search + AI-synthesized answers with citations

---

## ⚙️ How It Works

```
User Question
      │
      ▼
┌─────────────────────────────────────────────────────┐
│  Query Classifier (DeepSeek)                         │
│                                                       │
│  simple      → "What did Lenny say about pricing?"   │
│  comparative → "Compare X and Y"                     │
│  exploratory → "Best practices for retention"        │
│  complex     → "How does X relate to Y given Z?"     │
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
│                for each, merge                        │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌──────────────────┐    ┌──────────────────┐
│  Vector Search   │    │   BM25 Keyword   │
│  (FAISS + BGE)   │    │   Search         │
└────────┬─────────┘    └────────┬─────────┘
         │                       │
         └──────────┬────────────┘
                    │
                    ▼
         ┌──────────────────┐
         │  RRF Fusion      │  ← Reciprocal Rank Fusion
         │  (top-30 merged) │    combines both ranked lists
         └────────┬─────────┘
                  │
                  ▼
         ┌──────────────────┐
         │  Cross-Encoder   │  ← ms-marco-MiniLM-L-6-v2
         │  Rerank          │    top-30 → top-8 most relevant
         └────────┬─────────┘
                  │
                  ▼
         ┌──────────────────┐
         │  DeepSeek V3     │  ← Streaming response
         │  Generation      │    with inline citations
         └────────┬─────────┘
                  │
                  ▼
         Answer + Source Cards
```

### Key Techniques

| Technique | What It Does | Why It Matters |
|-----------|-------------|----------------|
| **HyDE** | Generates a hypothetical answer, embeds it, averages with query vector | Dramatically improves retrieval for vague or conceptual questions |
| **Hybrid Search** | BM25 (keyword) + FAISS (semantic vector) in parallel | BM25 catches exact terms; vector catches meaning — together they're better than either alone |
| **RRF** | Reciprocal Rank Fusion — merges two ranked lists without score normalization | Robust, parameter-free way to combine results from different retrieval systems |
| **Cross-Encoder Rerank** | Scores every (query, chunk) pair directly | More accurate than embedding similarity alone; worth the compute for top-N precision |
| **Agentic Query Classification** | Routes each question to the right retrieval strategy | A comparative question needs different retrieval than a factual one |
| **Persistent Sessions** | Every conversation saved to disk on HF Spaces | Conversations survive app restarts; shareable via URL |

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
| **Persistent Storage** | HuggingFace Spaces Pro `/data/` (50GB) |
| **UI** | Streamlit |
| **Deployment** | HuggingFace Spaces (Docker) |

---

## 🚀 Self-Hosting Guide

### Prerequisites

- Python 3.11+
- A [DeepSeek API key](https://platform.deepseek.com/) (~$0.001 per query)
- A [HuggingFace account](https://huggingface.co/) with a write-access token
- Your own newsletter markdown files

### Step 1 — Clone & configure

```bash
git clone https://github.com/Karthikram398/newsletter-rag-bot.git
cd newsletter-rag-bot

cp .env.example .env
# Fill in your keys in .env
```

### Step 2 — Install dependencies

```bash
# For local development (includes ChromaDB)
pip install -r requirements.txt

# For HuggingFace Spaces deployment
pip install -r requirements_hf.txt
```

### Step 3 — Organise your newsletter files

Place your markdown files in subdirectories under the project root. Update the `SOURCE_MAP` in `ingest.py` to match your folder names:

```python
SOURCE_MAP = {
    "my-newsletter-folder": "My Newsletter Name",
    "another-newsletter":   "Another Newsletter",
}
```

> **Tip for Substack newsletters:** Use [substack-dl](https://github.com/Karthikram398/substack-dl) to download any Substack newsletter you're subscribed to as markdown files.

### Step 4 — Ingest and index

```bash
# Parse markdown files → embed → store in ChromaDB
python ingest.py

# Export ChromaDB → parquet → upload to HF Hub
python export_to_hf.py

# Build FAISS + BM25 indices locally → upload to HF Hub
# (eliminates the slow first-run build on the Space)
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

3. Push the code files (`Dockerfile`, `app.py`, `rag_engine.py`, `requirements.txt`) to the Space repo

---

## 📁 Repository Structure

```
newsletter-rag-bot/
│
├── app.py                      # Streamlit UI — chat, session management, source cards
├── rag_engine.py               # Agentic RAG engine — query classification, retrieval, generation
├── ingest.py                   # Ingestion pipeline — parse markdown → chunk → embed → ChromaDB
├── export_to_hf.py             # Export ChromaDB → parquet → HuggingFace dataset
├── build_and_upload_indices.py # Pre-build FAISS/BM25 indices and upload to HF Hub
│
├── Dockerfile                  # HuggingFace Spaces Docker config
├── requirements.txt            # Local dev dependencies (includes ChromaDB)
├── requirements_hf.txt         # HF Spaces dependencies (FAISS only, no ChromaDB)
├── .env.example                # Template for environment variables
└── .gitignore                  # Excludes .env, data files, large binaries
```

> **Note:** Raw newsletter files, embeddings, and API keys are **not** included in this repository. They are stored privately on HuggingFace and locally on your machine.

---

## ⚖️ Legal Disclaimer

**This project is built strictly for personal, private use.**

1. **Subscriptions**: I have personally and legally subscribed to all newsletters indexed in this system. No content has been scraped from paywalled content without access.

2. **No redistribution**: This tool does **not** redistribute, republish, or make newsletter content publicly accessible. The raw text is stored privately — only on my local machine and in a private HuggingFace dataset.

3. **Personal knowledge tool**: This is a personal productivity tool for retrieving and synthesising knowledge from content I have legitimately paid for — equivalent to building a personal notes system or a private search index over your own library.

4. **Open-source code only**: This repository contains **only the code** (Python scripts, Dockerfile, configuration). No newsletter content, embeddings, or data files are included.

5. **Fair use intent**: The use is transformative and non-commercial — synthesising insights for personal decision-making and learning, not reproducing articles for others to read.

If you are a newsletter author and have concerns, please open an issue or contact me directly.

---

## 🙏 Acknowledgements

- [Lenny Rachitsky](https://www.lennysnewsletter.com/) — Lenny's Newsletter & Podcast
- [Nate's Newsletter](https://natesnewsletter.substack.com/)
- [Aakash Gupta](https://www.news.aakashg.com/) — Aakash G's Newsletter
- [substack-dl](https://github.com/Karthikram398/substack-dl) — tool used to download Substack newsletters as markdown
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) — embedding model
- [DeepSeek](https://www.deepseek.com/) — LLM for generation
- [HuggingFace Spaces](https://huggingface.co/spaces) — hosting
