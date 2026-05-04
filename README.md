---
title: Newsletter RAG Bot
emoji: 📚
colorFrom: purple
colorTo: blue
sdk: docker
pinned: true
---

# Newsletter & Podcast RAG Bot

Query insights across **Lenny's Newsletter & Podcast**, **Nate's Newsletter**, and **Aakash G's Newsletter** — 1,212 articles and podcast transcripts, 31,962 indexed chunks.

## Features
- **Hybrid search**: BM25 keyword + vector semantic search fused via Reciprocal Rank Fusion
- **HyDE**: Hypothetical Document Embeddings for better retrieval on vague questions
- **Cross-encoder reranking**: 30 candidates → top 8 most relevant chunks
- **Streaming answers**: DeepSeek V3 with inline citations
- **Persistent indices**: FAISS + BM25 cached in `/data/` — fast restarts after first load
