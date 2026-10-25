"""
Export ChromaDB → parquet → HF Hub Dataset.
Run once: python export_to_hf.py
Uses BM25 cache for texts/metadata (fast), re-embeds if ChromaDB embedding retrieval fails.
"""

import os
import pickle
import time
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import HfApi
from hf_privacy import require_private_dataset

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "your-hf-username/newsletter-rag-data")
BM25_CACHE_PATH = "./bm25_cache.pkl"
PARQUET_PATH = "./embeddings.parquet"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "rag_newsletter"
BATCH_SIZE = 256


def load_from_bm25_cache():
    print("Loading texts and metadata from BM25 cache...")
    with open(BM25_CACHE_PATH, "rb") as f:
        cache = pickle.load(f)
    ids = cache["ids"]
    docs = {id_: cache["docs"][id_] for id_ in ids}
    metas = {id_: cache["metas"][id_] for id_ in ids}
    print(f"Loaded {len(ids):,} chunks from BM25 cache.")
    return ids, docs, metas


def get_embeddings_from_chroma(ids):
    """Try to load pre-computed embeddings from ChromaDB."""
    try:
        import chromadb
        from chromadb.config import Settings
        print("Trying to load embeddings from ChromaDB...")
        client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        col = client.get_collection(COLLECTION_NAME)

        all_embeddings = {}
        batch = 500
        for i in range(0, len(ids), batch):
            batch_ids = ids[i:i+batch]
            result = col.get(ids=batch_ids, include=["embeddings"])
            for id_, emb in zip(result["ids"], result["embeddings"]):
                all_embeddings[id_] = emb
            print(f"  Loaded embeddings {i}–{min(i+batch, len(ids))}/{len(ids)}")

        print(f"Successfully loaded {len(all_embeddings):,} embeddings from ChromaDB.")
        return all_embeddings
    except Exception as e:
        print(f"ChromaDB embedding load failed ({e}), will re-embed.")
        return None


def reembed(ids, docs):
    """Re-compute embeddings with sentence-transformers + MPS."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Re-embedding {len(ids):,} chunks on {device}...")
    model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    model.max_seq_length = 512

    texts = [docs[id_] for id_ in ids]
    embeddings = {}
    t0 = time.time()
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        vecs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        for id_, vec in zip(ids[i:i+BATCH_SIZE], vecs):
            embeddings[id_] = vec.tolist()
        pct = min(i+BATCH_SIZE, len(texts)) / len(texts) * 100
        elapsed = time.time() - t0
        print(f"  [{pct:5.1f}%] {min(i+BATCH_SIZE, len(texts)):,}/{len(texts):,} chunks — {elapsed:.0f}s elapsed")

    return embeddings


def build_parquet(ids, docs, metas, embeddings):
    print("Building parquet DataFrame...")
    rows = []
    for id_ in ids:
        meta = metas.get(id_, {})
        rows.append({
            "id": id_,
            "text": docs.get(id_, ""),
            "embedding": embeddings.get(id_, []),
            "source": meta.get("source", ""),
            "sub_source": meta.get("sub_source", ""),
            "date": meta.get("date", ""),
            "url": meta.get("url", ""),
            "title": meta.get("title", ""),
            "filename": meta.get("filename", ""),
            "section": meta.get("section", ""),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(PARQUET_PATH, index=False)
    size_mb = os.path.getsize(PARQUET_PATH) / 1_000_000
    print(f"Parquet saved: {PARQUET_PATH} ({size_mb:.1f} MB, {len(df):,} rows)")
    return df


def upload_to_hf(parquet_path):
    print(f"\nUploading to HF Hub: {HF_DATASET_REPO}")
    api = HfApi(token=HF_TOKEN)

    api.create_repo(
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )
    print("Dataset repo ready.")

    require_private_dataset(api, HF_DATASET_REPO)
    api.upload_file(
        path_or_fileobj=parquet_path,
        path_in_repo="embeddings.parquet",
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        commit_message="Upload newsletter embeddings parquet",
    )
    print(f"Upload complete: https://huggingface.co/datasets/{HF_DATASET_REPO}")


def main():
    ids, docs, metas = load_from_bm25_cache()

    embeddings = get_embeddings_from_chroma(ids)
    if embeddings is None:
        embeddings = reembed(ids, docs)

    build_parquet(ids, docs, metas, embeddings)
    upload_to_hf(PARQUET_PATH)
    print("\nDone. Parquet uploaded to HF Hub.")


if __name__ == "__main__":
    main()
