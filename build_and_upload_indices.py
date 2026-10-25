"""
Build FAISS + BM25 + metadata indices locally and upload to HF Hub.
Run once; HF Space will download these on cold start (~45s) instead of
building from parquet (~3 min).
"""

import os
import pickle
import numpy as np
import faiss
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi
from hf_privacy import require_private_dataset

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
DATASET_REPO = os.getenv("HF_DATASET_REPO", "your-hf-username/newsletter-rag-data")

OUT = Path("prebuilt_indices")
OUT.mkdir(exist_ok=True)

# ── Load existing local BM25 cache (has bm25, ids, metas, docs) ───────────────
print("Loading local BM25 cache...")
with open("bm25_cache.pkl", "rb") as f:
    cache = pickle.load(f)

bm25 = cache["bm25"]
ids  = cache["ids"]
metas = cache["metas"]
docs  = cache["docs"]
print(f"  {len(ids):,} chunks loaded.")

# ── Build FAISS from parquet ───────────────────────────────────────────────────
print("Loading embeddings from parquet...")
df = pd.read_parquet("embeddings.parquet")
embeddings = np.array(df["embedding"].tolist(), dtype=np.float32)
print(f"  Shape: {embeddings.shape}")

print("Building FAISS IndexFlatIP...")
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
print(f"  {index.ntotal:,} vectors indexed.")

# ── Save indices ───────────────────────────────────────────────────────────────
faiss_path = OUT / "faiss.index"
bm25_path  = OUT / "bm25_cache.pkl"
meta_path  = OUT / "metadata.pkl"

print(f"Saving FAISS index → {faiss_path}")
faiss.write_index(index, str(faiss_path))
print(f"  Size: {faiss_path.stat().st_size / 1e6:.1f} MB")

print(f"Saving BM25 cache → {bm25_path}")
with open(bm25_path, "wb") as f:
    pickle.dump({"bm25": bm25, "ids": ids}, f)
print(f"  Size: {bm25_path.stat().st_size / 1e6:.1f} MB")

print(f"Saving metadata → {meta_path}")
with open(meta_path, "wb") as f:
    pickle.dump({"metas": metas, "docs": docs}, f)
print(f"  Size: {meta_path.stat().st_size / 1e6:.1f} MB")

# ── Upload to HF Hub ───────────────────────────────────────────────────────────
api = HfApi(token=HF_TOKEN)

for local, remote in [
    (faiss_path, "indices/faiss.index"),
    (bm25_path,  "indices/bm25_cache.pkl"),
    (meta_path,  "indices/metadata.pkl"),
]:
    print(f"Uploading {local.name} → {DATASET_REPO}/{remote} ...")
    require_private_dataset(api, DATASET_REPO)
    api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo=remote,
        repo_id=DATASET_REPO,
        repo_type="dataset",
        token=HF_TOKEN,
    )
    print(f"  ✓ done")

print("\nAll indices uploaded. Cold start on HF Spaces now ~45s instead of ~3 min.")
