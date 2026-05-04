"""
Ingestion pipeline: parse → chunk → embed → store in ChromaDB.
Run once: python ingest.py
Re-run with --reset to rebuild from scratch.
"""

import os
import re
import sys
import argparse
import hashlib
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import tiktoken

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "."))
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME = "rag_newsletter"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 512   # tokens
CHUNK_OVERLAP = 64  # tokens
BATCH_SIZE = 128

# Source folder → readable name mapping
SOURCE_MAP = {
    "lennys-newsletterpodcastdata-all": "Lenny's Newsletter & Podcast",
    "natesnewsletter.substack.com": "Nate's Newsletter",
    "www.news.aakashg.com": "Aakash G's Newsletter",
}

enc = tiktoken.get_encoding("cl100k_base")


def token_len(text: str) -> int:
    return len(enc.encode(text))


def parse_metadata(content: str, filepath: Path) -> dict:
    """Extract title, date, url from markdown content and filename."""
    title = ""
    date = ""
    url = ""

    # Title: first H1
    h1 = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    if h1:
        title = h1.group(1).strip()

    # Date: look for "Date: YYYY-MM-DD" or filename prefix
    date_match = re.search(r"Date:\s*(\d{4}-\d{2}-\d{2})", content)
    if date_match:
        date = date_match.group(1)
    else:
        fn_date = re.match(r"(\d{4}-\d{2}-\d{2})", filepath.stem)
        if fn_date:
            date = fn_date.group(1)

    # URL
    url_match = re.search(r"URL:\s*(https?://\S+)", content)
    if url_match:
        url = url_match.group(1).strip()

    # Source from parent folder tree
    parts = filepath.parts
    source_key = ""
    source_label = "Unknown"
    for part in parts:
        if part in SOURCE_MAP:
            source_key = part
            source_label = SOURCE_MAP[part]
            break

    # Sub-source: newsletter vs podcast for Lenny's
    sub_source = ""
    if source_key == "lennys-newsletterpodcastdata-all":
        for part in parts:
            if part == "02-newsletters":
                sub_source = "newsletter"
            elif part == "03-podcasts":
                sub_source = "podcast"

    if not title:
        # derive from filename
        title = filepath.stem.replace("-", " ").replace("_", " ").title()
        title = re.sub(r"^\d{4} \d{2} \d{2} ", "", title)

    return {
        "source": source_label,
        "sub_source": sub_source,
        "date": date,
        "url": url,
        "title": title,
        "filename": str(filepath.relative_to(DATA_DIR)),
    }


def smart_chunk(content: str, metadata: dict) -> list[dict]:
    """
    Markdown-aware chunking:
    1. Split on ## headers to get sections.
    2. Re-split oversized sections by token budget.
    Each chunk carries the section header as context.
    """
    # Strip front-matter lines (Date:, URL:) to avoid noise in chunks
    body = re.sub(r"^(Date|URL):\s*.+$", "", content, flags=re.MULTILINE)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    # Header-aware split
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )
    sections = header_splitter.split_text(body)

    # Token-budget splitter for oversized sections
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE * 4,  # ~4 chars/token
        chunk_overlap=CHUNK_OVERLAP * 4,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for section in sections:
        text = section.page_content.strip()
        if not text:
            continue

        section_header = " > ".join(
            v for k, v in section.metadata.items() if v
        ) if section.metadata else ""

        if token_len(text) <= CHUNK_SIZE:
            chunks.append({
                "text": text,
                "section": section_header,
            })
        else:
            for sub in char_splitter.split_text(text):
                sub = sub.strip()
                if sub:
                    chunks.append({
                        "text": sub,
                        "section": section_header,
                    })

    # If nothing split (no headers, short file), keep whole doc
    if not chunks:
        chunks.append({"text": body, "section": ""})

    return chunks


def make_chunk_id(filepath: str, idx: int) -> str:
    h = hashlib.md5(f"{filepath}:{idx}".encode()).hexdigest()[:12]
    return f"{h}"


def get_all_md_files() -> list[Path]:
    files = []
    for source_dir in SOURCE_MAP:
        d = DATA_DIR / source_dir
        if d.exists():
            files.extend(sorted(d.rglob("*.md")))
    return files


def main(reset: bool = False):
    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)
    model.max_seq_length = 512

    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH,
        settings=Settings(anonymized_telemetry=False),
    )

    if reset:
        print("Resetting collection...")
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get(include=[])["ids"])
    print(f"Existing chunks in DB: {len(existing_ids)}")

    md_files = get_all_md_files()
    print(f"Found {len(md_files)} markdown files")

    all_ids, all_texts, all_embeddings, all_metas = [], [], [], []
    skipped = 0
    new_chunks = 0

    for i, filepath in enumerate(md_files):
        try:
            content = filepath.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"  [skip] {filepath}: {e}")
            continue

        meta = parse_metadata(content, filepath)
        chunks = smart_chunk(content, meta)

        for idx, chunk in enumerate(chunks):
            chunk_id = make_chunk_id(str(filepath), idx)
            if chunk_id in existing_ids:
                skipped += 1
                continue

            chunk_text = chunk["text"]
            section = chunk["section"]

            # Prepend title + section for embedding context (BGE instruction format)
            embed_input = f"Represent this passage for retrieval:\n"
            if meta["title"]:
                embed_input += f"Title: {meta['title']}\n"
            if section:
                embed_input += f"Section: {section}\n"
            embed_input += chunk_text

            all_ids.append(chunk_id)
            all_texts.append(embed_input)
            all_metas.append({
                "source": meta["source"],
                "sub_source": meta["sub_source"],
                "date": meta["date"],
                "url": meta["url"],
                "title": meta["title"],
                "filename": meta["filename"],
                "section": section,
                "raw_text": chunk_text,  # store original (no instruction prefix)
            })
            new_chunks += 1

        if (i + 1) % 100 == 0:
            print(f"  Parsed {i+1}/{len(md_files)} files, {new_chunks} new chunks queued...")

    print(f"\nSkipped {skipped} already-indexed chunks")
    print(f"Embedding {new_chunks} new chunks in batches of {BATCH_SIZE}...")

    for b_start in range(0, len(all_ids), BATCH_SIZE):
        b_end = min(b_start + BATCH_SIZE, len(all_ids))
        batch_texts = all_texts[b_start:b_end]
        batch_ids = all_ids[b_start:b_end]
        batch_metas = all_metas[b_start:b_end]

        embeddings = model.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        # Store raw_text as document, metadata separately
        documents = [m.pop("raw_text") for m in batch_metas]

        collection.add(
            ids=batch_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=batch_metas,
        )

        pct = (b_end / len(all_ids)) * 100 if all_ids else 100
        print(f"  [{pct:5.1f}%] Stored chunks {b_start}–{b_end}")

    total = collection.count()
    print(f"\nDone. Total chunks in ChromaDB: {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Drop and rebuild collection")
    args = parser.parse_args()
    main(reset=args.reset)
