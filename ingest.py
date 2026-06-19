"""
ingest.py — Ingest & Index Pipeline
Usage: python ingest.py --docs_dir ./corpus --index_dir ./index
"""

import os
import json
import argparse
import pickle
from pathlib import Path
from typing import List, Dict

# ── Core dependencies ──────────────────────────────────────────────────────────
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss


# ── Configuration ──────────────────────────────────────────────────────────────
CHUNK_SIZE    = 512    # tokens (approx chars / 4); sensible for policy docs
CHUNK_OVERLAP = 64     # overlap to avoid cutting mid-sentence context
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"  # fast, no API key
EMBED_DIM     = 384    # all-MiniLM-L6-v2 output dimension


# ── 1. Document Loading ────────────────────────────────────────────────────────
def load_documents(docs_dir: str) -> List[Dict]:
    """Load .txt / .pdf / .md files from corpus directory."""
    docs = []
    docs_path = Path(docs_dir)

    for filepath in sorted(docs_path.rglob("*")):
        if filepath.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue

        try:
            if filepath.suffix.lower() == ".pdf":
                text = _read_pdf(filepath)
            else:
                text = filepath.read_text(encoding="utf-8", errors="ignore")

            if text.strip():
                docs.append({
                    "doc_id":   filepath.stem,
                    "filename": filepath.name,
                    "filepath": str(filepath),
                    "text":     text.strip(),
                })
        except Exception as e:
            print(f"  [WARN] Could not read {filepath.name}: {e}")

    print(f"[ingest] Loaded {len(docs)} documents from '{docs_dir}'")
    return docs


def _read_pdf(filepath: Path) -> str:
    """Extract text from PDF using pypdf (fallback to pdfminer)."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(filepath))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        pass
    try:
        from pdfminer.high_level import extract_text
        return extract_text(str(filepath))
    except ImportError:
        print("  [WARN] No PDF library found. Install pypdf or pdfminer.six")
        return ""


# ── 2. Chunking ────────────────────────────────────────────────────────────────
def chunk_document(doc: Dict, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """
    Split document text into overlapping chunks.

    Strategy: character-based with ~4 chars per token approximation.
    Splits on sentence boundaries where possible to preserve coherence.
    """
    text        = doc["text"]
    char_size   = chunk_size * 4      # approx chars for chunk_size tokens
    char_overlap = overlap * 4

    chunks = []
    start  = 0
    idx    = 0

    while start < len(text):
        end = start + char_size

        # Try to break at sentence boundary (period/newline) within last 20%
        if end < len(text):
            search_start = end - char_size // 5
            best_break   = -1
            for sep in ["\n\n", ".\n", ". ", "\n"]:
                pos = text.rfind(sep, search_start, end)
                if pos > best_break:
                    best_break = pos + len(sep)
            if best_break > start:
                end = best_break

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                "chunk_id":  f"{doc['doc_id']}__chunk_{idx}",
                "doc_id":    doc["doc_id"],
                "filename":  doc["filename"],
                "filepath":  doc["filepath"],
                "chunk_idx": idx,
                "text":      chunk_text,
                "char_start": start,
                "char_end":   min(end, len(text)),
            })
            idx += 1

        start = end - char_overlap
        if start >= len(text):
            break

    return chunks


def chunk_all_documents(docs: List[Dict]) -> List[Dict]:
    all_chunks = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
    print(f"[ingest] Created {len(all_chunks)} chunks from {len(docs)} documents")
    return all_chunks


# ── 3. Embedding ───────────────────────────────────────────────────────────────
def embed_chunks(chunks: List[Dict], model_name: str = EMBED_MODEL) -> np.ndarray:
    """
    Embed all chunks using SentenceTransformer.
    Returns float32 numpy array of shape (n_chunks, embed_dim).
    """
    print(f"[ingest] Loading embedding model: {model_name}")
    model  = SentenceTransformer(model_name)
    texts  = [c["text"] for c in chunks]

    print(f"[ingest] Embedding {len(texts)} chunks (this may take a minute)...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # cosine sim via dot product on FAISS IndexFlatIP
    )
    print(f"[ingest] Embeddings shape: {embeddings.shape}")
    return embeddings.astype(np.float32)


# ── 4. FAISS Index ─────────────────────────────────────────────────────────────
def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build FAISS IndexFlatIP (inner product = cosine on normalized vectors).
    Chosen over L2 because cosine similarity is standard for text retrieval.
    """
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"[ingest] FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


# ── 5. Save Index & Metadata ───────────────────────────────────────────────────
def save_index(index: faiss.Index, chunks: List[Dict], index_dir: str):
    """Persist FAISS index + chunk metadata to disk."""
    Path(index_dir).mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, os.path.join(index_dir, "faiss.index"))

    with open(os.path.join(index_dir, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    meta = {
        "num_chunks":   len(chunks),
        "num_docs":     len({c["doc_id"] for c in chunks}),
        "embed_model":  EMBED_MODEL,
        "chunk_size":   CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embed_dim":    EMBED_DIM,
    }
    with open(os.path.join(index_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[ingest] Saved index to '{index_dir}/'")
    print(f"         → faiss.index  ({index.ntotal} vectors)")
    print(f"         → chunks.pkl   ({len(chunks)} chunks)")
    print(f"         → meta.json")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="RAG Ingest Pipeline")
    parser.add_argument("--docs_dir",  default="./corpus", help="Path to corpus directory")
    parser.add_argument("--index_dir", default="./index",  help="Where to save FAISS index")
    args = parser.parse_args()

    docs       = load_documents(args.docs_dir)
    if not docs:
        print("[ingest] No documents found. Check --docs_dir path.")
        return

    chunks     = chunk_all_documents(docs)
    embeddings = embed_chunks(chunks)
    index      = build_faiss_index(embeddings)
    save_index(index, chunks, args.index_dir)

    print("\n[ingest] ✅ Done! Run query.py to search the index.")


if __name__ == "__main__":
    main()
