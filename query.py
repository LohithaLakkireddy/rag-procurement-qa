"""
query.py — RAG Query Pipeline
Usage:
    python query.py --question "What is the procurement threshold for direct awards?"
    python query.py --batch questions.json --out results.json
    python query.py --interactive
"""

import os
import json
import argparse
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ── Configuration ──────────────────────────────────────────────────────────────
INDEX_DIR       = "./index"
TOP_K           = 5           # retrieve top-5 chunks
EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"
UNANSWERABLE_THRESHOLD = 0.30  # cosine score below this → likely unanswerable

# LLM config — set via env var or edit here
LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "gemini")   # "gemini" | "openai" | "local"
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")


# ── Load Index & Metadata ──────────────────────────────────────────────────────
def load_index(index_dir: str = INDEX_DIR):
    index_path  = os.path.join(index_dir, "faiss.index")
    chunks_path = os.path.join(index_dir, "chunks.pkl")

    if not Path(index_path).exists():
        raise FileNotFoundError(
            f"Index not found at '{index_dir}'. Run ingest.py first."
        )

    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    print(f"[query] Loaded index: {index.ntotal} vectors, {len(chunks)} chunks")
    return index, chunks


# ── Retrieval ──────────────────────────────────────────────────────────────────
def retrieve(
    question: str,
    index: faiss.Index,
    chunks: List[Dict],
    model: SentenceTransformer,
    top_k: int = TOP_K,
) -> Tuple[List[Dict], float]:
    """
    Embed question, search FAISS, return top-k chunks + top score.
    Returns (retrieved_chunks, top_score).
    """
    q_vec = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    scores, indices = index.search(q_vec, top_k)
    scores   = scores[0]    # shape (top_k,)
    indices  = indices[0]   # shape (top_k,)

    results = []
    for score, idx in zip(scores, indices):
        if idx == -1:       # FAISS returns -1 for empty slots
            continue
        chunk = chunks[idx].copy()
        chunk["retrieval_score"] = float(score)
        results.append(chunk)

    top_score = results[0]["retrieval_score"] if results else 0.0
    return results, top_score


# ── Unanswerable Detection ─────────────────────────────────────────────────────
def is_unanswerable(top_score: float, threshold: float = UNANSWERABLE_THRESHOLD) -> bool:
    """
    Heuristic: if best retrieval score < threshold, the corpus likely doesn't
    contain relevant info. Threshold tuned on cosine similarity of normalized vectors.
    """
    return top_score < threshold


# ── Prompt Builder ─────────────────────────────────────────────────────────────
def build_prompt(question: str, chunks: List[Dict]) -> str:
    """
    Build RAG prompt with retrieved context.
    Explicit instructions: answer from context only, cite sources, say if unknown.
    """
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        context_blocks.append(
            f"[Source {i}: {chunk['filename']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a precise question-answering assistant over a corpus of procurement and policy documents.

CONTEXT (retrieved passages):
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer ONLY using information from the context above.
2. Cite your sources inline using [Source N: filename] notation.
3. If the context does not contain enough information to answer confidently, respond with:
   "I cannot find a reliable answer to this question in the provided documents."
4. Do NOT make up facts, infer beyond what is stated, or use external knowledge.
5. Be concise and direct.

ANSWER:"""
    return prompt


# ── LLM Calls ─────────────────────────────────────────────────────────────────
def call_llm(prompt: str) -> str:
    """Route to configured LLM provider."""
    if LLM_PROVIDER == "gemini":
        return _call_gemini(prompt)
    elif LLM_PROVIDER == "openai":
        return _call_openai(prompt)
    elif LLM_PROVIDER == "local":
        return _call_local_ollama(prompt)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")


def _call_gemini(prompt: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    model    = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()


def _call_openai(prompt: str) -> str:
    from openai import OpenAI
    client   = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model    = "gpt-3.5-turbo",
        messages = [{"role": "user", "content": prompt}],
        temperature = 0,
    )
    return response.choices[0].message.content.strip()


def _call_local_ollama(prompt: str) -> str:
    """Calls local Ollama server (run: ollama serve && ollama pull mistral)."""
    import requests
    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "mistral", "prompt": prompt, "stream": False},
        timeout=120,
    )
    return resp.json()["response"].strip()


# ── Full RAG Query ─────────────────────────────────────────────────────────────
def answer_question(
    question: str,
    index: faiss.Index,
    chunks: List[Dict],
    model: SentenceTransformer,
    top_k: int = TOP_K,
) -> Dict:
    """
    End-to-end RAG: retrieve → check unanswerable → generate → return result.
    """
    retrieved, top_score = retrieve(question, index, chunks, model, top_k)

    result = {
        "question":      question,
        "top_score":     round(top_score, 4),
        "retrieved":     [
            {"chunk_id": c["chunk_id"], "filename": c["filename"],
             "score": round(c["retrieval_score"], 4), "text_preview": c["text"][:200]}
            for c in retrieved
        ],
        "unanswerable":  False,
        "answer":        "",
    }

    # ── Unanswerable gate ──────────────────────────────────────────────────────
    if is_unanswerable(top_score):
        result["unanswerable"] = True
        result["answer"] = (
            "I cannot find a reliable answer to this question in the provided documents. "
            f"(Best retrieval score: {top_score:.3f}, below threshold {UNANSWERABLE_THRESHOLD})"
        )
        return result

    # ── Generate answer ────────────────────────────────────────────────────────
    prompt = build_prompt(question, retrieved)
    try:
        answer = call_llm(prompt)
    except Exception as e:
        answer = f"[LLM ERROR] {e}\n\nRaw context:\n" + "\n---\n".join(
            c["text"][:300] for c in retrieved
        )

    result["answer"] = answer
    return result


# ── CLI Modes ──────────────────────────────────────────────────────────────────
def run_single(question: str, index, chunks, model):
    print(f"\n{'='*60}")
    print(f"QUESTION: {question}")
    print(f"{'='*60}")
    result = answer_question(question, index, chunks, model)
    print(f"\n📄 Top retrieved docs:")
    for r in result["retrieved"][:3]:
        print(f"   [{r['score']:.3f}] {r['filename']} — {r['text_preview'][:80]}...")
    print(f"\n{'─'*60}")
    if result["unanswerable"]:
        print(f"⚠️  UNANSWERABLE: {result['answer']}")
    else:
        print(f"✅ ANSWER:\n{result['answer']}")
    print(f"{'='*60}\n")
    return result


def run_batch(questions_path: str, out_path: str, index, chunks, model):
    with open(questions_path) as f:
        questions = json.load(f)   # expects list of strings or [{question: "..."}]

    if isinstance(questions[0], dict):
        questions = [q["question"] for q in questions]

    results = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q[:80]}...")
        result = answer_question(q, index, chunks, model)
        results.append(result)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[query] ✅ Batch complete. Results → {out_path}")


def run_interactive(index, chunks, model):
    print("\n🔍 RAG Interactive Mode (type 'exit' to quit)\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        run_single(question, index, chunks, model)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="RAG Query Pipeline")
    parser.add_argument("--question",    type=str, help="Single question to answer")
    parser.add_argument("--batch",       type=str, help="Path to JSON file with questions list")
    parser.add_argument("--out",         type=str, default="results.json", help="Output file for batch mode")
    parser.add_argument("--interactive", action="store_true", help="Interactive Q&A mode")
    parser.add_argument("--index_dir",   type=str, default=INDEX_DIR)
    parser.add_argument("--top_k",       type=int, default=TOP_K)
    args = parser.parse_args()

    index, chunks = load_index(args.index_dir)
    model = SentenceTransformer(EMBED_MODEL)

    if args.question:
        run_single(args.question, index, chunks, model)
    elif args.batch:
        run_batch(args.batch, args.out, index, chunks, model)
    elif args.interactive:
        run_interactive(index, chunks, model)
    else:
        print("Provide --question, --batch, or --interactive. Use -h for help.")


if __name__ == "__main__":
    main()
