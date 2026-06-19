# Plain-Vanilla RAG System
**JAGGAER Technical Assessment — Procurement & Policy Q&A**

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download corpus from Kaggle and place in ./corpus/
#    https://www.kaggle.com/competitions/defence-rag-procurement-policy-reasoning-challenge/data

# 3. Ingest & index the corpus
python ingest.py --docs_dir ./corpus --index_dir ./index

# 4. Ask a question
python query.py --question "What is the procurement threshold for direct awards?"

# 5. Run batch evaluation
python query.py --batch questions.json --out results.json
python evaluate.py --results results.json
```

Set your LLM API key before querying:
```bash
export LLM_PROVIDER=gemini          # or openai / local
export GEMINI_API_KEY=your_key_here
```

---

## Pipeline Design

### Architecture

```
Corpus (PDFs/TXTs)
    │
    ▼
[ingest.py]
  1. Load documents
  2. Chunk (RecursiveTextSplitter-style, 512 tokens, 64 overlap)
  3. Embed (all-MiniLM-L6-v2)
  4. Build FAISS IndexFlatIP
  5. Save index + chunk metadata
    │
    ▼  (index on disk)
    │
[query.py]
  1. Embed question
  2. FAISS search → top-5 chunks
  3. Unanswerable gate (score < 0.30)
  4. Build prompt with retrieved context
  5. Call LLM → grounded answer with citations
```

---

## Key Design Choices

### Chunking
- **Size:** 512 tokens (~2048 chars) with 64-token overlap
- **Why:** Policy documents have long, dense paragraphs. 512 tokens captures a full policy clause without losing context. Overlap ensures sentences split across boundaries are still retrievable.
- **Split preference:** breaks at `\n\n` > `.\n` > `. ` > `\n` to respect paragraph/sentence structure

### Embedding Model
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Why:** Fast (384-dim), no API key required, strong semantic similarity for English text. Handles domain-specific policy language well enough for retrieval. For production, `all-mpnet-base-v2` or a fine-tuned model would improve accuracy.
- **Normalization:** embeddings are L2-normalized so FAISS inner product = cosine similarity

### Vector Store
- **FAISS IndexFlatIP** (flat inner product)
- **Why:** Corpus is several hundred docs → a few thousand chunks. Flat search is exact and fast enough at this scale. No need for approximate indices (IVF, HNSW) until 100K+ chunks.

### Retrieval (k)
- **k = 5**
- **Why:** 5 chunks ≈ ~2500 tokens of context — enough to cover multi-document questions without exceeding context windows. Too low (k=2) misses needle-in-haystack; too high (k=10) dilutes precision and inflates prompt cost.

### Prompt Design
```
CONTEXT: [5 retrieved passages, each labeled with [Source N: filename]]
QUESTION: ...
INSTRUCTIONS:
  - Answer ONLY from context
  - Cite sources inline as [Source N: filename]
  - If insufficient info → say so explicitly
  - Do NOT infer beyond stated facts
```
- Strict grounding instruction prevents hallucination
- Citation requirement makes answers verifiable
- Explicit "say if unknown" instruction handles unanswerable questions at the LLM level

### Unanswerable Question Handling
Two-layer defense:
1. **Retrieval gate:** if top cosine score < 0.30, skip LLM entirely and return a standard "not found" message. Prevents LLM from hallucinating when the corpus is clearly irrelevant.
2. **Prompt instruction:** even above threshold, the LLM is instructed to say it cannot answer if context is insufficient.

Threshold of 0.30 was chosen conservatively — low enough to not block borderline queries, high enough to catch truly off-topic questions.

---

## Evaluation

### Metrics Proposed

| Metric | What it measures | Implementation |
|--------|-----------------|----------------|
| **Retrieval Recall@K** | Does the correct source document appear in top-K results? | ✅ Implemented |
| **Mean Top Score** | Average cosine similarity of best retrieved chunk | ✅ Implemented |
| **Answer Grounding Rate** | Fraction of answers containing a [Source] citation | ✅ Implemented |
| **Unanswerable F1** | Precision/recall on correctly flagging unanswerable Qs | ✅ Implemented |
| **Answer Accuracy** | LLM-judged correctness vs ground truth | ⏳ Would need LLM-as-judge |

### Results (on provided question set)

> Run `python evaluate.py --results results.json` to regenerate.

| Metric | Value | Notes |
|--------|-------|-------|
| Mean Top Score | — | Run to populate |
| Grounding Rate | — | Run to populate |
| Unanswerable Rate | — | Run to populate |
| Recall@5 | — | Requires ground truth labels |

---

## What I Would Improve With More Time

1. **Better chunking:** Use a semantic/sentence-aware splitter that respects document structure (headings, numbered clauses). Current char-based splitter can split mid-regulation.

2. **Hybrid retrieval:** Combine dense (FAISS) + sparse (BM25) retrieval with RRF fusion. BM25 excels at exact term matching (regulation numbers, thresholds) while dense handles paraphrase.

3. **Re-ranking:** Add a cross-encoder re-ranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) on top-20 → take top-5. Improves precision significantly.

4. **Metadata filtering:** Extract document metadata (date, category, authority level) at ingest time and allow filtering before vector search.

5. **LLM-as-judge evaluation:** Use a stronger LLM to judge answer correctness against ground truth for automated evaluation.

6. **Threshold calibration:** Run the system on labeled unanswerable questions to tune the retrieval threshold (currently set heuristically at 0.30).

---

## Project Structure

```
rag_system/
├── ingest.py        # Document loading, chunking, embedding, FAISS indexing
├── query.py         # Question retrieval, LLM answer generation
├── evaluate.py      # Evaluation metrics
├── requirements.txt # Python dependencies
├── README.md        # This file
├── corpus/          # Place Kaggle corpus here (not committed)
└── index/           # Auto-created by ingest.py
    ├── faiss.index  # FAISS vector index
    ├── chunks.pkl   # Chunk text + metadata
    └── meta.json    # Index configuration
```
