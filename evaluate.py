"""
evaluate.py — RAG Evaluation Metrics
Usage: python evaluate.py --results results.json --qna ground_truth.json

Metrics implemented:
  1. Retrieval Recall@K   — did the right doc appear in top-k results?
  2. Unanswerable Accuracy — did we correctly flag/answer unanswerable questions?
  3. Answer Grounding Score — does the answer cite a retrieved source?
  4. Mean Retrieval Score  — average cosine score of top retrieved chunk
"""

import json
import argparse
from typing import List, Dict


# ── Metric 1: Retrieval Recall@K ──────────────────────────────────────────────
def recall_at_k(results: List[Dict], ground_truth: List[Dict]) -> float:
    """
    For each question with a known source doc, check if that doc appears
    in the retrieved chunks. Measures retrieval quality.

    ground_truth format: [{"question": "...", "source_doc": "filename.txt"}, ...]
    """
    if not ground_truth:
        return None

    hits  = 0
    total = 0
    for gt in ground_truth:
        if not gt.get("source_doc"):
            continue
        q = gt["question"]
        # Find matching result
        result = next((r for r in results if r["question"] == q), None)
        if not result:
            continue

        retrieved_files = {r["filename"] for r in result.get("retrieved", [])}
        if gt["source_doc"] in retrieved_files:
            hits += 1
        total += 1

    return hits / total if total > 0 else None


# ── Metric 2: Unanswerable Accuracy ───────────────────────────────────────────
def unanswerable_accuracy(results: List[Dict], ground_truth: List[Dict]) -> Dict:
    """
    For questions labeled as unanswerable in ground truth,
    check if our system correctly flagged them.
    Returns precision, recall, F1 on the unanswerable class.
    """
    if not ground_truth:
        return {}

    true_pos = false_pos = true_neg = false_neg = 0

    for gt in ground_truth:
        q           = gt["question"]
        gt_unans    = gt.get("unanswerable", False)
        result      = next((r for r in results if r["question"] == q), None)
        if not result:
            continue
        pred_unans  = result.get("unanswerable", False)

        if gt_unans and pred_unans:     true_pos  += 1
        elif not gt_unans and pred_unans: false_pos += 1
        elif gt_unans and not pred_unans: false_neg += 1
        else:                             true_neg  += 1

    precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
    recall    = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
    f1        = 2*precision*recall / (precision+recall) if (precision+recall) > 0 else 0

    return {
        "precision": round(precision, 3),
        "recall":    round(recall, 3),
        "f1":        round(f1, 3),
        "true_pos":  true_pos,
        "false_pos": false_pos,
        "false_neg": false_neg,
        "true_neg":  true_neg,
    }


# ── Metric 3: Answer Grounding (Citation Check) ────────────────────────────────
def grounding_rate(results: List[Dict]) -> float:
    """
    Fraction of non-unanswerable answers that contain a [Source N:] citation.
    Proxy for whether the LLM actually grounded its answer.
    """
    answerable = [r for r in results if not r.get("unanswerable")]
    if not answerable:
        return None

    cited = sum(
        1 for r in answerable
        if "[Source" in r.get("answer", "") or "Source " in r.get("answer", "")
    )
    return round(cited / len(answerable), 3)


# ── Metric 4: Mean Top Retrieval Score ────────────────────────────────────────
def mean_top_score(results: List[Dict]) -> float:
    """Average cosine score of the top retrieved chunk across all questions."""
    scores = [r["top_score"] for r in results if "top_score" in r]
    return round(sum(scores) / len(scores), 4) if scores else None


# ── Metric 5: Unanswerable Rate ────────────────────────────────────────────────
def unanswerable_rate(results: List[Dict]) -> float:
    """What fraction of questions were flagged as unanswerable."""
    if not results:
        return None
    return round(sum(1 for r in results if r.get("unanswerable")) / len(results), 3)


# ── Report ─────────────────────────────────────────────────────────────────────
def print_report(results: List[Dict], ground_truth: List[Dict] = None):
    print("\n" + "="*60)
    print("  RAG EVALUATION REPORT")
    print("="*60)
    print(f"  Total questions evaluated: {len(results)}")
    print()

    # Always-available metrics
    mts  = mean_top_score(results)
    gr   = grounding_rate(results)
    unr  = unanswerable_rate(results)

    print(f"  Mean Top Retrieval Score : {mts}  (cosine, 0-1)")
    print(f"  Answer Grounding Rate    : {gr}   (fraction with [Source] citation)")
    print(f"  Unanswerable Rate        : {unr}  (fraction flagged as unanswerable)")

    # Ground-truth-dependent metrics
    if ground_truth:
        r_k  = recall_at_k(results, ground_truth)
        ua   = unanswerable_accuracy(results, ground_truth)
        print(f"\n  Retrieval Recall@{5}     : {r_k}")
        if ua:
            print(f"  Unanswerable F1          : {ua['f1']}  "
                  f"(P={ua['precision']}, R={ua['recall']})")
            print(f"    TP={ua['true_pos']} FP={ua['false_pos']} "
                  f"FN={ua['false_neg']} TN={ua['true_neg']}")
    else:
        print("\n  (No ground truth provided — skipping Recall@K and Unanswerable F1)")

    print()
    print("  Score distribution (top_score per question):")
    scores = sorted([r["top_score"] for r in results if "top_score" in r])
    if scores:
        bins = {"<0.30": 0, "0.30-0.50": 0, "0.50-0.70": 0, ">0.70": 0}
        for s in scores:
            if   s < 0.30: bins["<0.30"]      += 1
            elif s < 0.50: bins["0.30-0.50"]  += 1
            elif s < 0.70: bins["0.50-0.70"]  += 1
            else:          bins[">0.70"]       += 1
        for label, count in bins.items():
            bar = "█" * count
            print(f"    {label:12s} | {bar} {count}")
    print("="*60 + "\n")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG results")
    parser.add_argument("--results", required=True, help="Path to results.json (from query.py --batch)")
    parser.add_argument("--qna",     default=None,  help="Optional ground truth JSON (for Recall@K)")
    args = parser.parse_args()

    with open(args.results) as f:
        results = json.load(f)

    ground_truth = None
    if args.qna:
        with open(args.qna) as f:
            ground_truth = json.load(f)

    print_report(results, ground_truth)


if __name__ == "__main__":
    main()
