"""
retrieval_evaluate.py
=====================
Original evaluation script from the MultiHop-RAG repository.
Source: https://github.com/yixuantt/MultiHop-RAG

Computes: Hits@10, Hits@4, MAP@10, MRR@10
Usage: python3 retrieval_evaluate.py --file <retrieval_results.json>
"""

import json
import argparse


def calculate_metrics(results):
    """
    Compute Hits@10, Hits@4, MAP@10, MRR@10.

    Each result entry must have:
      - retrieval_list: list of {"text": ..., "score": ...}
      - gold_list:      list of {"fact": ...}  (the ground truth passages)
    """
    total = 0
    hits10 = 0
    hits4 = 0
    map10 = 0.0
    mrr10 = 0.0

    for result in results:
        retrieved = [r["text"] for r in result["retrieval_list"]]
        gold_facts = [g["fact"] for g in result["gold_list"]]

        # Normalize: remove spaces and newlines for matching
        retrieved_norm = [r.replace(" ", "").replace("\n", "") for r in retrieved]
        gold_norm = [g.replace(" ", "").replace("\n", "") for g in gold_facts]

        total += 1

        # ── Hits@10 ──
        hit10 = False
        for gf in gold_norm:
            for ret in retrieved_norm[:10]:
                if gf in ret:
                    hit10 = True
                    break
            if hit10:
                break
        hits10 += int(hit10)

        # ── Hits@4 ──
        hit4 = False
        for gf in gold_norm:
            for ret in retrieved_norm[:4]:
                if gf in ret:
                    hit4 = True
                    break
            if hit4:
                break
        hits4 += int(hit4)

        # ── MAP@10 ──
        num_relevant = len(gold_norm)
        ap = 0.0
        found = set()
        for rank, ret in enumerate(retrieved_norm[:10], start=1):
            for g_idx, gf in enumerate(gold_norm):
                if gf in ret and g_idx not in found:
                    found.add(g_idx)
                    ap += len(found) / rank
        map10 += ap / min(num_relevant, 10) if num_relevant > 0 else 0.0

        # ── MRR@10 ──
        rr = 0.0
        for rank, ret in enumerate(retrieved_norm[:10], start=1):
            for gf in gold_norm:
                if gf in ret:
                    rr = 1.0 / rank
                    break
            if rr > 0:
                break
        mrr10 += rr

    if total == 0:
        print("No results found.")
        return

    print(f"\nEvaluation Results ({total} queries)")
    print("=" * 40)
    print(f"  Hits@10 : {hits10 / total:.4f}  ({hits10}/{total})")
    print(f"  Hits@4  : {hits4  / total:.4f}  ({hits4}/{total})")
    print(f"  MAP@10  : {map10  / total:.4f}")
    print(f"  MRR@10  : {mrr10  / total:.4f}")
    print("=" * 40)


def main():
    parser = argparse.ArgumentParser(
        description="MultiHop-RAG Retrieval Evaluation Script"
    )
    parser.add_argument(
        "--file", type=str, required=True,
        help="Path to retrieval results JSON file"
    )
    args = parser.parse_args()

    with open(args.file, "r", encoding="utf-8") as f:
        results = json.load(f)

    # Filter out null_query entries if present
    results = [r for r in results if r.get("question_type", "") != "null_query"]

    calculate_metrics(results)


if __name__ == "__main__":
    main()
