#!/usr/bin/env python3
"""
Dense Retrieval (RocketQA) Evaluation on MultiHop-RAG
==================================================
COL868 Project - Evaluating Multi-Hop Retrieval Capabilities

Baseline: RocketQA v2 (English Dense Bi-Encoder)
  - Trained on MS MARCO with cross-batch negatives and denoised hard negatives.
  - Weights from: rocketqa/rocketqa-v2-en-de-base-msmarco
  - Uses BERT-base backbone, 768-dim embeddings.

Dataset: MultiHop-RAG (Tang & Yang, COLM 2024)
  - 2556 multi-hop queries over news articles
  - Each query requires 2-4 supporting evidence passages

Metrics computed:
  Standard IR:       MRR@10, Recall@50, Recall@1000, NDCG@10
  MultiHop-RAG:      MRR@10, MAP@10, Hits@10, Hits@4
  Multi-hop:         Chain Recall@k, Partial Recall@k, Success@5
  Efficiency:        Query latency (ms), Index size (MB), Indexing time (s)

Usage:
  python3 run_evaluation.py --model ance --device cuda
  python3 run_evaluation.py --model ance --device cpu --batch_size 16
"""

import os
import sys
import json
import time
import math
import argparse
import re
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

CORPUS_FILE = os.path.join(DATA_DIR, "corpus.json")
QUERIES_FILE = os.path.join(DATA_DIR, "MultiHopRAG.json")

MODEL_MAP = {
    "rocket": "sentence-transformers/msmarco-roberta-base-ance-firstp",
    "ance": "sentence-transformers/msmarco-roberta-base-ance-firstp",
    "tasb": "sentence-transformers/msmarco-distilbert-base-tas-b",
    "bge": "BAAI/bge-base-en-v1.5",
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & CHUNKING
# ─────────────────────────────────────────────────────────────────────────────
def load_corpus(filepath: str) -> List[Dict]:
    """Load corpus articles from MultiHop-RAG corpus.json."""
    with open(filepath, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    print(f"[✓] Loaded {len(corpus)} articles from corpus.")
    return corpus


def load_queries(filepath: str) -> List[Dict]:
    """Load queries with ground truth from MultiHopRAG.json."""
    with open(filepath, "r", encoding="utf-8") as f:
        queries = json.load(f)
    # Filter null_query type (as the original eval script does)
    queries = [q for q in queries if q.get("question_type") != "null_query"]
    print(f"[✓] Loaded {len(queries)} queries (excluding null_query).")

    # Report query type distribution
    type_counts = defaultdict(int)
    hop_counts = defaultdict(int)
    for q in queries:
        type_counts[q.get("question_type", "unknown")] += 1
        hop_counts[len(q.get("evidence_list", []))] += 1
    print(f"    Query types: {dict(type_counts)}")
    print(f"    Hops distribution: {dict(sorted(hop_counts.items()))}")
    return queries


def sentence_split(text: str) -> List[str]:
    """Split text into sentences using regex."""
    # Split on sentence-ending punctuation followed by space or end
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_article(body: str, chunk_size: int = 256, chunk_overlap: int = 50) -> List[str]:
    """
    Split article body into word-level chunks.
    Tries to split on sentence boundaries when possible.
    chunk_size and chunk_overlap are in words.
    """
    sentences = sentence_split(body)
    if not sentences:
        return [body] if body.strip() else []

    chunks = []
    current_chunk_words = []
    current_word_count = 0

    for sent in sentences:
        sent_words = sent.split()
        # If adding this sentence exceeds chunk_size, save current chunk
        if current_word_count + len(sent_words) > chunk_size and current_chunk_words:
            chunks.append(" ".join(current_chunk_words))
            # Keep overlap words
            overlap_words = current_chunk_words[-chunk_overlap:] if chunk_overlap > 0 else []
            current_chunk_words = overlap_words + sent_words
            current_word_count = len(current_chunk_words)
        else:
            current_chunk_words.extend(sent_words)
            current_word_count += len(sent_words)

    # Don't forget the last chunk
    if current_chunk_words:
        chunks.append(" ".join(current_chunk_words))

    return chunks if chunks else [body]


def prepare_passages(corpus: List[Dict], chunk_size: int = 256) -> Tuple[List[str], List[str]]:
    """
    Chunk corpus into passages with metadata prefix.
    Returns:
        passages_for_encoding: list of raw text for encoding
        passages_with_metadata: list of text with metadata (for evaluation matching)
    """
    passages_for_encoding = []
    passages_with_metadata = []

    for article in corpus:
        body = article.get("body", "")
        title = article.get("title", "")
        source = article.get("source", "")
        published_at = article.get("published_at", "")

        chunks = chunk_article(body, chunk_size=chunk_size)

        for chunk in chunks:
            # For encoding: include title as it helps retrieval
            encode_text = f"{title}. {chunk}"
            passages_for_encoding.append(encode_text)

            # For evaluation matching: include metadata (matches LlamaIndex MetadataMode.LLM)
            metadata_text = (
                f"title: {title}\n"
                f"source: {source}\n"
                f"published_at: {published_at}\n\n"
                f"{chunk}"
            )
            passages_with_metadata.append(metadata_text)

    print(f"[✓] Created {len(passages_for_encoding)} passages from {len(corpus)} articles "
          f"(chunk_size={chunk_size} words).")
    return passages_for_encoding, passages_with_metadata


# ─────────────────────────────────────────────────────────────────────────────
# MODEL & INDEX
# ─────────────────────────────────────────────────────────────────────────────
def load_model(model_name: str, device: str):
    """Load sentence-transformers model."""
    from sentence_transformers import SentenceTransformer

    model_path = MODEL_MAP.get(model_name, model_name)
    print(f"\n[↓] Loading model: {model_path}")
    model = SentenceTransformer(model_path, device=device)
    print(f"[✓] Model loaded on '{device}'. "
          f"Params: {sum(p.numel() for p in model.parameters()):,}")
    return model, model_path


def encode_passages(model, passages: List[str], batch_size: int = 32) -> Tuple[np.ndarray, float]:
    """Encode all passages, return embeddings and time taken."""
    print(f"\n[⟳] Encoding {len(passages)} passages (batch_size={batch_size})...")
    start = time.time()
    embeddings = model.encode(
        passages,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    elapsed = time.time() - start
    print(f"[✓] Encoding done in {elapsed:.1f}s. Shape: {embeddings.shape}")
    return embeddings, elapsed


def build_faiss_index(embeddings: np.ndarray) -> Tuple:
    """Build FAISS index (flat inner product since embeddings are normalized)."""
    import faiss

    start = time.time()
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    build_time = time.time() - start

    index_size_mb = embeddings.nbytes / (1024 * 1024)
    print(f"[✓] FAISS index: {embeddings.shape[0]} vectors × {dim}d, "
          f"{index_size_mb:.1f} MB, built in {build_time:.2f}s")
    return index, build_time, index_size_mb


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────
def run_retrieval(model, index, queries: List[Dict],
                  passages_with_metadata: List[str],
                  top_k: int = 1000, batch_size: int = 32) -> Tuple[List[Dict], float]:
    """Run retrieval for all queries. Returns results list and avg latency."""
    from tqdm import tqdm

    query_texts = [q["query"] for q in queries]

    print(f"\n[⟳] Encoding {len(query_texts)} queries...")
    start = time.time()
    query_embeddings = model.encode(
        query_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    print(f"[⟳] Searching FAISS index (top_k={top_k})...")
    scores, indices = index.search(query_embeddings.astype(np.float32), top_k)
    total_time = time.time() - start
    avg_latency = total_time / len(query_texts)

    # Build results in the same format as the MultiHop-RAG evaluation script
    results = []
    for i, q in enumerate(queries):
        retrieval_list = []
        for j in range(top_k):
            idx = int(indices[i][j])
            if idx < 0:
                break
            retrieval_list.append({
                "text": passages_with_metadata[idx],
                "score": float(scores[i][j]),
            })
        results.append({
            "query": q["query"],
            "answer": q.get("answer", ""),
            "question_type": q.get("question_type", ""),
            "retrieval_list": retrieval_list,
            "gold_list": q.get("evidence_list", []),
        })

    print(f"[✓] Retrieval done. Avg latency: {avg_latency * 1000:.1f} ms/query")
    return results, avg_latency


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
def _normalize(text: str) -> str:
    """Normalize text for matching (same as MultiHop-RAG eval)."""
    return text.replace(" ", "").replace("\n", "")


def compute_all_metrics(results: List[Dict]) -> Dict[str, float]:
    """
    Compute ALL requested metrics:
      Standard IR:   MRR@10, Recall@50, Recall@1000, NDCG@10
      MultiHop-RAG:  MRR@10, MAP@10, Hits@10, Hits@4
      Multi-hop:     Chain_Recall@10/50/1000, Partial_Recall@10/50, Success@5
    """
    metric_lists = defaultdict(list)

    for result in results:
        retrieved_texts = [_normalize(r["text"]) for r in result["retrieval_list"]]
        gold_facts = [_normalize(g["fact"]) for g in result["gold_list"]]
        n_gold = len(gold_facts)

        if n_gold == 0:
            continue

        # ── Find first rank at which each gold fact appears ──
        gold_found_rank = {}  # gold_index -> first rank (1-indexed)
        for rank_0, ret_text in enumerate(retrieved_texts):
            rank = rank_0 + 1
            for g_idx, gf in enumerate(gold_facts):
                if g_idx not in gold_found_rank and gf in ret_text:
                    gold_found_rank[g_idx] = rank

        # ── MRR@10 ──
        relevant_ranks_10 = [r for r in gold_found_rank.values() if r <= 10]
        first_rel = min(relevant_ranks_10) if relevant_ranks_10 else None
        metric_lists["MRR@10"].append(1.0 / first_rel if first_rel else 0.0)

        # ── Recall@k ──
        for k in [50, 1000]:
            found = sum(1 for r in gold_found_rank.values() if r <= k)
            metric_lists[f"Recall@{k}"].append(found / n_gold)

        # ── NDCG@10 ──
        dcg = sum(1.0 / math.log2(r + 1) for r in gold_found_rank.values() if r <= 10)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(n_gold, 10)))
        metric_lists["NDCG@10"].append(dcg / idcg if idcg > 0 else 0.0)

        # ── MAP@10 (matching MultiHop-RAG evaluation code exactly) ──
        ap_sum = 0.0
        found_so_far = set()
        for rank in range(1, 11):
            if rank - 1 < len(retrieved_texts):
                ret_text = retrieved_texts[rank - 1]
                new_found = 0
                for g_idx, gf in enumerate(gold_facts):
                    if gf in ret_text and g_idx not in found_so_far:
                        new_found += 1
                        found_so_far.add(g_idx)
                if new_found > 0:
                    ap_sum += new_found / rank
        metric_lists["MAP@10"].append(ap_sum / min(n_gold, 10))

        # ── Hits@10, Hits@4 ──
        metric_lists["Hits@10"].append(1.0 if any(r <= 10 for r in gold_found_rank.values()) else 0.0)
        metric_lists["Hits@4"].append(1.0 if any(r <= 4 for r in gold_found_rank.values()) else 0.0)

        # ── Success@5 ──
        metric_lists["Success@5"].append(1.0 if any(r <= 5 for r in gold_found_rank.values()) else 0.0)

        # ── Chain Recall@k (ALL gold facts retrieved in top-k) ──
        for k in [10, 50, 1000]:
            all_found = all(
                g_idx in gold_found_rank and gold_found_rank[g_idx] <= k
                for g_idx in range(n_gold)
            )
            metric_lists[f"Chain_Recall@{k}"].append(1.0 if all_found else 0.0)

        # ── Partial Recall@k (fraction of hops retrieved in top-k) ──
        for k in [10, 50]:
            found = sum(1 for r in gold_found_rank.values() if r <= k)
            metric_lists[f"Partial_Recall@{k}"].append(found / n_gold)

    # Average
    return {k: sum(v) / len(v) if v else 0.0 for k, v in metric_lists.items()}


def compute_metrics_by_type(results: List[Dict]) -> Dict[str, Dict]:
    """Compute metrics broken down by question type."""
    groups = defaultdict(list)
    for r in results:
        groups[r.get("question_type", "unknown")].append(r)

    by_type = {}
    for qtype, group in sorted(groups.items()):
        m = compute_all_metrics(group)
        m["count"] = len(group)
        by_type[qtype] = m
    return by_type


def compute_metrics_by_hops(results: List[Dict]) -> Dict[int, Dict]:
    """Compute metrics broken down by number of evidence hops."""
    groups = defaultdict(list)
    for r in results:
        n_hops = len(r.get("gold_list", []))
        groups[n_hops].append(r)

    by_hops = {}
    for n_hops, group in sorted(groups.items()):
        m = compute_all_metrics(group)
        m["count"] = len(group)
        by_hops[n_hops] = m
    return by_hops


# ─────────────────────────────────────────────────────────────────────────────
# FAILURE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def failure_analysis(results: List[Dict], top_k: int = 10) -> Dict:
    """
    Detailed failure analysis:
    - Complete failures: no gold evidence in top-k
    - Partial failures: some but not all gold evidence found
    - Breakdown by query type, hop count
    - Which hop position is most commonly missed
    - Sample failures for qualitative analysis
    """
    complete_failures = []
    partial_failures = []
    successes = []
    failure_by_type = defaultdict(lambda: {"fail": 0, "total": 0})
    failure_by_hops = defaultdict(lambda: {"fail": 0, "total": 0})
    missing_hop_pos = defaultdict(int)
    found_ranks_all = []
    score_distributions = {"success_scores": [], "failure_scores": []}

    for result in results:
        retrieved = [_normalize(r["text"]) for r in result["retrieval_list"][:top_k]]
        ret_scores = [r["score"] for r in result["retrieval_list"][:top_k]]
        gold_facts = [_normalize(g["fact"]) for g in result["gold_list"]]
        n_gold = len(gold_facts)
        qtype = result.get("question_type", "unknown")

        failure_by_type[qtype]["total"] += 1
        failure_by_hops[n_gold]["total"] += 1

        # Find which gold facts are retrieved
        found = {}
        for rank, ret_text in enumerate(retrieved, 1):
            for g_idx, gf in enumerate(gold_facts):
                if g_idx not in found and gf in ret_text:
                    found[g_idx] = rank

        n_found = len(found)
        missing_indices = [i for i in range(n_gold) if i not in found]

        entry = {
            "query": result["query"],
            "question_type": qtype,
            "n_hops": n_gold,
            "found": n_found,
            "found_ranks": dict(found),
            "missing_hop_indices": [i + 1 for i in missing_indices],
            "top1_score": ret_scores[0] if ret_scores else 0,
            "gold_facts_preview": [g["fact"][:120] for g in result["gold_list"]],
        }

        if n_found == 0:
            complete_failures.append(entry)
            failure_by_type[qtype]["fail"] += 1
            failure_by_hops[n_gold]["fail"] += 1
            for i in range(n_gold):
                missing_hop_pos[i + 1] += 1
            if ret_scores:
                score_distributions["failure_scores"].append(ret_scores[0])
        elif n_found < n_gold:
            partial_failures.append(entry)
            failure_by_type[qtype]["fail"] += 1
            failure_by_hops[n_gold]["fail"] += 1
            for i in missing_indices:
                missing_hop_pos[i + 1] += 1
            found_ranks_all.extend(found.values())
            if ret_scores:
                score_distributions["failure_scores"].append(ret_scores[0])
        else:
            successes.append(entry)
            found_ranks_all.extend(found.values())
            if ret_scores:
                score_distributions["success_scores"].append(ret_scores[0])

    # Build summary
    total = len(results)
    summary = {
        "total_queries": total,
        "complete_failures": len(complete_failures),
        "complete_failure_rate": len(complete_failures) / total,
        "partial_failures": len(partial_failures),
        "partial_failure_rate": len(partial_failures) / total,
        "successes": len(successes),
        "success_rate": len(successes) / total,
        "avg_rank_of_found": float(np.mean(found_ranks_all)) if found_ranks_all else 0,
        "median_rank_of_found": float(np.median(found_ranks_all)) if found_ranks_all else 0,
        "failure_rate_by_type": {
            k: v["fail"] / v["total"] if v["total"] > 0 else 0
            for k, v in failure_by_type.items()
        },
        "failure_rate_by_hops": {
            str(k): v["fail"] / v["total"] if v["total"] > 0 else 0
            for k, v in sorted(failure_by_hops.items())
        },
        "missing_hop_distribution": dict(sorted(missing_hop_pos.items())),
        "avg_top1_score_success": float(np.mean(score_distributions["success_scores"]))
            if score_distributions["success_scores"] else 0,
        "avg_top1_score_failure": float(np.mean(score_distributions["failure_scores"]))
            if score_distributions["failure_scores"] else 0,
    }

    return {
        "summary": summary,
        "complete_failures_sample": complete_failures[:25],
        "partial_failures_sample": partial_failures[:25],
        "successes_sample": successes[:10],
    }


# ─────────────────────────────────────────────────────────────────────────────
# PRINTING
# ─────────────────────────────────────────────────────────────────────────────
def print_section(title: str):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_metrics(metrics: Dict, title: str = ""):
    if title:
        print_section(title)

    groups = [
        ("Standard IR Metrics", ["MRR@10", "Recall@50", "Recall@1000", "NDCG@10"]),
        ("MultiHop-RAG Paper Metrics", ["MRR@10", "MAP@10", "Hits@10", "Hits@4"]),
        ("Multi-Hop Specific Metrics", [
            "Success@5",
            "Chain_Recall@10", "Chain_Recall@50", "Chain_Recall@1000",
            "Partial_Recall@10", "Partial_Recall@50",
        ]),
    ]
    for group_name, keys in groups:
        print(f"\n  {group_name}:")
        print(f"  {'─' * 45}")
        for k in keys:
            if k in metrics:
                print(f"    {k:28s} {metrics[k]:.4f}")


def print_efficiency(eff: Dict):
    print_section("Efficiency Metrics")
    print(f"    {'Query Latency':28s} {eff['query_latency_ms']:.2f} ms/query")
    print(f"    {'Index Size (embeddings)':28s} {eff['index_size_mb']:.2f} MB")
    print(f"    {'Total Indexing Time':28s} {eff['total_indexing_time_s']:.2f} s")
    print(f"    {'  └ Passage Encoding':28s} {eff['encoding_time_s']:.2f} s")
    print(f"    {'  └ FAISS Build':28s} {eff['faiss_build_time_s']:.2f} s")
    print(f"    {'Num Passages':28s} {eff['num_passages']}")
    print(f"    {'Embedding Dimension':28s} {eff['embedding_dim']}")
    print(f"    {'Model Parameters':28s} {eff['model_params']}")
    print(f"    {'Device':28s} {eff['device']}")


def print_failure_analysis(fa: Dict):
    print_section("Failure Analysis (top-10 retrieval)")
    s = fa["summary"]

    print(f"\n  Overview:")
    print(f"    {'Total Queries':30s} {s['total_queries']}")
    print(f"    {'Complete Failures (0 found)':30s} {s['complete_failures']} "
          f"({s['complete_failure_rate']:.1%})")
    print(f"    {'Partial Failures (some found)':30s} {s['partial_failures']} "
          f"({s['partial_failure_rate']:.1%})")
    print(f"    {'Full Successes (all found)':30s} {s['successes']} "
          f"({s['success_rate']:.1%})")
    print(f"    {'Avg Rank of Found Evidence':30s} {s['avg_rank_of_found']:.1f}")
    print(f"    {'Median Rank of Found Evidence':30s} {s['median_rank_of_found']:.1f}")
    print(f"    {'Avg Top-1 Score (success)':30s} {s['avg_top1_score_success']:.4f}")
    print(f"    {'Avg Top-1 Score (failure)':30s} {s['avg_top1_score_failure']:.4f}")

    print(f"\n  Failure Rate by Question Type:")
    for qtype, rate in sorted(s["failure_rate_by_type"].items()):
        print(f"    {qtype:35s} {rate:.1%}")

    print(f"\n  Failure Rate by Number of Hops Required:")
    for nhops, rate in sorted(s["failure_rate_by_hops"].items()):
        print(f"    {nhops} hops: {rate:.1%}")

    print(f"\n  Missing Hop Position Distribution:")
    print(f"    (Which evidence piece is most often NOT retrieved)")
    for hop, count in sorted(s["missing_hop_distribution"].items()):
        print(f"    Evidence #{hop}: missing {count} times")

    # Sample complete failures
    cf = fa.get("complete_failures_sample", [])
    if cf:
        print(f"\n  ── Sample Complete Failures (first 5 of {s['complete_failures']}) ──")
        for i, item in enumerate(cf[:5]):
            print(f"\n    [{i+1}] Type={item['question_type']}, Hops={item['n_hops']}, "
                  f"Top1Score={item['top1_score']:.4f}")
            print(f"        Q: {item['query'][:100]}...")
            for j, fact in enumerate(item["gold_facts_preview"]):
                print(f"        Gold[{j+1}]: {fact[:100]}...")

    # Sample partial failures
    pf = fa.get("partial_failures_sample", [])
    if pf:
        print(f"\n  ── Sample Partial Failures (first 5 of {s['partial_failures']}) ──")
        for i, item in enumerate(pf[:5]):
            print(f"\n    [{i+1}] Type={item['question_type']}, "
                  f"Found={item['found']}/{item['n_hops']}, "
                  f"Missing hops: {item['missing_hop_indices']}")
            print(f"        Q: {item['query'][:100]}...")
            print(f"        Found at ranks: {item['found_ranks']}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Dense Retrieval Evaluation on MultiHop-RAG"
    )
    parser.add_argument("--model", type=str, default="rocket",
                        choices=list(MODEL_MAP.keys()),
                        help="Model to use (default: rocket)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda or cpu (default: cuda)")
    parser.add_argument("--topk", type=int, default=1000,
                        help="Top-k passages to retrieve (default: 1000)")
    parser.add_argument("--chunk_size", type=int, default=256,
                        help="Chunk size in words (default: 256)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for encoding (default: 32)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Verify data exists ──
    if not os.path.exists(CORPUS_FILE) or not os.path.exists(QUERIES_FILE):
        print(f"[✗] Data files not found. Run setup.sh first or place files in {DATA_DIR}/")
        print(f"    Expected: {CORPUS_FILE}")
        print(f"    Expected: {QUERIES_FILE}")
        sys.exit(1)

    # ── Load data ──
    print_section("LOADING DATA")
    corpus = load_corpus(CORPUS_FILE)
    queries = load_queries(QUERIES_FILE)

    # ── Prepare passages ──
    print_section("PREPARING PASSAGES")
    passages_for_encoding, passages_with_metadata = prepare_passages(
        corpus, chunk_size=args.chunk_size
    )

    # ── Load model ──
    print_section("LOADING MODEL")
    model, model_path = load_model(args.model, args.device)
    n_params = sum(p.numel() for p in model.parameters())

    # ── Index (measure efficiency) ──
    print_section("INDEXING PHASE")
    total_index_start = time.time()
    embeddings, encoding_time = encode_passages(
        model, passages_for_encoding, batch_size=args.batch_size
    )
    index, faiss_time, index_size_mb = build_faiss_index(embeddings)
    total_indexing_time = time.time() - total_index_start

    # ── Retrieve ──
    print_section("RETRIEVAL PHASE")
    results, avg_latency = run_retrieval(
        model, index, queries, passages_with_metadata,
        top_k=args.topk, batch_size=args.batch_size
    )

    # ── Compute metrics ──
    print_section("COMPUTING METRICS")
    overall = compute_all_metrics(results)
    by_type = compute_metrics_by_type(results)
    by_hops = compute_metrics_by_hops(results)

    efficiency = {
        "query_latency_ms": avg_latency * 1000,
        "index_size_mb": index_size_mb,
        "total_indexing_time_s": total_indexing_time,
        "encoding_time_s": encoding_time,
        "faiss_build_time_s": faiss_time,
        "num_passages": len(passages_for_encoding),
        "embedding_dim": int(embeddings.shape[1]),
        "model": model_path,
        "model_params": f"{n_params:,}",
        "device": args.device,
    }

    fa = failure_analysis(results, top_k=10)

    # ── Print everything ──
    print_metrics(overall, f"RESULTS: {args.model.upper()} on MultiHop-RAG")

    print(f"\n  ── Metrics by Question Type ──")
    for qtype, m in by_type.items():
        count = m.pop("count", 0)
        print(f"\n  [{qtype}] (n={count})")
        for k in ["MRR@10", "MAP@10", "Hits@10", "Hits@4", "Chain_Recall@10",
                   "Partial_Recall@10", "Success@5", "NDCG@10"]:
            if k in m:
                print(f"    {k:28s} {m[k]:.4f}")

    print(f"\n  ── Metrics by Number of Hops ──")
    for nhops, m in by_hops.items():
        count = m.pop("count", 0)
        print(f"\n  [{nhops}-hop queries] (n={count})")
        for k in ["MRR@10", "MAP@10", "Hits@10", "Chain_Recall@10",
                   "Partial_Recall@10", "Recall@50"]:
            if k in m:
                print(f"    {k:28s} {m[k]:.4f}")

    print_efficiency(efficiency)
    print_failure_analysis(fa)

    # ── Save results ──
    save_data = {
        "model": model_path,
        "model_alias": args.model,
        "config": {
            "topk": args.topk,
            "chunk_size": args.chunk_size,
            "batch_size": args.batch_size,
            "device": args.device,
        },
        "overall_metrics": overall,
        "metrics_by_question_type": by_type,
        "metrics_by_hops": {str(k): v for k, v in by_hops.items()},
        "efficiency": efficiency,
        "failure_analysis": fa,
    }

    results_file = os.path.join(OUTPUT_DIR, f"results_{args.model}.json")
    with open(results_file, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n[✓] Full results → {results_file}")

    # Save raw retrieval results (compatible with MultiHop-RAG eval script)
    raw_file = os.path.join(OUTPUT_DIR, f"{args.model}_retrieval_test.json")
    with open(raw_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Raw retrieval → {raw_file}")
    print(f"    (Run: python3 retrieval_evaluate.py --file {raw_file})")


if __name__ == "__main__":
    main()
