#!/usr/bin/env python3
"""
SPLADE Retrieval Evaluation on MultiHop-RAG
============================================
COL868 Project

Retriever: SPLADE-CoConder-EnsembleDistil (naver/splade-cocondenser-ensembledistil)
  - Learned sparse retrieval: BERT + MLM head → sparse vocabulary-space vectors
  - Combines lexical and semantic matching
  - log(1 + ReLU(MLM logits)) → sparse vector over vocabulary (30k dims)

Usage:
  python3 splade_evaluation.py --device cuda
  python3 splade_evaluation.py --device cuda --batch_size 16
  python3 splade_evaluation.py --device cpu  --batch_size 8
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

DATA_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
CORPUS_FILE  = os.path.join(DATA_DIR, "corpus.json")
QUERIES_FILE = os.path.join(DATA_DIR, "MultiHopRAG.json")
MODEL_ID     = "naver/splade-cocondenser-ensembledistil"


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & CHUNKING  (identical to bm25/ance pipeline)
# ─────────────────────────────────────────────────────────────────────────────
def load_corpus(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    print(f"[✓] Loaded {len(corpus)} articles.")
    return corpus


def load_queries(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        queries = json.load(f)
    queries = [q for q in queries if q.get("question_type") != "null_query"]
    type_counts = defaultdict(int)
    hop_counts  = defaultdict(int)
    for q in queries:
        type_counts[q.get("question_type", "unknown")] += 1
        hop_counts[len(q.get("evidence_list", []))] += 1
    print(f"[✓] Loaded {len(queries)} queries.")
    print(f"    Types : {dict(type_counts)}")
    print(f"    Hops  : {dict(sorted(hop_counts.items()))}")
    return queries


def sentence_split(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def chunk_article(body, chunk_size=256, chunk_overlap=50):
    sentences = sentence_split(body)
    if not sentences:
        return [body] if body.strip() else []
    chunks, cur_words, cur_count = [], [], 0
    for sent in sentences:
        words = sent.split()
        if cur_count + len(words) > chunk_size and cur_words:
            chunks.append(" ".join(cur_words))
            overlap    = cur_words[-chunk_overlap:] if chunk_overlap > 0 else []
            cur_words  = overlap + words
            cur_count  = len(cur_words)
        else:
            cur_words.extend(words)
            cur_count += len(words)
    if cur_words:
        chunks.append(" ".join(cur_words))
    return chunks or [body]


def prepare_passages(corpus, chunk_size=256):
    passages_raw  = []
    passages_meta = []
    for article in corpus:
        body         = article.get("body", "")
        title        = article.get("title", "")
        source       = article.get("source", "")
        published_at = article.get("published_at", "")
        for chunk in chunk_article(body, chunk_size=chunk_size):
            passages_raw.append(f"{title}. {chunk}")
            passages_meta.append(
                f"title: {title}\nsource: {source}\npublished_at: {published_at}\n\n{chunk}"
            )
    print(f"[✓] Created {len(passages_raw)} passages.")
    return passages_raw, passages_meta


# ─────────────────────────────────────────────────────────────────────────────
# SPLADE ENCODING
# ─────────────────────────────────────────────────────────────────────────────
def load_splade(device):
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    print(f"\n[↓] Loading SPLADE model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model     = AutoModelForMaskedLM.from_pretrained(MODEL_ID, use_safetensors=True)
    model.eval()
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[✓] Model loaded on '{device}'. Params: {n_params:,}")
    return tokenizer, model


def splade_encode_batch(model, tokenizer, texts, device, max_length=256):
    """Encode a list of texts → SPLADE sparse vectors (numpy float32)."""
    import torch
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        output = model(**encoded)
        # SPLADE aggregation: log(1 + ReLU(logits)).max over token dimension
        logits = output.logits                              # [B, seq_len, vocab]
        vecs   = torch.log(1 + torch.relu(logits))         # sparsify
        vecs   = vecs.max(dim=1).values                    # [B, vocab]
    return vecs.cpu().float().numpy()


def encode_all(model, tokenizer, texts, device, batch_size=32, desc=""):
    from tqdm import tqdm
    import scipy.sparse as sp

    print(f"\n[⟳] Encoding {len(texts)} {desc} (batch_size={batch_size})...")
    start   = time.time()
    all_vecs = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i + batch_size]
        vecs  = splade_encode_batch(model, tokenizer, batch, device)
        all_vecs.append(vecs)
    full   = np.vstack(all_vecs)                           # [N, vocab_size]
    elapsed = time.time() - start
    print(f"[✓] Done in {elapsed:.1f}s. Shape: {full.shape}")

    # Convert to scipy sparse (SPLADE vecs are naturally sparse)
    sparse = sp.csr_matrix(full)
    density = sparse.nnz / (full.shape[0] * full.shape[1])
    size_mb = (sparse.data.nbytes + sparse.indices.nbytes + sparse.indptr.nbytes) / (1024 * 1024)
    print(f"    Sparsity: {1-density:.2%} zeros  |  Sparse index size: {size_mb:.1f} MB")
    return sparse, elapsed, size_mb


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────
def run_retrieval(model, tokenizer, query_data, passage_sparse,
                  passages_meta, device, top_k=1000, batch_size=32):
    import scipy.sparse as sp
    from tqdm import tqdm

    query_texts = [q["query"] for q in query_data]
    print(f"\n[⟳] Encoding {len(query_texts)} queries...")
    query_sparse, _, _ = encode_all(
        model, tokenizer, query_texts, device, batch_size=batch_size, desc="queries"
    )

    print(f"[⟳] Scoring {len(query_texts)} queries against {passage_sparse.shape[0]} passages...")
    results   = []
    latencies = []

    for i, q in enumerate(tqdm(query_data)):
        q_vec = query_sparse[i]                             # [1, vocab]
        t0    = time.time()
        scores = (q_vec @ passage_sparse.T).toarray().flatten()  # [num_passages]
        top_idx = np.argsort(scores)[::-1][:top_k]
        latencies.append(time.time() - t0)

        retrieval_list = [
            {"text": passages_meta[j], "score": float(scores[j])}
            for j in top_idx
        ]
        results.append({
            "query":          q["query"],
            "answer":         q.get("answer", ""),
            "question_type":  q.get("question_type", ""),
            "retrieval_list": retrieval_list,
            "gold_list":      q.get("evidence_list", []),
        })

    avg_latency = float(np.mean(latencies))
    print(f"[✓] Retrieval done. Avg latency: {avg_latency*1000:.2f} ms/query")
    return results, avg_latency


# ─────────────────────────────────────────────────────────────────────────────
# METRICS  (identical to bm25 / ance scripts)
# ─────────────────────────────────────────────────────────────────────────────
def _norm(text):
    return text.replace(" ", "").replace("\n", "")


def compute_all_metrics(results):
    ml = defaultdict(list)
    for result in results:
        retrieved = [_norm(r["text"]) for r in result["retrieval_list"]]
        gold      = [_norm(g["fact"]) for g in result["gold_list"]]
        n_gold    = len(gold)
        if n_gold == 0:
            continue

        found_rank = {}
        for rank0, ret in enumerate(retrieved):
            rank = rank0 + 1
            for gi, gf in enumerate(gold):
                if gi not in found_rank and gf in ret:
                    found_rank[gi] = rank

        r10 = [r for r in found_rank.values() if r <= 10]
        ml["MRR@10"].append(1.0 / min(r10) if r10 else 0.0)

        for k in [50, 1000]:
            ml[f"Recall@{k}"].append(
                sum(1 for r in found_rank.values() if r <= k) / n_gold
            )

        dcg  = sum(1.0 / math.log2(r + 1) for r in found_rank.values() if r <= 10)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(n_gold, 10)))
        ml["NDCG@10"].append(dcg / idcg if idcg > 0 else 0.0)

        ap_sum, seen = 0.0, set()
        for rank in range(1, 11):
            if rank - 1 < len(retrieved):
                ret = retrieved[rank - 1]
                new = sum(1 for gi, gf in enumerate(gold)
                          if gf in ret and gi not in seen and not seen.add(gi))
                if new:
                    ap_sum += new / rank
        ml["MAP@10"].append(ap_sum / min(n_gold, 10))

        ml["Hits@10"].append(1.0 if any(r <= 10 for r in found_rank.values()) else 0.0)
        ml["Hits@4"].append(1.0  if any(r <= 4  for r in found_rank.values()) else 0.0)
        ml["Success@5"].append(1.0 if any(r <= 5 for r in found_rank.values()) else 0.0)

        for k in [10, 50, 1000]:
            ml[f"Chain_Recall@{k}"].append(
                1.0 if all(gi in found_rank and found_rank[gi] <= k
                           for gi in range(n_gold)) else 0.0
            )
        for k in [10, 50]:
            ml[f"Partial_Recall@{k}"].append(
                sum(1 for r in found_rank.values() if r <= k) / n_gold
            )

    return {k: sum(v) / len(v) if v else 0.0 for k, v in ml.items()}


def compute_metrics_by_type(results):
    groups = defaultdict(list)
    for r in results:
        groups[r.get("question_type", "unknown")].append(r)
    out = {}
    for qtype, grp in sorted(groups.items()):
        m = compute_all_metrics(grp)
        m["count"] = len(grp)
        out[qtype] = m
    return out


def compute_metrics_by_hops(results):
    groups = defaultdict(list)
    for r in results:
        groups[len(r.get("gold_list", []))].append(r)
    out = {}
    for n, grp in sorted(groups.items()):
        m = compute_all_metrics(grp)
        m["count"] = len(grp)
        out[n] = m
    return out


# ─────────────────────────────────────────────────────────────────────────────
# FAILURE ANALYSIS  (identical to bm25 / ance scripts)
# ─────────────────────────────────────────────────────────────────────────────
def failure_analysis(results, top_k=10):
    complete_failures, partial_failures, successes = [], [], []
    fail_by_type = defaultdict(lambda: {"fail": 0, "total": 0})
    fail_by_hops = defaultdict(lambda: {"fail": 0, "total": 0})
    miss_pos     = defaultdict(int)
    found_ranks_all = []
    scores = {"success": [], "failure": []}

    for result in results:
        retrieved  = [_norm(r["text"]) for r in result["retrieval_list"][:top_k]]
        ret_scores = [r["score"]       for r in result["retrieval_list"][:top_k]]
        gold       = [_norm(g["fact"]) for g in result["gold_list"]]
        n_gold     = len(gold)
        qtype      = result.get("question_type", "unknown")

        fail_by_type[qtype]["total"] += 1
        fail_by_hops[n_gold]["total"] += 1

        found = {}
        for rank, ret in enumerate(retrieved, 1):
            for gi, gf in enumerate(gold):
                if gi not in found and gf in ret:
                    found[gi] = rank

        n_found = len(found)
        missing = [i for i in range(n_gold) if i not in found]
        entry = {
            "query":             result["query"],
            "question_type":     qtype,
            "n_hops":            n_gold,
            "found":             n_found,
            "found_ranks":       dict(found),
            "missing_hop_indices": [i + 1 for i in missing],
            "top1_score":        ret_scores[0] if ret_scores else 0,
            "gold_facts_preview": [g["fact"][:120] for g in result["gold_list"]],
        }

        if n_found == 0:
            complete_failures.append(entry)
            fail_by_type[qtype]["fail"] += 1
            fail_by_hops[n_gold]["fail"] += 1
            for i in range(n_gold): miss_pos[i + 1] += 1
            if ret_scores: scores["failure"].append(ret_scores[0])
        elif n_found < n_gold:
            partial_failures.append(entry)
            fail_by_type[qtype]["fail"] += 1
            fail_by_hops[n_gold]["fail"] += 1
            for i in missing: miss_pos[i + 1] += 1
            found_ranks_all.extend(found.values())
            if ret_scores: scores["failure"].append(ret_scores[0])
        else:
            successes.append(entry)
            found_ranks_all.extend(found.values())
            if ret_scores: scores["success"].append(ret_scores[0])

    total = len(results)
    summary = {
        "total_queries":         total,
        "complete_failures":     len(complete_failures),
        "complete_failure_rate": len(complete_failures) / total,
        "partial_failures":      len(partial_failures),
        "partial_failure_rate":  len(partial_failures) / total,
        "successes":             len(successes),
        "success_rate":          len(successes) / total,
        "avg_rank_of_found":     float(np.mean(found_ranks_all)) if found_ranks_all else 0,
        "median_rank_of_found":  float(np.median(found_ranks_all)) if found_ranks_all else 0,
        "failure_rate_by_type":  {
            k: v["fail"] / v["total"] if v["total"] > 0 else 0
            for k, v in fail_by_type.items()},
        "failure_rate_by_hops":  {
            str(k): v["fail"] / v["total"] if v["total"] > 0 else 0
            for k, v in sorted(fail_by_hops.items())},
        "missing_hop_distribution": dict(sorted(miss_pos.items())),
        "avg_top1_score_success": float(np.mean(scores["success"])) if scores["success"] else 0,
        "avg_top1_score_failure": float(np.mean(scores["failure"])) if scores["failure"] else 0,
    }
    return {
        "summary":                  summary,
        "complete_failures_sample": complete_failures[:25],
        "partial_failures_sample":  partial_failures[:25],
        "successes_sample":         successes[:10],
    }


# ─────────────────────────────────────────────────────────────────────────────
# PRINTING
# ─────────────────────────────────────────────────────────────────────────────
def sec(title):
    print(f"\n{'='*70}\n  {title}\n{'='*70}")


def print_metrics(m, title=""):
    if title: sec(title)
    groups = [
        ("Standard IR Metrics",
         ["MRR@10", "Recall@50", "Recall@1000", "NDCG@10"]),
        ("MultiHop-RAG Paper Metrics",
         ["MRR@10", "MAP@10", "Hits@10", "Hits@4"]),
        ("Multi-Hop Specific Metrics",
         ["Success@5", "Chain_Recall@10", "Chain_Recall@50", "Chain_Recall@1000",
          "Partial_Recall@10", "Partial_Recall@50"]),
    ]
    for gname, keys in groups:
        print(f"\n  {gname}:\n  {'─'*45}")
        for k in keys:
            if k in m:
                print(f"    {k:28s} {m[k]:.4f}")


def print_efficiency(eff):
    sec("Efficiency Metrics")
    print(f"    {'Query Latency':28s} {eff['query_latency_ms']:.2f} ms/query")
    print(f"    {'Index Size (sparse)':28s} {eff['index_size_mb']:.2f} MB")
    print(f"    {'Total Indexing Time':28s} {eff['total_indexing_time_s']:.2f} s")
    print(f"    {'Num Passages':28s} {eff['num_passages']}")
    print(f"    {'Model':28s} {eff['model']}")
    print(f"    {'Device':28s} {eff['device']}")


def print_failure(fa):
    sec("Failure Analysis (top-10 retrieval)")
    s = fa["summary"]
    print(f"\n  Overview:")
    print(f"    {'Total Queries':30s} {s['total_queries']}")
    print(f"    {'Complete Failures (0 found)':30s} {s['complete_failures']} ({s['complete_failure_rate']:.1%})")
    print(f"    {'Partial Failures':30s} {s['partial_failures']} ({s['partial_failure_rate']:.1%})")
    print(f"    {'Full Successes':30s} {s['successes']} ({s['success_rate']:.1%})")
    print(f"    {'Avg Rank of Found Evidence':30s} {s['avg_rank_of_found']:.1f}")
    print(f"    {'Median Rank of Found Evidence':30s} {s['median_rank_of_found']:.1f}")
    print(f"    {'Avg Top-1 Score (success)':30s} {s['avg_top1_score_success']:.4f}")
    print(f"    {'Avg Top-1 Score (failure)':30s} {s['avg_top1_score_failure']:.4f}")

    print("\n  Failure Rate by Question Type:")
    for qt, r in sorted(s["failure_rate_by_type"].items()):
        print(f"    {qt:35s} {r:.1%}")

    print("\n  Failure Rate by Number of Hops:")
    for nh, r in sorted(s["failure_rate_by_hops"].items()):
        print(f"    {nh} hops: {r:.1%}")

    print("\n  Missing Hop Position Distribution:")
    for hop, cnt in sorted(s["missing_hop_distribution"].items()):
        print(f"    Evidence #{hop}: missing {cnt} times")

    cf = fa.get("complete_failures_sample", [])
    if cf:
        print(f"\n  ── Sample Complete Failures (first 5 of {s['complete_failures']}) ──")
        for i, item in enumerate(cf[:5]):
            print(f"\n    [{i+1}] Type={item['question_type']}, Hops={item['n_hops']}, Top1Score={item['top1_score']:.4f}")
            print(f"        Q: {item['query'][:100]}...")
            for j, fact in enumerate(item["gold_facts_preview"]):
                print(f"        Gold[{j+1}]: {fact[:100]}...")

    pf = fa.get("partial_failures_sample", [])
    if pf:
        print(f"\n  ── Sample Partial Failures (first 5 of {s['partial_failures']}) ──")
        for i, item in enumerate(pf[:5]):
            print(f"\n    [{i+1}] Type={item['question_type']}, Found={item['found']}/{item['n_hops']}, Missing: {item['missing_hop_indices']}")
            print(f"        Q: {item['query'][:100]}...")
            print(f"        Found at ranks: {item['found_ranks']}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SPLADE Evaluation on MultiHop-RAG")
    parser.add_argument("--device",     type=str, default="cuda")
    parser.add_argument("--topk",       type=int, default=1000)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for f in [CORPUS_FILE, QUERIES_FILE]:
        if not os.path.exists(f):
            print(f"[✗] Missing: {f}"); sys.exit(1)

    sec("LOADING DATA")
    corpus  = load_corpus(CORPUS_FILE)
    queries = load_queries(QUERIES_FILE)

    sec("PREPARING PASSAGES")
    passages_raw, passages_meta = prepare_passages(corpus, args.chunk_size)

    sec("LOADING SPLADE MODEL")
    tokenizer, model = load_splade(args.device)

    sec("INDEXING PHASE")
    t_index_start = time.time()
    passage_sparse, encoding_time, size_mb = encode_all(
        model, tokenizer, passages_raw, args.device,
        batch_size=args.batch_size, desc="passages"
    )
    total_indexing = time.time() - t_index_start

    sec("RETRIEVAL PHASE")
    results, avg_latency = run_retrieval(
        model, tokenizer, queries, passage_sparse,
        passages_meta, args.device, top_k=args.topk, batch_size=args.batch_size
    )

    sec("COMPUTING METRICS")
    overall = compute_all_metrics(results)
    by_type = compute_metrics_by_type(results)
    by_hops = compute_metrics_by_hops(results)

    efficiency = {
        "query_latency_ms":      avg_latency * 1000,
        "index_size_mb":         size_mb,
        "total_indexing_time_s": total_indexing,
        "num_passages":          len(passages_raw),
        "model":                 MODEL_ID,
        "device":                args.device,
    }

    fa = failure_analysis(results, top_k=10)

    print_metrics(overall, "RESULTS: SPLADE on MultiHop-RAG")

    print("\n  ── Metrics by Question Type ──")
    for qtype, m in by_type.items():
        count = m.pop("count", 0)
        print(f"\n  [{qtype}] (n={count})")
        for k in ["MRR@10","MAP@10","Hits@10","Hits@4","Chain_Recall@10",
                  "Partial_Recall@10","Success@5","NDCG@10"]:
            if k in m:
                print(f"    {k:28s} {m[k]:.4f}")

    print("\n  ── Metrics by Number of Hops ──")
    for nhops, m in by_hops.items():
        count = m.pop("count", 0)
        print(f"\n  [{nhops}-hop queries] (n={count})")
        for k in ["MRR@10","MAP@10","Hits@10","Chain_Recall@10",
                  "Partial_Recall@10","Recall@50"]:
            if k in m:
                print(f"    {k:28s} {m[k]:.4f}")

    print_efficiency(efficiency)
    print_failure(fa)

    # Save
    save_data = {
        "model": MODEL_ID,
        "config": {
            "topk": args.topk, "chunk_size": args.chunk_size,
            "batch_size": args.batch_size, "device": args.device
        },
        "overall_metrics":          overall,
        "metrics_by_question_type": by_type,
        "metrics_by_hops":          {str(k): v for k, v in by_hops.items()},
        "efficiency":               efficiency,
        "failure_analysis":         fa,
    }
    results_file = os.path.join(OUTPUT_DIR, "results_splade.json")
    with open(results_file, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n[✓] Full results  → {results_file}")

    raw_file = os.path.join(OUTPUT_DIR, "splade_retrieval_test.json")
    with open(raw_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Raw retrieval → {raw_file}")
    print(f"    (Run: python3 retrieval_evaluate.py --file {raw_file})")


if __name__ == "__main__":
    main()
