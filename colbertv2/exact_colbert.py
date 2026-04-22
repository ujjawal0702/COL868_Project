
import pandas as pd
import json
import time
import torch
import math
from collections import defaultdict
from transformers import AutoTokenizer

queries_df = pd.read_json("hf://datasets/yixuantt/MultiHopRAG/MultiHopRAG.json")
corpus_df = pd.read_json("hf://datasets/yixuantt/MultiHopRAG/corpus.json")

# Build qrels
qrels = {}
for qid, row in queries_df.iterrows():
    gt_docs = set()
    for ev in row["evidence_list"]:
        matches = corpus_df[
            (corpus_df["title"] == ev["title"]) &
            (corpus_df["source"] == ev["source"])
        ]
        for idx in matches.index:
            gt_docs.add(idx)
    qrels[qid] = list(gt_docs)

with open("qrels.json", "w") as f:
    json.dump(qrels, f)

if __name__ == "__main__":
    from colbert.modeling.checkpoint import Checkpoint
    from colbert.infra import ColBERTConfig

    config = ColBERTConfig(doc_maxlen=180, query_maxlen=32)
    model = Checkpoint("./colbertv2.0", colbert_config=config)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    def chunk_text(text, max_tokens=256):
        tokens = tokenizer.tokenize(text)
        chunks = []
        for i in range(0, len(tokens), max_tokens):
            chunk = tokenizer.convert_tokens_to_string(tokens[i:i+max_tokens])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    print("Rebuilding collection...")
    collection = []
    pid_to_doc = {}
    pid = 0
    for idx, row in corpus_df.iterrows():
        chunks = chunk_text(row["body"])
        for chunk in chunks:
            collection.append((pid, chunk))
            pid_to_doc[pid] = idx
            pid += 1

    collection_texts = [text for _, text in collection]
    print(f"Total passages: {len(collection_texts)}")

    saved_pid_to_doc = json.load(open("pid_to_doc.json"))
    assert len(pid_to_doc) == len(saved_pid_to_doc), \
        f"Mismatch! Rebuilt {len(pid_to_doc)} pids but saved has {len(saved_pid_to_doc)}"
    print("✅ Collection matches saved pid_to_doc")

    # Encode all passages
    print("Encoding all passages...")
    index_st = time.time()
    passage_embeddings = []
    bsize = 32
    with torch.no_grad():
        for i in range(0, len(collection_texts), bsize):
            batch = collection_texts[i:i+bsize]
            batch_embs = model.docFromText(batch, bsize=None, keep_dims=False)
            passage_embeddings.extend(batch_embs)
            if i % 320 == 0:
                print(f"  Encoded {i}/{len(collection_texts)} passages...")
    print(f"Done encoding. Total: {len(passage_embeddings)}")
    index_et = time.time()
    # Calculate in-memory size of passage embeddings
    total_embedding_size_bytes = sum(
        emb.element_size() * emb.nelement() 
        for emb in passage_embeddings
    )
    total_embedding_size_gb = total_embedding_size_bytes / (1024 ** 3)
    total_embedding_size_mb = total_embedding_size_bytes / (1024 ** 2)
    print(f"In-memory embedding size: {total_embedding_size_mb:.2f} MB ({total_embedding_size_gb:.4f} GB)")

    # Exact MaxSim retrieval
    def maxsim_score(query_emb, doc_emb):
        sim = torch.matmul(query_emb, doc_emb.T)
        max_sim, _ = sim.max(dim=1)
        return max_sim.sum().item()

    print("Running EXACT retrieval (no ANN)...")
    results = {}
    # Store (pid, score) pairs for rank/score analysis
    results_with_scores = {}
    latencies = []

    with torch.no_grad():
        for qid, row in queries_df.iterrows():
            start = time.time()
            query_emb = model.queryFromText([row["query"]])[0]
            scores = [
                (pid, maxsim_score(query_emb, doc_emb))
                for pid, doc_emb in enumerate(passage_embeddings)
            ]
            scores.sort(key=lambda x: x[1], reverse=True)
            results[qid] = [pid for pid, _ in scores[:1000]]
            results_with_scores[qid] = scores[:1000]  # keep scores for analysis
            latencies.append(time.time() - start)
            if qid % 50 == 0:
                print(f"  Query {qid}/{len(queries_df)} done. Latency: {latencies[-1]:.2f}s")

    avg_latency = sum(latencies) / len(latencies)

    with open("results_pid.json", "w") as f:
        json.dump(results, f)

    # Map PIDs -> doc IDs
    results_doc = {}
    results_doc_with_scores = {}
    for qid, pids in results.items():
        docs, seen = [], set()
        docs_scores = []
        for pid, score in results_with_scores[qid]:
            doc = pid_to_doc[pid]
            if doc not in seen:
                docs.append(doc)
                docs_scores.append((doc, score))
                seen.add(doc)
        results_doc[qid] = docs
        results_doc_with_scores[qid] = docs_scores

    # Build results format (with scores)
    def build_results_format(queries_df, corpus_df, results_doc_with_scores):
        results = []
        for qid, row in queries_df.iterrows():
            if row.get("question_type") == "null_query":
                continue
            retrieval_list = []
            for doc_id, score in results_doc_with_scores[qid]:
                doc = corpus_df.loc[doc_id]
                retrieval_list.append({
                    "text": doc["body"],
                    "score": float(score)
                })
            results.append({
                "query": row["query"],
                "question_type": row.get("question_type", ""),
                "retrieval_list": retrieval_list,
                "gold_list": row["evidence_list"]
            })
        return results

    def normalize(text):
        return text.replace(" ", "").replace("\n", "")

    def compute_all_metrics(results):
        metrics = defaultdict(list)
        for r in results:
            retrieved = [normalize(x["text"]) for x in r["retrieval_list"]]
            gold = [normalize(g["fact"]) for g in r["gold_list"]]
            if not gold:
                continue
            gold_found = {}
            for rank, text in enumerate(retrieved, 1):
                for i, g in enumerate(gold):
                    if i not in gold_found and g in text:
                        gold_found[i] = rank

            ranks = [v for v in gold_found.values() if v <= 10]
            metrics["MRR@10"].append(1/min(ranks) if ranks else 0)
            for k in [50, 1000]:
                found = sum(1 for v in gold_found.values() if v <= k)
                metrics[f"Recall@{k}"].append(found / len(gold))
            dcg = sum(1/math.log2(r+1) for r in gold_found.values() if r <= 10)
            idcg = sum(1/math.log2(i+2) for i in range(min(len(gold), 10)))
            metrics["NDCG@10"].append(dcg/idcg if idcg else 0)
            ap, found_set = 0, set()
            for rank in range(1, 11):
                if rank-1 < len(retrieved):
                    txt = retrieved[rank-1]
                    new = sum(1 for i, g in enumerate(gold) if g in txt and i not in found_set)
                    found_set.update(i for i, g in enumerate(gold) if g in txt)
                    if new:
                        ap += new/rank
            metrics["MAP@10"].append(ap/min(len(gold), 10))
            metrics["Hits@10"].append(1 if any(v <= 10 for v in gold_found.values()) else 0)
            metrics["Hits@4"].append(1 if any(v <= 4 for v in gold_found.values()) else 0)
            metrics["Success@5"].append(1 if any(v <= 5 for v in gold_found.values()) else 0)
            for k in [10, 50, 1000]:
                all_found = all(i in gold_found and gold_found[i] <= k for i in range(len(gold)))
                metrics[f"Chain_Recall@{k}"].append(1 if all_found else 0)
            for k in [10, 50]:
                found_k = sum(1 for v in gold_found.values() if v <= k)
                metrics[f"Partial_Recall@{k}"].append(found_k/len(gold))
        return {k: sum(v)/len(v) for k, v in metrics.items()}

    def group_by_type(results):
        groups = {}
        for r in results:
            groups.setdefault(r["question_type"], []).append(r)
        return {k: compute_all_metrics(v) for k, v in groups.items()}

    def group_by_hops(results):
        groups = {}
        for r in results:
            groups.setdefault(len(r["gold_list"]), []).append(r)
        return {str(k): compute_all_metrics(v) for k, v in groups.items()}

    def failure_analysis(results, k=10):
        total = len(results)
        complete = partial = success = 0

        # For rank & score analysis
        all_found_ranks = []
        top1_scores_success = []
        top1_scores_failure = []

        # For missing hop position distribution
        missing_hop_distribution = defaultdict(int)

        # For failure rate breakdowns
        type_totals = defaultdict(int)
        type_failures = defaultdict(int)
        hop_totals = defaultdict(int)
        hop_failures = defaultdict(int)

        complete_failures_sample = []
        partial_failures_sample = []
        successes_sample = []

        for r in results:
            retrieved_k = [normalize(x["text"]) for x in r["retrieval_list"][:k]]
            retrieved_all = [normalize(x["text"]) for x in r["retrieval_list"]]
            gold = [normalize(g["fact"]) for g in r["gold_list"]]
            n_hops = len(gold)
            qtype = r["question_type"]
            top1_score = r["retrieval_list"][0]["score"] if r["retrieval_list"] else 0.0

            # Find which gold facts were found and at what rank
            gold_found = {}
            for rank, text in enumerate(retrieved_all, 1):
                for i, g in enumerate(gold):
                    if i not in gold_found and g in text:
                        gold_found[i] = rank

            found_in_k = sum(1 for v in gold_found.values() if v <= k)
            missing_indices = [i for i in range(n_hops) if i not in gold_found or gold_found[i] > k]

            # Categorize
            type_totals[qtype] += 1
            hop_totals[n_hops] += 1

            if found_in_k == 0:
                complete += 1
                type_failures[qtype] += 1
                hop_failures[n_hops] += 1
                top1_scores_failure.append(top1_score)
            elif found_in_k < n_hops:
                partial += 1
                type_failures[qtype] += 1
                hop_failures[n_hops] += 1
                top1_scores_failure.append(top1_score)
            else:
                success += 1
                top1_scores_success.append(top1_score)

            # Collect found ranks for avg/median rank analysis
            for rank in gold_found.values():
                if rank <= k:
                    all_found_ranks.append(rank)

            # Missing hop position distribution (1-indexed hop number)
            for idx in missing_indices:
                missing_hop_distribution[idx + 1] += 1

            # Build sample entries
            sample_entry = {
                "query": r["query"],
                "question_type": qtype,
                "n_hops": n_hops,
                "found": found_in_k,
                "found_ranks": {str(i): gold_found[i] for i in gold_found if gold_found[i] <= k},
                "missing_hop_indices": [i+1 for i in missing_indices],
                "top1_score": top1_score,
                "gold_facts_preview": [g["fact"][:100] for g in r["gold_list"]]
            }

            if found_in_k == 0 and len(complete_failures_sample) < 25:
                complete_failures_sample.append(sample_entry)
            elif 0 < found_in_k < n_hops and len(partial_failures_sample) < 25:
                partial_failures_sample.append(sample_entry)
            elif found_in_k == n_hops and len(successes_sample) < 10:
                successes_sample.append(sample_entry)

        avg_rank = sum(all_found_ranks) / len(all_found_ranks) if all_found_ranks else 0
        median_rank = sorted(all_found_ranks)[len(all_found_ranks)//2] if all_found_ranks else 0
        avg_top1_success = sum(top1_scores_success) / len(top1_scores_success) if top1_scores_success else 0
        avg_top1_failure = sum(top1_scores_failure) / len(top1_scores_failure) if top1_scores_failure else 0

        return {
            "summary": {
                "total_queries": total,
                "complete_failures": complete,
                "complete_failure_rate": complete / total,
                "partial_failures": partial,
                "partial_failure_rate": partial / total,
                "successes": success,
                "success_rate": success / total,
                "avg_rank_of_found": avg_rank,
                "median_rank_of_found": float(median_rank),
                "failure_rate_by_type": {
                    qt: type_failures[qt] / type_totals[qt]
                    for qt in type_totals
                },
                "failure_rate_by_hops": {
                    str(h): hop_failures[h] / hop_totals[h]
                    for h in hop_totals
                },
                "missing_hop_distribution": {
                    str(k): v for k, v in sorted(missing_hop_distribution.items())
                },
                "avg_top1_score_success": avg_top1_success,
                "avg_top1_score_failure": avg_top1_failure,
            },
            "complete_failures_sample": complete_failures_sample,
            "partial_failures_sample": partial_failures_sample,
            "successes_sample": successes_sample,
        }

    results_structured = build_results_format(queries_df, corpus_df, results_doc_with_scores)
    overall = compute_all_metrics(results_structured)
    by_type = group_by_type(results_structured)
    by_hops = group_by_hops(results_structured)
    fail = failure_analysis(results_structured)

    final_output = {
        "model": "colbertv2_exact_maxsim",
        "config": {"topk": 1000, "retrieval": "exact_no_ann"},
        "overall_metrics": overall,
        "metrics_by_question_type": by_type,
        "metrics_by_hops": by_hops,
        "efficiency": {
            "avg_query_latency_ms": avg_latency * 1000,
            "index_size_gb": None,         
            "index_size_note": "No disk index. Exact MaxSim operates on in-memory float32 embeddings.",
            "in_memory_embeddings_mb": round(total_embedding_size_mb, 2),
            "in_memory_embeddings_gb": round(total_embedding_size_gb, 4),
            "indexing_time_s": round(index_et-index_st, 2),
            "num_passages": len(collection_texts),
        },
        "failure_analysis": fail
    }

    with open("colbert_exact_results.json", "w") as f:
        json.dump(final_output, f, indent=2)

    print("\n✅ DONE!")
    print(json.dumps(overall, indent=2))