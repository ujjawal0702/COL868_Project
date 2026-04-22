#!/bin/bash
# COL868 Project - Run All Baseline Evaluations
# Usage: bash run_all.sh [device] [batch_size]
#   device     : cuda (default) or cpu
#   batch_size : 32 (default, reduce to 16 or 8 if GPU OOM)
#
# Example:
#   bash run_all.sh cuda 32
#   bash run_all.sh cpu 8

set -e
cd "$(dirname "$0")"

DEVICE="${1:-cuda}"
BATCH_SIZE="${2:-32}"
mkdir -p output

echo "========================================================================"
echo "  COL868: Multi-Hop Retrieval Baselines — Full Evaluation"
echo "  Device: $DEVICE   Batch Size: $BATCH_SIZE"
echo "========================================================================"

# ─────────────────────────────────────────────
# 1. BM25
# ─────────────────────────────────────────────
echo ""
echo ">>> [1/3] Running BM25 (Sparse Lexical Retrieval)..."
python3 bm25_evaluation.py 2>&1 | tee output/bm25_log.txt
echo "[✓] BM25 done."

echo ""
echo ">>> Verifying BM25 results against official script..."
python3 retrieval_evaluate.py --file output/bm25_retrieval_test.json

# ─────────────────────────────────────────────
# 2. ANCE (Dense Bi-Encoder)
# ─────────────────────────────────────────────
echo ""
echo ">>> [2/3] Running ANCE (Dense Bi-Encoder Retrieval)..."
python3 run_evaluation.py \
    --model rocket \
    --device "$DEVICE" \
    --topk 1000 \
    --chunk_size 256 \
    --batch_size "$BATCH_SIZE" \
    2>&1 | tee output/ance_log.txt
echo "[✓] ANCE done."

echo ""
echo ">>> Verifying ANCE results against official script..."
python3 retrieval_evaluate.py --file output/rocket_retrieval_test.json

# ─────────────────────────────────────────────
# 3. SPLADE (Learned Sparse Retrieval)
# ─────────────────────────────────────────────
echo ""
echo ">>> [3/3] Running SPLADE (Learned Sparse Retrieval)..."
python3 splade_evaluation.py \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    2>&1 | tee output/splade_log.txt
echo "[✓] SPLADE done."

echo ""
echo ">>> Verifying SPLADE results against official script..."
python3 retrieval_evaluate.py --file output/splade_retrieval_test.json

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
echo ""
echo "========================================================================"
echo "  ALL EVALUATIONS COMPLETE"
echo "========================================================================"
echo ""
echo "  Output files:"
echo "  ├── output/results_bm25.json          Full BM25 metrics + failure analysis"
echo "  ├── output/bm25_retrieval_test.json   BM25 raw retrieval"
echo "  ├── output/results_rocket.json         Full ANCE metrics + failure analysis"
echo "  ├── output/rocket_retrieval_test.json  ANCE raw retrieval"
echo "  ├── output/results_splade.json         Full SPLADE metrics + failure analysis"
echo "  └── output/splade_retrieval_test.json  SPLADE raw retrieval"
echo ""
echo "  Logs: output/bm25_log.txt, output/ance_log.txt, output/splade_log.txt"
echo "========================================================================"
