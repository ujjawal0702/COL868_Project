#!/bin/bash
# COL868 Project - Setup Script
# Installs all dependencies for BM25, ANCE, and SPLADE evaluation
set -e

echo "========================================"
echo "  COL868: Multi-Hop Retrieval Baselines"
echo "  Setup Script"
echo "========================================"

echo ""
echo "=== Creating virtual environment (if not exists) ==="
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "[✓] Virtual environment created."
else
    echo "[✓] Virtual environment already exists."
fi

echo ""
echo "=== Activating virtual environment ==="
source venv/bin/activate

echo ""
echo "=== Installing PyTorch with CUDA 12.1 support ==="
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo ""
echo "=== Installing all evaluation dependencies ==="
pip install \
    sentence-transformers \
    faiss-cpu \
    numpy \
    tqdm \
    scikit-learn \
    huggingface-hub \
    rank-bm25 \
    scipy \
    transformers

echo ""
echo "=== Downloading MultiHop-RAG dataset from HuggingFace ==="
cd "$(dirname "$0")"
mkdir -p data

if [ ! -f "data/corpus.json" ] || [ ! -f "data/MultiHopRAG.json" ]; then
    python3 - <<'EOF'
from huggingface_hub import hf_hub_download
import shutil, os

os.makedirs("data", exist_ok=True)
for filename in ["corpus.json", "MultiHopRAG.json"]:
    print(f"  Downloading {filename}...")
    path = hf_hub_download(
        repo_id="yixuantt/MultiHopRAG",
        filename=filename,
        repo_type="dataset"
    )
    shutil.copy(path, f"data/{filename}")
    print(f"  [✓] {filename} saved to data/")
EOF
    echo "[✓] Dataset downloaded successfully."
else
    echo "[✓] Dataset already exists. Skipping download."
fi

mkdir -p output

echo ""
echo "========================================"
echo "  Setup complete! You can now run:"
echo ""
echo "  BM25  : python3 bm25_evaluation.py"
echo "  ANCE  : python3 run_evaluation.py --model rocket --device cuda"
echo "  SPLADE: python3 splade_evaluation.py --device cuda --batch_size 32"
echo ""
echo "  Or all at once: bash run_all.sh [cuda|cpu]"
echo "========================================"
