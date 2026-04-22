# ColBERTv2 Multi-Hop Retrieval Evaluation

This project evaluates **ColBERTv2** on the MultiHop-RAG dataset and studies the effect of approximate vs exact retrieval.

---

## Overview

We implement and compare three retrieval pipelines:

1. **ColBERTv2 (ANN)** – default retrieval
2. **ColBERTv2 (Large ANN)** – near-exhaustive search
3. **Exact MaxSim Retrieval** – no approximation

We evaluate using:

* Standard IR metrics (MRR, MAP, NDCG, Hits, Recall)
* Multi-hop metrics (Chain Recall, Partial Recall)
* Efficiency metrics
* Detailed failure analysis

---

## ⚙️ Setup Instructions

### 1. Create environment

```bash
python3 -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

---

### 2. Install dependencies

```bash
pip install torch transformers pandas numpy tqdm
pip install faiss-cpu
pip install colbert-ai
pip install huggingface_hub
```

---


## Project Structure

```
build_index.py              # builds ColBERT index
colbertv2_large_ann.py      # ANN + large ncells experiment
exact_colbert.py            # brute-force MaxSim
eval.py                     # standard ColBERT ANN evaluation
```

---

## Step-by-Step Execution

---

### Step 1: Build Index

```bash
python build_index.py
```

This will:

* download dataset
* chunk documents
* build ColBERT index
* save:

  * collection.tsv
  * pid_to_doc.json
  * index_metrics.json

---

### Step 2: Run Default ColBERT

```bash
python eval.py
```

Output:

```
colbert_results.json
```

---

### Step 3: Run Large ANN (near-exhaustive)

```bash
python colbertv2_large_ann.py
```

Output:

```
colbert_large_results.json
```

---

### Step 4: Run Exact MaxSim

```bash
python exact_colbert.py
```

WARNING:

* Very slow (20–40 minutes)
* CPU-intensive
* Requires ~8–16 GB RAM

Output:

```
colbert_exact_results.json
```

---

## Output Format

Each script produces a JSON file with:

* overall_metrics
* metrics_by_question_type
* metrics_by_hops
* efficiency metrics
* failure analysis

---

## ⚠️ Important Notes

### 1. Dataset download

The dataset is loaded from HuggingFace:

```
yixuantt/MultiHopRAG
```

Ensure:

* Internet connection is available

---

### 2. Reproducibility

All experiments are deterministic given:

* same dataset
* same ColBERT checkpoint

---