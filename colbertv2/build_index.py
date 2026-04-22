
import os
import time
import json
import pandas as pd

def chunk_text(tokenizer, text, max_tokens=256):
    tokens = tokenizer.tokenize(text)
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk = tokenizer.convert_tokens_to_string(tokens[i:i+max_tokens])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def get_folder_size(path):
    total_size = 0
    if not os.path.exists(path):
        return 0.0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    return total_size / (1024 ** 3)

if __name__ == "__main__":

    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from colbert import Indexer
    from colbert.infra import Run, RunConfig, ColBERTConfig

    # STEP 1: Load dataset
    print("Loading dataset...")
    queries_df = pd.read_json("hf://datasets/yixuantt/MultiHopRAG/MultiHopRAG.json")
    corpus_df = pd.read_json("hf://datasets/yixuantt/MultiHopRAG/corpus.json")

    # STEP 2: Tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # STEP 3: Build collection
    print("Chunking corpus...")
    collection = []
    pid = 0
    pid_to_doc = {}

    for idx, row in corpus_df.iterrows():
        chunks = chunk_text(tokenizer, row["body"])
        for chunk in chunks:
            collection.append((pid, chunk))
            pid_to_doc[pid] = idx
            pid += 1

    print(f"Total passages: {len(collection)}")
    collection_texts = [text for _, text in collection]

    with open("collection.tsv", "w") as f:
        for pid, text in collection:
            clean_text = text.replace("\t", " ").replace("\n", " ")
            f.write(f"{pid}\t{clean_text}\n")

    with open("pid_to_doc.json", "w") as f:
        json.dump(pid_to_doc, f)

    print("Collection saved.")

    # STEP 4: Download checkpoint
    print("Downloading ColBERT checkpoint...")
    snapshot_download(repo_id="colbert-ir/colbertv2.0", local_dir="./colbertv2.0")

    # STEP 5: Index
    print("Starting ColBERT indexing...")
    start_time = time.time()

    with Run().context(RunConfig(nranks=1, experiment="multihop")):
        config = ColBERTConfig(nbits=2, root="./indexes")
        indexer = Indexer(checkpoint="./colbertv2.0", config=config)
        indexer.index(name="multihop_index", collection=collection_texts, overwrite=True)

    end_time = time.time()
    index_time = end_time - start_time

    # STEP 6: Measure index size
    possible_paths = [
        "./experiments/multihop/indexes/multihop_index",
    ]
    index_size_gb = 0.0
    for p in possible_paths:
        size = get_folder_size(p)
        if size > 0:
            print(f"Index found at: {p} ({size:.4f} GB)")
            index_size_gb = size
            break

    # STEP 7: Save metrics
    metrics = {
        "indexing_time_seconds": round(index_time, 2),
        "index_size_gb": round(index_size_gb, 4),
        "num_passages": len(collection)
    }
    with open("index_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\n✅ DONE!")
    print(f"Indexing time: {index_time:.2f} seconds")
    print(f"Index size: {index_size_gb:.4f} GB")
