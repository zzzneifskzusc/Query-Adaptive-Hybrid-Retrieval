
import os
import re
import json
import numpy as np

from tqdm import tqdm
from rank_bm25 import BM25Okapi
from beir.datasets.data_loader import GenericDataLoader


# ==========================================
# 1. Load SciFact dataset
# ==========================================

print("Loading SciFact dataset...")

corpus, queries, qrels = GenericDataLoader(
    data_folder="datasets/scifact"
).load(split="test")

print("Documents:", len(corpus))
print("Queries:", len(queries))


# ==========================================
# 2. Prepare documents
# ==========================================

def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


doc_ids = list(corpus.keys())

documents = []

for doc_id in doc_ids:
    title = corpus[doc_id].get("title", "")
    text = corpus[doc_id].get("text", "")

    full_text = title + " " + text

    documents.append(tokenize(full_text))


# ==========================================
# 3. Build BM25 index
# ==========================================

print("\nBuilding BM25 index...")

bm25 = BM25Okapi(documents)

print("BM25 index built successfully!")


# ==========================================
# 4. Retrieve top 100 documents
# ==========================================

print("\nRunning BM25 retrieval...")

results = {}

for query_id, query_text in tqdm(queries.items()):

    query_tokens = tokenize(query_text)

    scores = bm25.get_scores(query_tokens)

    # Rank documents by BM25 score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: (-scores[i], i)
    )[:100]

    results[query_id] = [
        doc_ids[i] for i in ranked_indices
    ]


# ==========================================
# 5. Save retrieval results
# ==========================================

os.makedirs("results", exist_ok=True)

output_path = "results/bm25_results.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)


# ==========================================
# 6. Display an example
# ==========================================

sample_query_id = next(iter(queries))

print("\n========== BM25 Example ==========")

print("Query:", queries[sample_query_id])

print("\nTop 5 retrieved documents:")

for rank, doc_id in enumerate(
    results[sample_query_id][:5], start=1
):
    print(f"{rank}. {corpus[doc_id]['title']}")

print("\n========== Completed ==========")

print("Total queries:", len(results))
print("Results saved to:", output_path)
