
import os
import json

from beir.datasets.data_loader import GenericDataLoader


# ==========================================
# 1. Load previous retrieval results
# ==========================================

print("Loading BM25 and Dense results...")

with open("results/bm25_results.json", "r", encoding="utf-8") as f:
    bm25_results = json.load(f)

with open("results/dense_results.json", "r", encoding="utf-8") as f:
    dense_results = json.load(f)

print("BM25 queries:", len(bm25_results))
print("Dense queries:", len(dense_results))


# ==========================================
# 2. Set RRF parameter
# ==========================================

k = 60

print("\nRRF parameter k =", k)


# ==========================================
# 3. Perform Reciprocal Rank Fusion
# ==========================================

print("\nRunning Hybrid Retrieval...")

hybrid_results = {}

for query_id in bm25_results:

    # Store the RRF score of each document
    rrf_scores = {}

    # Add BM25 ranking scores
    for rank, doc_id in enumerate(
        bm25_results[query_id], start=1
    ):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

    # Add Dense ranking scores
    for rank, doc_id in enumerate(
        dense_results[query_id], start=1
    ):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

    # Sort documents by RRF score
    ranked_docs = sorted(
        rrf_scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    # Keep top 100 documents
    hybrid_results[query_id] = [
        doc_id for doc_id, score in ranked_docs[:100]
    ]


# ==========================================
# 4. Save Hybrid results
# ==========================================

os.makedirs("results", exist_ok=True)

output_path = "results/rrf_results.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(
        hybrid_results,
        f,
        indent=2,
        ensure_ascii=False
    )


# ==========================================
# 5. Load dataset for displaying titles
# ==========================================

corpus, queries, qrels = GenericDataLoader(
    data_folder="datasets/scifact"
).load(split="test")


# ==========================================
# 6. Display example results
# ==========================================

sample_query_id = str(next(iter(queries)))

print("\n========== Hybrid Retrieval Example ==========")

print("Query:", queries[sample_query_id])

relevant_docs = qrels[sample_query_id]

print("\nTop 5 retrieved documents:")

for rank, doc_id in enumerate(
    hybrid_results[sample_query_id][:5],
    start=1
):

    title = corpus[doc_id]["title"]

    relevance = relevant_docs.get(doc_id, 0)

    marker = " [RELEVANT]" if relevance > 0 else ""

    print(f"{rank}. {title}{marker}")


# ==========================================
# 7. Summary
# ==========================================

print("\n========== Completed ==========")

print("Total queries:", len(hybrid_results))

print("Results saved to:", output_path)
