
import os
import json
import numpy as np

from tqdm import tqdm
from sentence_transformers import SentenceTransformer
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
# 2. Prepare document texts
# ==========================================

doc_ids = list(corpus.keys())

doc_texts = []

for doc_id in doc_ids:

    title = corpus[doc_id].get("title", "")
    text = corpus[doc_id].get("text", "")

    doc_texts.append(title + " " + text)


# ==========================================
# 3. Load embedding model
# ==========================================

print("\nLoading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Model loaded successfully!")
print("Embedding dimension:", model.get_sentence_embedding_dimension())


# ==========================================
# 4. Encode documents
# ==========================================

print("\nEncoding documents...")

corpus_embeddings = model.encode(
    doc_texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Document embeddings shape:", corpus_embeddings.shape)


# ==========================================
# 5. Encode queries
# ==========================================

print("\nEncoding queries...")

query_ids = list(queries.keys())
query_texts = [queries[qid] for qid in query_ids]

query_embeddings = model.encode(
    query_texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Query embeddings shape:", query_embeddings.shape)


# ==========================================
# 6. Calculate cosine similarity
# ==========================================

print("\nRunning Dense Retrieval...")

results = {}

for i, query_id in enumerate(tqdm(query_ids)):

    # Normalized vectors:
    # dot product = cosine similarity

    scores = np.dot(
        query_embeddings[i],
        corpus_embeddings.T
    )

    # Rank documents by similarity
    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )[:100]

    results[query_id] = [
        doc_ids[j] for j in ranked_indices
    ]


# ==========================================
# 7. Save results
# ==========================================

os.makedirs("results", exist_ok=True)

output_path = "results/dense_results.json"

with open(output_path, "w", encoding="utf-8") as f:

    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False
    )


# ==========================================
# 8. Display example results
# ==========================================

sample_query_id = query_ids[0]

print("\n========== Dense Retrieval Example ==========")

print("Query:", queries[sample_query_id])

print("\nTop 5 retrieved documents:")

for rank, doc_id in enumerate(
    results[sample_query_id][:5],
    start=1
):

    print(f"{rank}. {corpus[doc_id]['title']}")


# ==========================================
# 9. Summary
# ==========================================

print("\n========== Completed ==========")

print("Total queries:", len(results))
print("Results saved to:", output_path)
