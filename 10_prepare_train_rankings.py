import os
import json
import re
import numpy as np

from tqdm import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from beir.datasets.data_loader import GenericDataLoader


# ==========================================
# 1. Configuration
# ==========================================

DATA_PATH = "datasets/scifact"
OUTPUT_DIR = "results/train_rankings"
TOP_K = 100
BATCH_SIZE = 32

os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ==========================================
# 2. Load training data
# ==========================================

print("Loading SciFact training data...")

corpus, queries, qrels = GenericDataLoader(
    data_folder=DATA_PATH
).load(split="train")

doc_ids = list(corpus.keys())
query_ids = list(queries.keys())

doc_texts = [
    corpus[doc_id].get("title", "")
    + " "
    + corpus[doc_id].get("text", "")
    for doc_id in doc_ids
]

query_texts = [queries[qid] for qid in query_ids]

print("Documents:", len(doc_ids))
print("Training queries:", len(query_ids))
print("Labeled queries:", len(qrels))


# ==========================================
# 3. BM25 retrieval
# ==========================================

print("\n========== BM25 TRAIN RETRIEVAL ==========")

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


tokenized_documents = [
    tokenize(text) for text in doc_texts
]

bm25 = BM25Okapi(tokenized_documents)

bm25_results = {}

for qid in tqdm(query_ids, desc="BM25"):
    tokens = tokenize(queries[qid])
    scores = bm25.get_scores(tokens)

    # Same tie-breaking rule as original BM25
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: (-scores[i], i)
    )[:TOP_K]

    bm25_results[str(qid)] = [
        doc_ids[i] for i in ranked_indices
    ]


bm25_path = os.path.join(
    OUTPUT_DIR, "bm25_train_results.json"
)

save_json(bm25_results, bm25_path)

print("BM25 training rankings saved.")


# ==========================================
# 4. Load dense embedding model
# ==========================================

print("\n========== DENSE TRAIN RETRIEVAL ==========")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print(
    "Embedding dimension:",
    model.get_sentence_embedding_dimension()
)


# ==========================================
# 5. Encode all documents
# ==========================================

print("\nEncoding documents...")

corpus_embeddings = model.encode(
    doc_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Document shape:", corpus_embeddings.shape)


# ==========================================
# 6. Encode training queries
# ==========================================

print("\nEncoding training queries...")

query_embeddings = model.encode(
    query_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Query shape:", query_embeddings.shape)


# ==========================================
# 7. Calculate cosine similarities
# ==========================================

print("\nCalculating dense rankings...")

dense_results = {}

for i, qid in enumerate(
    tqdm(query_ids, desc="Dense")
):

    scores = np.dot(
        query_embeddings[i],
        corpus_embeddings.T
    )

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )[:TOP_K]

    dense_results[str(qid)] = [
        doc_ids[j] for j in ranked_indices
    ]


dense_path = os.path.join(
    OUTPUT_DIR, "dense_train_results.json"
)

save_json(dense_results, dense_path)

print("Dense training rankings saved.")


# ==========================================
# 8. Save reusable query features
# ==========================================

np.save(
    os.path.join(OUTPUT_DIR, "train_query_embeddings.npy"),
    query_embeddings
)

# Keep IDs aligned with embedding rows
save_json(
    [str(qid) for qid in query_ids],
    os.path.join(OUTPUT_DIR, "train_query_ids.json")
)


# ==========================================
# 9. Verify outputs
# ==========================================

assert len(bm25_results) == len(query_ids)
assert len(dense_results) == len(query_ids)

assert set(bm25_results) == set(dense_results)

assert all(
    len(rankings) == TOP_K
    for rankings in bm25_results.values()
)

assert all(
    len(rankings) == TOP_K
    for rankings in dense_results.values()
)

print("\n========== FINAL CHECK ==========")

print("BM25 queries:", len(bm25_results))
print("Dense queries:", len(dense_results))
print("Embedding shape:", query_embeddings.shape)
print("Top K:", TOP_K)

print("\nAll checks passed.")
print("Training retrieval preparation completed.")
