import os
import re
import json
import math
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval


DATASET = "nfcorpus"
DATA_PATH = f"datasets/{DATASET}"
OUT_DIR = "results/cross_dataset"
TOP_K = 100
EVAL_K = 10
BATCH_SIZE = 32

os.makedirs(OUT_DIR, exist_ok=True)

# Load parameters learned from SciFact development data
with open(
    "results/adaptive_rrf/experiment_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

BETA = float(config["selected_beta"])
MU = float(config["feature_mean"])
SIGMA = float(config["feature_std"])
RRF_K = int(config["rrf_k"])

print("Frozen beta:", BETA)
print("SciFact feature mean:", MU)
print("SciFact feature std:", SIGMA)


# ------------------------------------------
# 1. Download and load NFCorpus
# ------------------------------------------

if not os.path.exists(
    os.path.join(DATA_PATH, "corpus.jsonl")
):
    print("\nDownloading NFCorpus...")
    url = (
        "https://public.ukp.informatik.tu-darmstadt.de/"
        "thakur/BEIR/datasets/nfcorpus.zip"
    )
    util.download_and_unzip(url, "datasets")

corpus, queries, raw_qrels = GenericDataLoader(
    data_folder=DATA_PATH
).load(split="test")

doc_ids = list(corpus)
query_ids = list(queries)

qrels = {
    str(qid): {
        str(d): int(rel)
        for d, rel in docs.items()
    }
    for qid, docs in raw_qrels.items()
}

print("Documents:", len(doc_ids))
print("Test queries:", len(query_ids))


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


doc_texts = [
    corpus[d].get("title", "")
    + " "
    + corpus[d].get("text", "")
    for d in doc_ids
]


# ------------------------------------------
# 2. BM25 retrieval
# ------------------------------------------

print("\nRunning BM25...")

tokenized = [tokenize(t) for t in doc_texts]
bm25_model = BM25Okapi(tokenized)

bm25_rankings = {}

for qid in tqdm(query_ids):
    scores = bm25_model.get_scores(
        tokenize(queries[qid])
    )

    indices = sorted(
        range(len(scores)),
        key=lambda i: (-scores[i], i)
    )[:TOP_K]

    bm25_rankings[str(qid)] = [
        doc_ids[i] for i in indices
    ]


# ------------------------------------------
# 3. Dense retrieval
# ------------------------------------------

print("\nLoading MiniLM...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Encoding documents...")

doc_embeddings = model.encode(
    doc_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

print("Encoding queries...")

query_embeddings = model.encode(
    [queries[qid] for qid in query_ids],
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

dense_rankings = {}

for i, qid in enumerate(query_ids):
    scores = np.dot(
        doc_embeddings,
        query_embeddings[i]
    )

    indices = np.argsort(
        -scores,
        kind="stable"
    )[:TOP_K]

    dense_rankings[str(qid)] = [
        doc_ids[j] for j in indices
    ]


# ------------------------------------------
# 4. Calculate NFCorpus query IDF
# ------------------------------------------

df = Counter()

for tokens in tokenized:
    df.update(set(tokens))

n_docs = len(doc_ids)


def mean_idf(query):
    tokens = [
        t for t in tokenize(query)
        if df.get(t, 0) > 0
    ]

    if not tokens:
        return 0.0

    return sum(
        math.log(
            (n_docs + 1) / (df[t] + 1)
        )
        for t in tokens
    ) / len(tokens)


def adaptive_alpha(query):
    # No parameter fitting on NFCorpus labels
    value = mean_idf(query)

    z = (value - MU) / SIGMA

    return min(
        0.85,
        max(0.15, 0.5 + BETA * z)
    )


# ------------------------------------------
# 5. Rank fusion
# ------------------------------------------

def fuse(qid, alpha):
    scores = {}

    for rank, doc_id in enumerate(
        bm25_rankings[qid], start=1
    ):
        scores[doc_id] = (
            scores.get(doc_id, 0.0)
            + alpha / (RRF_K + rank)
        )

    for rank, doc_id in enumerate(
        dense_rankings[qid], start=1
    ):
        scores[doc_id] = (
            scores.get(doc_id, 0.0)
            + (1 - alpha) / (RRF_K + rank)
        )

    return [
        doc_id for doc_id, score in sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )[:TOP_K]
    ]


equal_rankings = {}
adaptive_rankings = {}
fixed075_rankings = {}
weight_rows = []

for qid in query_ids:
    qid = str(qid)

    alpha = adaptive_alpha(queries[qid])

    equal_rankings[qid] = fuse(qid, 0.5)
    adaptive_rankings[qid] = fuse(qid, alpha)
    fixed075_rankings[qid] = fuse(qid, 0.75)

    weight_rows.append({
        "query_id": qid,
        "mean_idf": mean_idf(queries[qid]),
        "adaptive_alpha": alpha
    })


# ------------------------------------------
# 6. Official BEIR evaluation
# ------------------------------------------

def evaluate(rankings):
    run = {}

    for qid, docs in rankings.items():
        run[qid] = {
            doc: 1.0 / rank
            for rank, doc in enumerate(
                docs, start=1
            )
        }

    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(
        qrels, run, [EVAL_K]
    )

    mrr = EvaluateRetrieval.evaluate_custom(
        qrels, run, [EVAL_K], metric="mrr"
    )

    return {
        "Recall@10": recall["Recall@10"],
        "MRR@10": mrr["MRR@10"],
        "nDCG@10": ndcg["NDCG@10"]
    }


methods = {
    "BM25": bm25_rankings,
    "Dense": dense_rankings,
    "Equal RRF": equal_rankings,
    "Fixed 0.75 (reference)": fixed075_rankings,
    "Adaptive IDF-RRF": adaptive_rankings
}

rows = []

for name, rankings in methods.items():
    rows.append({
        "Method": name,
        **evaluate(rankings)
    })


# ------------------------------------------
# 7. Save experiment results
# ------------------------------------------

# Save base rankings for mechanism ablation
with open(
    f"{OUT_DIR}/nfcorpus_bm25_rankings.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(bm25_rankings, f, ensure_ascii=False)

with open(
    f"{OUT_DIR}/nfcorpus_dense_rankings.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(dense_rankings, f, ensure_ascii=False)

print("NFCorpus base rankings saved.")

summary = pd.DataFrame(rows)

summary.to_csv(
    f"{OUT_DIR}/nfcorpus_summary.csv",
    index=False
)

weights = pd.DataFrame(weight_rows)

weights.to_csv(
    f"{OUT_DIR}/nfcorpus_weights.csv",
    index=False
)

with open(
    f"{OUT_DIR}/nfcorpus_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump({
        "dataset": DATASET,
        "model": "all-MiniLM-L6-v2",
        "beta": BETA,
        "feature_mean_source": "SciFact development",
        "feature_mean": MU,
        "feature_std": SIGMA,
        "rrf_k": RRF_K,
        "top_k": TOP_K,
        "evaluation_k": EVAL_K,
        "documents": len(doc_ids),
        "test_queries": len(query_ids)
    }, f, indent=2)

print("\n========== NFCORPUS RESULTS ==========")
print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\n========== WEIGHT STATISTICS ==========")
print(
    weights["adaptive_alpha"].describe()
)

print("\nCross-dataset evaluation completed.")
