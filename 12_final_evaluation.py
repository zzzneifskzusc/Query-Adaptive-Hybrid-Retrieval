import os
import re
import json
import math
from collections import Counter

import pandas as pd

from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval


# ==========================================
# 1. Paths and configuration
# ==========================================

DATA_PATH = "datasets/scifact"
OUTPUT_DIR = "results/final_evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# Use parameters selected on development data
config = load_json(
    "results/adaptive_rrf/experiment_config.json"
)

BETA = float(config["selected_beta"])
FIXED_ALPHA = float(config["selected_fixed_alpha"])
FEATURE_MEAN = float(config["feature_mean"])
FEATURE_STD = float(config["feature_std"])
RRF_K = int(config["rrf_k"])

TOP_K = 100
EVAL_K = 10

print("Frozen adaptive beta:", BETA)
print("Development-selected fixed alpha:", FIXED_ALPHA)
print("RRF k:", RRF_K)

assert FEATURE_STD > 0
assert RRF_K > 0


# ==========================================
# 2. Load SciFact test data
# ==========================================

corpus, queries, qrels = GenericDataLoader(
    data_folder=DATA_PATH
).load(split="test")

queries = {
    str(qid): text
    for qid, text in queries.items()
}

qrels = {
    str(qid): {
        str(doc_id): int(rel)
        for doc_id, rel in docs.items()
    }
    for qid, docs in qrels.items()
}

bm25 = load_json("results/bm25_results.json")
dense = load_json("results/dense_results.json")
rrf = load_json("results/rrf_results.json")

assert set(queries) == set(bm25)
assert set(queries) == set(dense)
assert set(queries) == set(rrf)

print("Test queries:", len(queries))
print("Documents:", len(corpus))


# ==========================================
# 3. Reconstruct corpus IDF features
# ==========================================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


document_frequency = Counter()
n_docs = len(corpus)

for doc in corpus.values():
    text = (
        doc.get("title", "")
        + " "
        + doc.get("text", "")
    )
    document_frequency.update(set(tokenize(text)))


def mean_query_idf(query_text):
    tokens = tokenize(query_text)

    known_tokens = [
        token for token in tokens
        if document_frequency.get(token, 0) > 0
    ]

    if not known_tokens:
        return 0.0

    return sum(
        math.log(
            (n_docs + 1)
            / (document_frequency[token] + 1)
        )
        for token in known_tokens
    ) / len(known_tokens)


# ==========================================
# 4. Frozen adaptive weighting rule
# ==========================================

def get_adaptive_alpha(query_text):
    idf = mean_query_idf(query_text)

    z = (idf - FEATURE_MEAN) / FEATURE_STD

    alpha = 0.5 + BETA * z

    # Same bounds as development experiment
    return min(0.85, max(0.15, alpha))


# ==========================================
# 5. Weighted RRF fusion
# ==========================================

def fuse_one_query(qid, alpha):
    scores = {}

    for rank, doc_id in enumerate(
        bm25[qid], start=1
    ):
        scores[doc_id] = (
            scores.get(doc_id, 0.0)
            + alpha / (RRF_K + rank)
        )

    for rank, doc_id in enumerate(
        dense[qid], start=1
    ):
        scores[doc_id] = (
            scores.get(doc_id, 0.0)
            + (1 - alpha) / (RRF_K + rank)
        )

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return [
        doc_id for doc_id, _ in ranked[:TOP_K]
    ]


adaptive_results = {}
fixed_results = {}
alpha_rows = []

for qid, text in queries.items():

    alpha = get_adaptive_alpha(text)

    adaptive_results[qid] = fuse_one_query(
        qid, alpha
    )

    fixed_results[qid] = fuse_one_query(
        qid, FIXED_ALPHA
    )

    alpha_rows.append({
        "query_id": qid,
        "query": text,
        "mean_idf": mean_query_idf(text),
        "adaptive_alpha": alpha
    })


# ==========================================
# 6. Official BEIR evaluation
# ==========================================

def evaluate(rankings):
    run = {}

    for qid, doc_ids in rankings.items():
        run[qid] = {
            doc_id: 1.0 / rank
            for rank, doc_id in enumerate(
                doc_ids, start=1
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


# ==========================================
# 7. Compare methods
# ==========================================

methods = {
    "BM25": bm25,
    "Dense": dense,
    "Equal RRF": rrf,
    "Fixed RRF (dev-selected)": fixed_results,
    "Adaptive IDF-RRF": adaptive_results
}

rows = []

for method_name, rankings in methods.items():
    metrics = evaluate(rankings)

    rows.append({
        "Method": method_name,
        **metrics
    })

    print(method_name, metrics)


# ==========================================
# 8. Additional fixed 0.75 reference
# ==========================================

# This reference was already explored on the
# test set previously. It is NOT a fresh
# independent test baseline.

fixed075 = {
    qid: fuse_one_query(qid, 0.75)
    for qid in queries
}

reference_metrics = evaluate(fixed075)

rows.append({
    "Method": "Fixed 0.75 (exploratory)",
    **reference_metrics
})


# ==========================================
# 9. Save final results
# ==========================================

summary = pd.DataFrame(rows)

summary.to_csv(
    f"{OUTPUT_DIR}/final_summary.csv",
    index=False
)

pd.DataFrame(alpha_rows).to_csv(
    f"{OUTPUT_DIR}/query_weights.csv",
    index=False,
    encoding="utf-8-sig"
)

save_json(
    adaptive_results,
    f"{OUTPUT_DIR}/adaptive_rankings.json"
)

save_json({
    "selected_beta": BETA,
    "selected_fixed_alpha": FIXED_ALPHA,
    "rrf_k": RRF_K,
    "evaluation_k": EVAL_K,
    "test_queries": len(queries),
    "parameter_source":
        "results/adaptive_rrf/experiment_config.json"
}, f"{OUTPUT_DIR}/final_config.json")


# ==========================================
# 10. Display results
# ==========================================

print("\n========== FINAL TEST RESULTS ==========")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

alpha_df = pd.DataFrame(alpha_rows)

print("\n========== ADAPTIVE WEIGHT STATISTICS ==========")

print(
    alpha_df["adaptive_alpha"].describe().to_string()
)

print("\nSaved in:", OUTPUT_DIR)
print("Final evaluation completed.")
