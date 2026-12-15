import os
import re
import json
import math
import random
from collections import Counter

import numpy as np
import pandas as pd
from beir.datasets.data_loader import GenericDataLoader

DATA_PATH = "datasets/scifact"
OUT_DIR = "results/robustness"
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [21, 42, 63, 84, 105]
BETAS = [-0.4, -0.2, 0.0, 0.2, 0.4]
FIXED_ALPHAS = [0.25, 0.5, 0.75]
RRF_K = 60
TOP_K = 10


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


corpus, queries, raw_qrels = GenericDataLoader(
    data_folder=DATA_PATH
).load(split="train")

queries = {str(k): v for k, v in queries.items()}
qrels = {
    str(qid): {
        str(doc_id): float(rel)
        for doc_id, rel in docs.items()
    }
    for qid, docs in raw_qrels.items()
}

bm25 = load_json(
    "results/train_rankings/bm25_train_results.json"
)
dense = load_json(
    "results/train_rankings/dense_train_results.json"
)

assert set(queries) == set(qrels) == set(bm25) == set(dense)


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# Corpus-based IDF, independent of query labels
df = Counter()

for document in corpus.values():
    text = (
        document.get("title", "")
        + " "
        + document.get("text", "")
    )
    df.update(set(tokenize(text)))

n_docs = len(corpus)


def mean_idf(text):
    tokens = [
        t for t in tokenize(text)
        if df.get(t, 0) > 0
    ]

    if not tokens:
        return 0.0

    return sum(
        math.log((n_docs + 1) / (df[t] + 1))
        for t in tokens
    ) / len(tokens)


features = {
    qid: mean_idf(text)
    for qid, text in queries.items()
}


def fuse(qid, alpha):
    scores = {}

    for rank, doc in enumerate(bm25[qid], start=1):
        scores[doc] = (
            scores.get(doc, 0.0)
            + alpha / (RRF_K + rank)
        )

    for rank, doc in enumerate(dense[qid], start=1):
        scores[doc] = (
            scores.get(doc, 0.0)
            + (1 - alpha) / (RRF_K + rank)
        )

    return [
        doc for doc, _ in sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )[:TOP_K]
    ]


def evaluate_query(qid, ranking):
    relevant = {
        d: rel for d, rel in qrels[qid].items()
        if rel > 0
    }

    hits = sum(d in relevant for d in ranking)
    recall = hits / len(relevant) if relevant else 0.0

    mrr = 0.0
    for rank, doc in enumerate(ranking, start=1):
        if doc in relevant:
            mrr = 1.0 / rank
            break

    def dcg(values):
        return sum(
            (2 ** rel - 1) / math.log2(i + 2)
            for i, rel in enumerate(values)
        )

    actual = [relevant.get(d, 0.0) for d in ranking]
    ideal = sorted(
        relevant.values(), reverse=True
    )[:TOP_K]

    ideal_dcg = dcg(ideal)
    ndcg = dcg(actual) / ideal_dcg if ideal_dcg else 0.0

    return np.array([recall, mrr, ndcg])


def evaluate_subset(ids, weight_function):
    results = [
        evaluate_query(
            qid,
            fuse(qid, weight_function(qid))
        )
        for qid in ids
    ]

    return np.mean(results, axis=0)


all_rows = []
selection_rows = []

for seed in SEEDS:
    ids = sorted(queries.keys())
    random.Random(seed).shuffle(ids)

    n_fit = int(len(ids) * 0.8)
    fit_ids = ids[:n_fit]
    val_ids = ids[n_fit:]

    fit_values = np.array([
        features[qid] for qid in fit_ids
    ])

    mu = float(fit_values.mean())
    sigma = max(float(fit_values.std()), 1e-8)

    def adaptive_weight(qid, beta):
        z = (features[qid] - mu) / sigma
        return min(0.85, max(0.15, 0.5 + beta * z))

    # Select beta using development training only
    beta_scores = []

    for beta in BETAS:
        scores = evaluate_subset(
            fit_ids,
            lambda qid, b=beta: adaptive_weight(qid, b)
        )
        beta_scores.append((beta, scores[2]))

    best_beta = sorted(
        beta_scores,
        key=lambda x: (-x[1], abs(x[0]), x[0])
    )[0][0]

    # Select a competitive fixed-weight baseline
    fixed_scores = []

    for alpha in FIXED_ALPHAS:
        scores = evaluate_subset(
            fit_ids,
            lambda qid, a=alpha: a
        )
        fixed_scores.append((alpha, scores[2]))

    best_alpha = sorted(
        fixed_scores,
        key=lambda x: (-x[1], abs(x[0] - 0.5))
    )[0][0]

    methods = {
        "Equal RRF": lambda qid: 0.5,
        "Tuned Fixed RRF": (
            lambda qid, a=best_alpha: a
        ),
        "Adaptive IDF-RRF": (
            lambda qid, b=best_beta: adaptive_weight(qid, b)
        )
    }

    for name, weight_fn in methods.items():
        recall, mrr, ndcg = evaluate_subset(
            val_ids, weight_fn
        )

        all_rows.append({
            "seed": seed,
            "method": name,
            "Recall@10": recall,
            "MRR@10": mrr,
            "nDCG@10": ndcg
        })

    selection_rows.append({
        "seed": seed,
        "selected_beta": best_beta,
        "selected_fixed_alpha": best_alpha,
        "fit_queries": len(fit_ids),
        "validation_queries": len(val_ids)
    })

    print(
        f"Seed {seed}: beta={best_beta:+.2f}, "
        f"fixed_alpha={best_alpha:.2f}"
    )


results = pd.DataFrame(all_rows)
selections = pd.DataFrame(selection_rows)

results.to_csv(
    f"{OUT_DIR}/multi_seed_results.csv",
    index=False
)
selections.to_csv(
    f"{OUT_DIR}/parameter_selections.csv",
    index=False
)

# Compare methods within the same seed
wide = results.pivot(
    index="seed",
    columns="method",
    values="nDCG@10"
)

wide["Adaptive_vs_Equal"] = (
    wide["Adaptive IDF-RRF"] - wide["Equal RRF"]
)

wide["Adaptive_vs_TunedFixed"] = (
    wide["Adaptive IDF-RRF"] - wide["Tuned Fixed RRF"]
)

wide.to_csv(f"{OUT_DIR}/ndcg_differences.csv")

print("\n========== nDCG DIFFERENCES ==========")
print(wide.to_string(float_format=lambda x: f"{x:.5f}"))

print("\n========== SUMMARY ==========")
print(
    results.groupby("method")[
        ["Recall@10", "MRR@10", "nDCG@10"]
    ].agg(["mean", "std"]).round(5)
)

print("\nAdaptive better than Equal RRF in:",
      int((wide["Adaptive_vs_Equal"] > 0).sum()),
      "out of", len(SEEDS), "splits")

print("Adaptive better than Tuned Fixed in:",
      int((wide["Adaptive_vs_TunedFixed"] > 0).sum()),
      "out of", len(SEEDS), "splits")

print("\nRobustness analysis completed.")
