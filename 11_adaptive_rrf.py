import os
import re
import json
import math
import random
from collections import Counter

import pandas as pd

from beir.datasets.data_loader import GenericDataLoader


# ==========================================
# 1. Configuration
# ==========================================

DATA_PATH = "datasets/scifact"
TRAIN_PATH = "results/train_rankings"
OUT_DIR = "results/adaptive_rrf"

RRF_K = 60
TOP_K = 100
EVAL_K = 10
SEED = 42

# Candidate strengths of the IDF-based adjustment
BETAS = [-0.4, -0.2, 0.0, 0.2, 0.4]

# Conventional fixed-weight baselines
FIXED_ALPHAS = [0.25, 0.50, 0.75]

os.makedirs(OUT_DIR, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ==========================================
# 2. Load training data and rankings
# ==========================================

corpus, queries, qrels = GenericDataLoader(
    data_folder=DATA_PATH
).load(split="train")

bm25 = load_json(
    f"{TRAIN_PATH}/bm25_train_results.json"
)

dense = load_json(
    f"{TRAIN_PATH}/dense_train_results.json"
)

queries = {str(k): v for k, v in queries.items()}

qrels = {
    str(qid): {
        str(doc_id): float(rel)
        for doc_id, rel in docs.items()
    }
    for qid, docs in qrels.items()
}

assert set(queries) == set(bm25) == set(dense)

# Reproducible split
query_ids = sorted(queries.keys())
random.Random(SEED).shuffle(query_ids)

n_train = int(len(query_ids) * 0.8)

fit_ids = query_ids[:n_train]
val_ids = query_ids[n_train:]

assert not (set(fit_ids) & set(val_ids))

print("Development training queries:", len(fit_ids))
print("Development validation queries:", len(val_ids))


# ==========================================
# 3. Calculate corpus IDF
# ==========================================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


print("\nCalculating corpus IDF...")

df = Counter()
n_docs = len(corpus)

for doc in corpus.values():

    text = (
        doc.get("title", "")
        + " "
        + doc.get("text", "")
    )

    df.update(set(tokenize(text)))


def mean_query_idf(query_text):
    tokens = tokenize(query_text)

    # Ignore terms not present in the corpus
    known = [t for t in tokens if df.get(t, 0) > 0]

    if not known:
        return 0.0

    return sum(
        math.log((n_docs + 1) / (df[t] + 1))
        for t in known
    ) / len(known)


features = {
    qid: mean_query_idf(text)
    for qid, text in queries.items()
}

# Feature normalization uses training queries only
fit_values = [features[qid] for qid in fit_ids]

feature_mean = sum(fit_values) / len(fit_values)

feature_std = math.sqrt(
    sum((v - feature_mean) ** 2 for v in fit_values)
    / len(fit_values)
)

feature_std = max(feature_std, 1e-8)


# ==========================================
# 4. Adaptive weight function
# ==========================================

def adaptive_alpha(qid, beta):

    z = (
        features[qid] - feature_mean
    ) / feature_std

    alpha = 0.5 + beta * z

    # Prevent extreme weights
    return min(0.85, max(0.15, alpha))


# ==========================================
# 5. Weighted RRF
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


# ==========================================
# 6. Query-level evaluation
# ==========================================

def query_metrics(qid, ranking):

    relevant = {
        doc_id: rel
        for doc_id, rel in qrels[qid].items()
        if rel > 0
    }

    top10 = ranking[:EVAL_K]

    hits = sum(
        doc_id in relevant
        for doc_id in top10
    )

    recall = (
        hits / len(relevant)
        if relevant else 0.0
    )

    mrr = 0.0

    for rank, doc_id in enumerate(
        top10, start=1
    ):
        if doc_id in relevant:
            mrr = 1.0 / rank
            break

    def dcg(values):
        return sum(
            (2 ** rel - 1) / math.log2(i + 2)
            for i, rel in enumerate(values)
        )

    actual = [
        relevant.get(doc_id, 0.0)
        for doc_id in top10
    ]

    ideal = sorted(
        relevant.values(),
        reverse=True
    )[:EVAL_K]

    ideal_dcg = dcg(ideal)

    ndcg = (
        dcg(actual) / ideal_dcg
        if ideal_dcg > 0 else 0.0
    )

    return {
        "Recall@10": recall,
        "MRR@10": mrr,
        "nDCG@10": ndcg
    }


def evaluate_subset(ids, alpha_function):

    rows = []

    for qid in ids:

        alpha = alpha_function(qid)
        ranking = fuse_one_query(qid, alpha)
        metrics = query_metrics(qid, ranking)

        rows.append({
            "query_id": qid,
            "alpha": alpha,
            "mean_idf": features[qid],
            **metrics
        })

    detail = pd.DataFrame(rows)

    means = {
        metric: float(detail[metric].mean())
        for metric in [
            "Recall@10",
            "MRR@10",
            "nDCG@10"
        ]
    }

    return means, detail


# ==========================================
# 7. Choose parameters on fit subset only
# ==========================================

print("\n========== PARAMETER SELECTION ==========")

tuning_rows = []

for beta in BETAS:

    metrics, _ = evaluate_subset(
        fit_ids,
        lambda qid, b=beta: adaptive_alpha(qid, b)
    )

    tuning_rows.append({
        "beta": beta,
        **metrics
    })

    print(
        f"beta={beta:+.2f}",
        f"nDCG={metrics['nDCG@10']:.5f}"
    )

tuning_df = pd.DataFrame(tuning_rows)

# Select by nDCG; ties favor simpler adjustment
best_row = sorted(
    tuning_rows,
    key=lambda row: (
        -row["nDCG@10"],
        abs(row["beta"]),
        row["beta"]
    )
)[0]

best_beta = float(best_row["beta"])

print("Selected beta:", best_beta)


# Also select a fixed-weight baseline on fit subset
fixed_fit_results = []

for alpha in FIXED_ALPHAS:

    metrics, _ = evaluate_subset(
        fit_ids,
        lambda qid, a=alpha: a
    )

    fixed_fit_results.append({
        "alpha": alpha,
        **metrics
    })

best_fixed = sorted(
    fixed_fit_results,
    key=lambda row: (
        -row["nDCG@10"],
        abs(row["alpha"] - 0.5)
    )
)[0]["alpha"]

print("Selected fixed alpha:", best_fixed)


# ==========================================
# 8. Independent development validation
# ==========================================

print("\n========== VALIDATION RESULTS ==========")

methods = {
    "Equal RRF": lambda qid: 0.50,
    "Fixed 0.25": lambda qid: 0.25,
    "Fixed 0.75": lambda qid: 0.75,
    "Tuned Fixed RRF": lambda qid: best_fixed,
    "Adaptive IDF-RRF": lambda qid: adaptive_alpha(
        qid, best_beta
    )
}

summary_rows = []
detail_rows = []

for name, alpha_function in methods.items():

    metrics, detail = evaluate_subset(
        val_ids,
        alpha_function
    )

    summary_rows.append({
        "Method": name,
        **metrics
    })

    detail["Method"] = name

    detail_rows.append(detail)

summary_df = pd.DataFrame(summary_rows)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ==========================================
# 9. Save reproducible results
# ==========================================

tuning_df.to_csv(
    f"{OUT_DIR}/beta_tuning.csv",
    index=False
)

pd.DataFrame(fixed_fit_results).to_csv(
    f"{OUT_DIR}/fixed_weight_tuning.csv",
    index=False
)

summary_df.to_csv(
    f"{OUT_DIR}/validation_summary.csv",
    index=False
)

pd.concat(detail_rows).to_csv(
    f"{OUT_DIR}/validation_per_query.csv",
    index=False
)

save_json({
    "seed": SEED,
    "fit_ids": fit_ids,
    "validation_ids": val_ids,
    "selected_beta": best_beta,
    "selected_fixed_alpha": best_fixed,
    "feature_mean": feature_mean,
    "feature_std": feature_std,
    "rrf_k": RRF_K,
    "candidate_betas": BETAS,
    "candidate_fixed_alphas": FIXED_ALPHAS
}, f"{OUT_DIR}/experiment_config.json")

print("\nFiles saved in:", OUT_DIR)
print("Adaptive RRF development experiment completed.")
