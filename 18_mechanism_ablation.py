import os
import json
import math

import numpy as np
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval

# ==========================================
# 1. Configuration
# ==========================================

OUT_DIR = "results/mechanism_ablation"
RRF_K = 60
TOP_K = 10
N_SHUFFLES = 30
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==========================================
# 2. Load data for each benchmark
# ==========================================

def load_dataset(dataset_name):

    if dataset_name == "scifact":
        bm25_path = "results/bm25_results.json"
        dense_path = "results/dense_results.json"
        weights_path = (
            "results/final_evaluation/query_weights.csv"
        )

    elif dataset_name == "nfcorpus":
        bm25_path = (
            "results/cross_dataset/"
            "nfcorpus_bm25_rankings.json"
        )
        dense_path = (
            "results/cross_dataset/"
            "nfcorpus_dense_rankings.json"
        )
        weights_path = (
            "results/cross_dataset/nfcorpus_weights.csv"
        )

    else:
        raise ValueError("Unknown dataset")

    _, queries, raw_qrels = GenericDataLoader(
        data_folder=f"datasets/{dataset_name}"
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
    for qid, docs in raw_qrels.items()
}

    bm25 = load_json(bm25_path)
    dense = load_json(dense_path)

    weights = pd.read_csv(
        weights_path,
        dtype={"query_id": str}
    )

    alpha_map = dict(zip(
        weights["query_id"],
        weights["adaptive_alpha"]
    ))

    assert len(alpha_map) == len(weights), (
        "Duplicate query IDs in weight file"
    )

    assert (
        set(queries)
        == set(qrels)
        == set(bm25)
        == set(dense)
        == set(alpha_map)
    ), "Query ID mismatch"

    return queries, qrels, bm25, dense, alpha_map


# ==========================================
# 3. Weighted rank fusion
# ==========================================

def fuse(qid, alpha, bm25, dense):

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
            + (1.0 - alpha) / (RRF_K + rank)
        )

    ranked = sorted(
        scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    return [
        doc_id for doc_id, _ in ranked[:TOP_K]
    ]


# ==========================================
# 4. Query-level evaluation
# ==========================================

def calculate_metrics(qid, ranking, qrels):

    relevant = {
        doc_id: float(rel)
        for doc_id, rel in qrels[qid].items()
        if rel > 0
    }

    top10 = ranking[:TOP_K]

    # Recall@10
    hits = sum(
        doc_id in relevant
        for doc_id in top10
    )

    recall = (
        hits / len(relevant)
        if relevant else 0.0
    )

    # MRR@10
    mrr = 0.0

    for rank, doc_id in enumerate(
        top10, start=1
    ):
        if doc_id in relevant:
            mrr = 1.0 / rank
            break

    # nDCG@10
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
    )[:TOP_K]

    ideal_dcg = dcg(ideal)

    ndcg = (
        dcg(actual) / ideal_dcg
        if ideal_dcg > 0 else 0.0
    )

    return np.array(
        [recall, mrr, ndcg],
        dtype=float
    )



def evaluate_method(ids, alpha_map, bm25, dense, qrels):

    run = {}

    for qid in ids:
        ranking = fuse(
            qid,
            float(alpha_map[qid]),
            bm25,
            dense
        )

        run[qid] = {
            doc_id: 1.0 / rank
            for rank, doc_id in enumerate(
                ranking, start=1
            )
        }

    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(
        qrels, run, [TOP_K]
    )

    mrr = EvaluateRetrieval.evaluate_custom(
        qrels, run, [TOP_K], metric="mrr"
    )

    return np.array([
        recall[f"Recall@{TOP_K}"],
        mrr[f"MRR@{TOP_K}"],
        ndcg[f"NDCG@{TOP_K}"]
    ], dtype=float)



# ==========================================
# 5. Run mechanism ablation
# ==========================================

summary_rows = []
shuffle_rows = []

for dataset_name in ["scifact", "nfcorpus"]:

    print(f"\n========== {dataset_name.upper()} ==========")

    queries, qrels, bm25, dense, adaptive = (
        load_dataset(dataset_name)
    )

    ids = sorted(queries.keys())

    alpha_values = np.array(
        [float(adaptive[qid]) for qid in ids]
    )

    mean_alpha = float(alpha_values.mean())

    print("Queries:", len(ids))
    print("Mean adaptive alpha:", round(mean_alpha, 5))

    # Method 1: equal-weight fusion
    equal_weights = {
        qid: 0.5
        for qid in ids
    }

    # Method 2: fixed at dataset mean alpha
    mean_weights = {
        qid: mean_alpha
        for qid in ids
    }

    # Method 3: original query-adaptive weights
    adaptive_weights = {
        qid: float(adaptive[qid])
        for qid in ids
    }

    methods = {
        "Equal RRF": equal_weights,
        "Fixed Mean Alpha (diagnostic)": mean_weights,
        "Adaptive IDF-RRF": adaptive_weights
    }

    for name, weight_map in methods.items():

        scores = evaluate_method(
            ids, weight_map, bm25, dense, qrels
        )

        summary_rows.append({
            "Dataset": dataset_name,
            "Method": name,
            "Recall@10": scores[0],
            "MRR@10": scores[1],
            "nDCG@10": scores[2]
        })

        print(
            f"{name:32s}",
            f"Recall={scores[0]:.5f}",
            f"MRR={scores[1]:.5f}",
            f"nDCG={scores[2]:.5f}"
        )

    # --------------------------------------
    # Method 4: shuffle query weights
    # --------------------------------------

    rng = np.random.default_rng(SEED)

    shuffled_results = []

    for shuffle_index in range(N_SHUFFLES):

        permuted = rng.permutation(alpha_values)

        shuffled_weights = {
            qid: float(alpha)
            for qid, alpha in zip(ids, permuted)
        }

        scores = evaluate_method(
            ids,
            shuffled_weights,
            bm25,
            dense,
            qrels
        )

        shuffled_results.append(scores)

        shuffle_rows.append({
            "Dataset": dataset_name,
            "Shuffle": shuffle_index + 1,
            "Recall@10": scores[0],
            "MRR@10": scores[1],
            "nDCG@10": scores[2]
        })

    shuffled_results = np.array(shuffled_results)

    mean_scores = shuffled_results.mean(axis=0)
    std_scores = shuffled_results.std(axis=0, ddof=1)

    summary_rows.append({
        "Dataset": dataset_name,
        "Method": "Shuffled Alpha (30-run mean)",
        "Recall@10": mean_scores[0],
        "MRR@10": mean_scores[1],
        "nDCG@10": mean_scores[2]
    })

    print("\nShuffled Alpha (30 runs):")

    for i, name in enumerate([
        "Recall@10",
        "MRR@10",
        "nDCG@10"
    ]):
        print(
            f"{name}: "
            f"mean={mean_scores[i]:.5f}, "
            f"std={std_scores[i]:.5f}"
        )


# ==========================================
# 6. Save results
# ==========================================

summary_df = pd.DataFrame(summary_rows)
shuffle_df = pd.DataFrame(shuffle_rows)

summary_df.to_csv(
    f"{OUT_DIR}/mechanism_ablation_summary.csv",
    index=False
)

shuffle_df.to_csv(
    f"{OUT_DIR}/shuffled_alpha_runs.csv",
    index=False
)

print("\n========== FINAL ABLATION TABLE ==========")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nMechanism ablation completed.")
print("Saved to:", OUT_DIR)
