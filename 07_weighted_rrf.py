import os
import json
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval


# ==========================================
# 1. Configuration
# ==========================================

DATASET_PATH = "datasets/scifact"
RESULTS_PATH = "results"
OUTPUT_PATH = "results/weighted_rrf"

RRF_K = 60
TOP_K = 100
EVAL_K = 10

# Predetermined exploratory weights
ALPHAS = [0.25, 0.50, 0.75]

os.makedirs(OUTPUT_PATH, exist_ok=True)


# ==========================================
# 2. Load original retrieval rankings
# ==========================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


bm25_results = load_json(
    os.path.join(RESULTS_PATH, "bm25_results.json")
)

dense_results = load_json(
    os.path.join(RESULTS_PATH, "dense_results.json")
)

original_rrf = load_json(
    os.path.join(RESULTS_PATH, "rrf_results.json")
)

assert set(bm25_results) == set(dense_results), (
    "BM25 and Dense query IDs do not match."
)

assert set(bm25_results) == set(original_rrf), (
    "Original RRF query IDs do not match."
)

print("Original retrieval results loaded.")
print("BM25 queries:", len(bm25_results))
print("Dense queries:", len(dense_results))


# ==========================================
# 3. Load SciFact test relevance judgments
# ==========================================

corpus, queries, qrels = GenericDataLoader(
    data_folder=DATASET_PATH
).load(split="test")

qrels = {
    str(qid): {
        str(doc_id): int(rel)
        for doc_id, rel in docs.items()
    }
    for qid, docs in qrels.items()
}

assert set(bm25_results) == set(map(str, queries)), (
    "Retrieval query IDs do not match the SciFact test queries."
)

print("SciFact test queries:", len(queries))


# ==========================================
# 4. Weighted Reciprocal Rank Fusion
# ==========================================

def weighted_rrf(bm25_rankings, dense_rankings, alpha):
    """
    alpha: BM25 weight
    1-alpha: Dense weight
    """

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    all_results = {}

    for query_id in bm25_rankings:

        scores = {}

        # BM25 contribution
        for rank, doc_id in enumerate(
            bm25_rankings[query_id], start=1
        ):
            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + alpha / (RRF_K + rank)
            )

        # Dense contribution
        for rank, doc_id in enumerate(
            dense_rankings[query_id], start=1
        ):
            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + (1 - alpha) / (RRF_K + rank)
            )

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0])
        )

        all_results[query_id] = [
            doc_id for doc_id, score in ranked[:TOP_K]
        ]

    return all_results


# ==========================================
# 5. BEIR evaluation
# ==========================================

def evaluate_rankings(rankings):

    # Convert ranked lists to BEIR run format
    run = {}

    for query_id, doc_ids in rankings.items():
        run[query_id] = {
            doc_id: 1.0 / rank
            for rank, doc_id in enumerate(doc_ids, start=1)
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
# 6. Run experiments
# ==========================================

summary = []

# Evaluate original standard RRF
baseline_metrics = evaluate_rankings(original_rrf)

summary.append({
    "Method": "Original RRF",
    "Alpha": 0.50,
    **baseline_metrics
})

print("\nOriginal RRF:")
print(baseline_metrics)


for alpha in ALPHAS:

    print(f"\nRunning Weighted RRF, alpha={alpha:.2f}")

    rankings = weighted_rrf(
        bm25_results,
        dense_results,
        alpha
    )

    # The alpha=0.5 method should reproduce
    # the original RRF ranking.
    if alpha == 0.50:
        mismatched_queries = [
            qid for qid in original_rrf
            if rankings[qid] != original_rrf[qid]
        ]

        print(
            "Equal-weight ranking mismatches:",
            len(mismatched_queries)
        )

        if mismatched_queries:
            print(
                "First mismatched query:",
                mismatched_queries[0]
            )

    metrics = evaluate_rankings(rankings)

    summary.append({
        "Method": "Weighted RRF",
        "Alpha": alpha,
        **metrics
    })

    # Save document rankings
    output_file = os.path.join(
        OUTPUT_PATH,
        f"rankings_alpha_{alpha:.2f}.json"
    )

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            rankings,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        "Recall@10 =", f"{metrics['Recall@10']:.5f}"
    )
    print(
        "MRR@10    =", f"{metrics['MRR@10']:.5f}"
    )
    print(
        "nDCG@10   =", f"{metrics['nDCG@10']:.5f}"
    )


# ==========================================
# 7. Save comparison
# ==========================================

summary_df = pd.DataFrame(summary)

summary_file = os.path.join(
    OUTPUT_PATH,
    "weighted_rrf_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)

print("\n========== FINAL RESULTS ==========")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nResults saved to:", summary_file)
print("Experiment completed.")
