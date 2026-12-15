import os
import json
import math
import numpy as np
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader

OUTPUT_DIR = "results/statistical_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TOP_K = 10
BOOTSTRAP_SAMPLES = 5000
SEED = 42


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load SciFact test queries and relevance judgments
_, queries, raw_qrels = GenericDataLoader(
    data_folder="datasets/scifact"
).load(split="test")

queries = {
    str(qid): text for qid, text in queries.items()
}

qrels = {
    str(qid): {
        str(doc_id): float(rel)
        for doc_id, rel in docs.items()
    }
    for qid, docs in raw_qrels.items()
}

# Load saved rankings
equal = load_json("results/rrf_results.json")

adaptive = load_json(
    "results/final_evaluation/adaptive_rankings.json"
)

fixed075 = load_json(
    "results/weighted_rrf/rankings_alpha_0.75.json"
)

methods = {
    "Equal RRF": equal,
    "Adaptive IDF-RRF": adaptive,
    "Fixed 0.75 (exploratory)": fixed075
}

assert all(
    set(rankings) == set(queries)
    for rankings in methods.values()
)


def calculate_metrics(qid, ranking):
    relevant = {
        doc_id: rel
        for doc_id, rel in qrels[qid].items()
        if rel > 0
    }

    top10 = ranking[:TOP_K]

    # Recall
    hits = sum(doc_id in relevant for doc_id in top10)
    recall = hits / len(relevant) if relevant else 0.0

    # MRR
    mrr = 0.0
    for rank, doc_id in enumerate(top10, start=1):
        if doc_id in relevant:
            mrr = 1.0 / rank
            break

    # nDCG
    def dcg(grades):
        return sum(
            (2 ** rel - 1) / math.log2(rank + 2)
            for rank, rel in enumerate(grades)
        )

    actual = [relevant.get(doc_id, 0.0) for doc_id in top10]
    ideal = sorted(relevant.values(), reverse=True)[:TOP_K]

    ideal_score = dcg(ideal)
    ndcg = dcg(actual) / ideal_score if ideal_score > 0 else 0.0

    return {
        "Recall@10": recall,
        "MRR@10": mrr,
        "nDCG@10": ndcg
    }


# Build per-query result table
rows = []

for qid, text in queries.items():
    row = {"query_id": qid, "query": text}

    for method, rankings in methods.items():
        metrics = calculate_metrics(qid, rankings[qid])

        for metric, value in metrics.items():
            row[f"{method} | {metric}"] = value

    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(
    f"{OUTPUT_DIR}/per_query_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# Verify our per-query metric means against
# previously reported evaluation results
expected = {
    "Equal RRF": [0.80589, 0.64719, 0.68165],
    "Adaptive IDF-RRF": [0.81406, 0.64468, 0.68286],
    "Fixed 0.75 (exploratory)": [0.80144, 0.66552, 0.69143]
}
metric_names = ["Recall@10", "MRR@10", "nDCG@10"]

for method, values in expected.items():
    for metric, target in zip(metric_names, values):
        observed = df[f"{method} | {metric}"].mean()
        assert abs(observed - target) < 0.00002, (
            f"Metric mismatch: {method}, {metric}: {observed}"
        )

print("Metric verification passed.")


# Paired bootstrap over the same 300 queries
rng = np.random.default_rng(SEED)
statistics = []

for baseline in ["Equal RRF", "Fixed 0.75 (exploratory)"]:
    print(f"\n===== Adaptive vs {baseline} =====")

    for metric in metric_names:
        adaptive_values = df[
            f"Adaptive IDF-RRF | {metric}"
        ].to_numpy()

        baseline_values = df[
            f"{baseline} | {metric}"
        ].to_numpy()

        differences = adaptive_values - baseline_values
        mean_change = float(differences.mean())

        # Resample query indices jointly for paired comparison
        n = len(differences)
        bootstrap_means = np.empty(BOOTSTRAP_SAMPLES)

        for i in range(BOOTSTRAP_SAMPLES):
            indices = rng.integers(0, n, size=n)
            bootstrap_means[i] = differences[indices].mean()

        ci_low, ci_high = np.percentile(
            bootstrap_means, [2.5, 97.5]
        )

        improved = int((differences > 1e-10).sum())
        worsened = int((differences < -1e-10).sum())
        unchanged = n - improved - worsened

        statistics.append({
            "Baseline": baseline,
            "Metric": metric,
            "Mean difference": mean_change,
            "CI lower": ci_low,
            "CI upper": ci_high,
            "Improved queries": improved,
            "Worsened queries": worsened,
            "Unchanged queries": unchanged
        })

        print(
            f"{metric}: change={mean_change:+.5f}, "
            f"95% bootstrap CI=[{ci_low:+.5f}, {ci_high:+.5f}], "
            f"win/loss/tie={improved}/{worsened}/{unchanged}"
        )

stats_df = pd.DataFrame(statistics)

stats_df.to_csv(
    f"{OUTPUT_DIR}/bootstrap_comparison.csv",
    index=False
)


# Identify the largest nDCG changes vs Equal RRF
df["nDCG_change"] = (
    df["Adaptive IDF-RRF | nDCG@10"]
    - df["Equal RRF | nDCG@10"]
)

case_columns = [
    "query_id",
    "query",
    "Equal RRF | nDCG@10",
    "Adaptive IDF-RRF | nDCG@10",
    "nDCG_change"
]

best_cases = df.nlargest(10, "nDCG_change")[case_columns]
worst_cases = df.nsmallest(10, "nDCG_change")[case_columns]

best_cases.to_csv(
    f"{OUTPUT_DIR}/top_improvements.csv",
    index=False,
    encoding="utf-8-sig"
)

worst_cases.to_csv(
    f"{OUTPUT_DIR}/top_regressions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== TOP 5 IMPROVEMENTS =====")
print(best_cases.head(5).to_string(index=False))

print("\n===== TOP 5 REGRESSIONS =====")
print(worst_cases.head(5).to_string(index=False))

print("\nStatistical analysis completed.")
print("Results saved to:", OUTPUT_DIR)
