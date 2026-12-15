import os
import json
import math
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader


# ==========================================
# 1. Load dataset and rankings
# ==========================================

_, queries, qrels = GenericDataLoader(
    data_folder="datasets/scifact"
).load(split="test")

with open(
    "results/weighted_rrf/rankings_alpha_0.50.json",
    encoding="utf-8"
) as f:
    rrf_050 = json.load(f)

with open(
    "results/weighted_rrf/rankings_alpha_0.75.json",
    encoding="utf-8"
) as f:
    rrf_075 = json.load(f)

os.makedirs("results/query_analysis", exist_ok=True)


# ==========================================
# 2. Calculate metrics for one query
# ==========================================

def calculate_metrics(doc_ids, relevant_docs):

    top10 = doc_ids[:10]

    relevant = {
        str(doc_id): float(rel)
        for doc_id, rel in relevant_docs.items()
        if rel > 0
    }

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
        relevant.values(), reverse=True
    )[:10]

    ideal_dcg = dcg(ideal)

    ndcg = (
        dcg(actual) / ideal_dcg
        if ideal_dcg > 0 else 0.0
    )

    return recall, mrr, ndcg


# ==========================================
# 3. Compare query-level results
# ==========================================

rows = []

for qid, query_text in queries.items():

    qid = str(qid)

    a = calculate_metrics(
        rrf_050[qid],
        qrels.get(qid, {})
    )

    b = calculate_metrics(
        rrf_075[qid],
        qrels.get(qid, {})
    )

    rows.append({
        "query_id": qid,
        "query": query_text,
        "query_length": len(query_text.split()),
        "Recall_050": a[0],
        "Recall_075": b[0],
        "MRR_050": a[1],
        "MRR_075": b[1],
        "nDCG_050": a[2],
        "nDCG_075": b[2],
        "Recall_change": b[0] - a[0],
        "MRR_change": b[1] - a[1],
        "nDCG_change": b[2] - a[2]
    })


df = pd.DataFrame(rows)


# ==========================================
# 4. Save query-level results
# ==========================================

output = "results/query_analysis/query_comparison.csv"

df.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 5. Count improvements and regressions
# ==========================================

print("\n========== QUERY-LEVEL ANALYSIS ==========")

for metric in ["Recall", "MRR", "nDCG"]:

    changes = df[f"{metric}_change"]

    improved = (changes > 1e-10).sum()
    worsened = (changes < -1e-10).sum()
    unchanged = len(changes) - improved - worsened

    print(f"\n{metric}@10:")
    print("Improved :", improved)
    print("Worsened :", worsened)
    print("Unchanged:", unchanged)
    print("Mean change:", round(changes.mean(), 6))


# ==========================================
# 6. Print top improvement / regression
# ==========================================

print("\n========== TOP nDCG IMPROVEMENTS ==========")

print(
    df.nlargest(5, "nDCG_change")[
        ["query_id", "query", "nDCG_change"]
    ].to_string(index=False)
)

print("\n========== TOP nDCG REGRESSIONS ==========")

print(
    df.nsmallest(5, "nDCG_change")[
        ["query_id", "query", "nDCG_change"]
    ].to_string(index=False)
)

print("\nSaved to:", output)
print("Analysis completed.")
