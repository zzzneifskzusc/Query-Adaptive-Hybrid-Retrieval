
import os
import json
import math
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader


# ==========================================
# 1. Load SciFact dataset and qrels
# ==========================================

print("Loading SciFact evaluation data...")

corpus, queries, qrels = GenericDataLoader(
    data_folder="datasets/scifact"
).load(split="test")

print("Total queries:", len(queries))


# ==========================================
# 2. Load retrieval results
# ==========================================

print("\nLoading retrieval results...")

systems = {
    "BM25": "results/bm25_results.json",
    "Dense": "results/dense_results.json",
    "Hybrid (RRF)": "results/rrf_results.json"
}

runs = {}

for name, path in systems.items():

    with open(path, "r", encoding="utf-8") as f:
        runs[name] = json.load(f)

    print(f"{name}: {len(runs[name])} queries loaded")


# ==========================================
# 3. Normalize qrels IDs
# ==========================================

qrels = {
    str(qid): {
        str(doc_id): float(rel)
        for doc_id, rel in documents.items()
    }
    for qid, documents in qrels.items()
}

query_ids = [str(qid) for qid in queries.keys()]

relevance_grades = sorted({
    rel
    for documents in qrels.values()
    for rel in documents.values()
})

print("\nRelevance grades:", relevance_grades)


# ==========================================
# 4. Define DCG calculation
# ==========================================

def calculate_dcg(relevance_scores):

    dcg = 0.0

    for rank, relevance in enumerate(
        relevance_scores, start=1
    ):

        gain = (2 ** relevance) - 1

        discount = math.log2(rank + 1)

        dcg += gain / discount

    return dcg


# ==========================================
# 5. Define evaluation function
# ==========================================

def evaluate_system(run, qrels, query_ids, k=10):

    recall_scores = []
    mrr_scores = []
    ndcg_scores = []

    per_query_results = []

    for query_id in query_ids:

        relevant_docs = qrels.get(query_id, {})

        relevant_set = {
            doc_id
            for doc_id, rel in relevant_docs.items()
            if rel > 0
        }

        retrieved_docs = run.get(query_id, [])[:k]

        # ----- Recall@10 -----

        hits = sum(
            1 for doc_id in retrieved_docs
            if doc_id in relevant_set
        )

        recall = (
            hits / len(relevant_set)
            if relevant_set else 0.0
        )

        # ----- MRR@10 -----

        reciprocal_rank = 0.0

        for rank, doc_id in enumerate(
            retrieved_docs, start=1
        ):

            if doc_id in relevant_set:

                reciprocal_rank = 1.0 / rank

                break

        # ----- nDCG@10 -----

        actual_relevances = [
            relevant_docs.get(doc_id, 0.0)
            for doc_id in retrieved_docs
        ]

        dcg = calculate_dcg(actual_relevances)

        ideal_relevances = sorted(
            [
                rel for rel in relevant_docs.values()
                if rel > 0
            ],
            reverse=True
        )[:k]

        idcg = calculate_dcg(ideal_relevances)

        ndcg = dcg / idcg if idcg > 0 else 0.0

        recall_scores.append(recall)
        mrr_scores.append(reciprocal_rank)
        ndcg_scores.append(ndcg)

        per_query_results.append({
            "query_id": query_id,
            "Recall@10": recall,
            "MRR@10": reciprocal_rank,
            "nDCG@10": ndcg
        })

    # Average across all test queries

    summary = {
        "Recall@10": sum(recall_scores) / len(recall_scores),
        "MRR@10": sum(mrr_scores) / len(mrr_scores),
        "nDCG@10": sum(ndcg_scores) / len(ndcg_scores)
    }

    return summary, per_query_results


# ==========================================
# 6. Evaluate all three systems
# ==========================================

print("\n========== Evaluation ==========")

summary_rows = []
all_query_results = []

for name, run in runs.items():

    print(f"\nEvaluating {name}...")

    summary, per_query = evaluate_system(
        run,
        qrels,
        query_ids,
        k=10
    )

    summary_rows.append({
        "Method": name,
        **summary
    })

    for item in per_query:

        all_query_results.append({
            "Method": name,
            **item
        })


# ==========================================
# 7. Display comparison table
# ==========================================

summary_df = pd.DataFrame(summary_rows)

print("\n========== Final Comparison ==========")

print(
    summary_df.to_string(
        index=False,
        formatters={
            "Recall@10": "{:.4f}".format,
            "MRR@10": "{:.4f}".format,
            "nDCG@10": "{:.4f}".format
        }
    )
)


# ==========================================
# 8. Save evaluation results
# ==========================================

os.makedirs("results", exist_ok=True)

summary_df.to_csv(
    "results/evaluation_summary.csv",
    index=False
)

pd.DataFrame(all_query_results).to_csv(
    "results/per_query_metrics.csv",
    index=False
)


# ==========================================
# 9. Inspect the first query
# ==========================================

sample_query_id = query_ids[0]

print("\n========== First Query Analysis ==========")

print("Query:", queries[sample_query_id])

relevant_docs = {
    doc_id
    for doc_id, rel in qrels.get(
        sample_query_id, {}
    ).items()
    if rel > 0
}

print("Number of relevant documents:", len(relevant_docs))

for name, run in runs.items():

    ranked_docs = run.get(sample_query_id, [])[:10]

    first_hit = next(
        (
            rank
            for rank, doc_id in enumerate(
                ranked_docs, start=1
            )
            if doc_id in relevant_docs
        ),
        None
    )

    print(f"{name}: First relevant document rank = {first_hit}")


# ==========================================
# 10. Completion
# ==========================================

print("\n========== Completed ==========")

print("Summary saved to: results/evaluation_summary.csv")

print("Per-query results saved to: results/per_query_metrics.csv")

print("\nEvaluation finished successfully!")
