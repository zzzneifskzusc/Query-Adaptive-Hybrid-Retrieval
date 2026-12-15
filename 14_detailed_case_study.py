import os
import json
import math
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader

# ==========================================
# 1. Configuration
# ==========================================

OUT_DIR = "results/case_study"
os.makedirs(OUT_DIR, exist_ok=True)

TOP_K = 10
TOP_CASES = 5


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==========================================
# 2. Load data and saved rankings
# ==========================================

corpus, queries, raw_qrels = GenericDataLoader(
    data_folder="datasets/scifact"
).load(split="test")

queries = {str(k): v for k, v in queries.items()}
corpus = {str(k): v for k, v in corpus.items()}

qrels = {
    str(qid): {
        str(doc_id): float(rel)
        for doc_id, rel in docs.items()
    }
    for qid, docs in raw_qrels.items()
}

methods = {
    "BM25": load_json("results/bm25_results.json"),
    "Dense": load_json("results/dense_results.json"),
    "Equal RRF": load_json("results/rrf_results.json"),
    "Adaptive IDF-RRF": load_json(
        "results/final_evaluation/adaptive_rankings.json"
    ),
    "Fixed 0.75": load_json(
        "results/weighted_rrf/rankings_alpha_0.75.json"
    )
}

weights = pd.read_csv(
    "results/final_evaluation/query_weights.csv",
    dtype={"query_id": str}
)
alpha_lookup = dict(zip(
    weights["query_id"],
    weights["adaptive_alpha"]
))

assert all(set(x) == set(queries) for x in methods.values())


# ==========================================
# 3. Evaluation for an individual query
# ==========================================

def dcg(grades):
    return sum(
        (2 ** rel - 1) / math.log2(rank + 2)
        for rank, rel in enumerate(grades)
    )


def metrics(qid, ranking):
    relevant = {
        d: r for d, r in qrels[qid].items()
        if r > 0
    }

    top10 = ranking[:TOP_K]

    recall = (
        sum(d in relevant for d in top10) / len(relevant)
        if relevant else 0.0
    )

    mrr = 0.0
    for rank, doc in enumerate(top10, start=1):
        if doc in relevant:
            mrr = 1.0 / rank
            break

    actual = [relevant.get(d, 0.0) for d in top10]
    ideal = sorted(relevant.values(), reverse=True)[:TOP_K]
    ideal_dcg = dcg(ideal)

    ndcg = dcg(actual) / ideal_dcg if ideal_dcg else 0.0
    return recall, mrr, ndcg


# ==========================================
# 4. Find strongest improvements / regressions
# ==========================================

rows = []

for qid, query in queries.items():
    eq = metrics(qid, methods["Equal RRF"][qid])
    ad = metrics(qid, methods["Adaptive IDF-RRF"][qid])

    rows.append({
        "query_id": qid,
        "query": query,
        "adaptive_alpha": alpha_lookup[qid],
        "n_relevant": sum(
            rel > 0 for rel in qrels[qid].values()
        ),
        "recall_change": ad[0] - eq[0],
        "mrr_change": ad[1] - eq[1],
        "ndcg_change": ad[2] - eq[2]
    })

changes = pd.DataFrame(rows)

positive = changes[
    changes["ndcg_change"] > 1e-10
].nlargest(TOP_CASES, "ndcg_change")

negative = changes[
    changes["ndcg_change"] < -1e-10
].nsmallest(TOP_CASES, "ndcg_change")

selected = pd.concat([
    positive.assign(case_type="Improvement"),
    negative.assign(case_type="Regression")
], ignore_index=True)

selected.to_csv(
    f"{OUT_DIR}/selected_cases.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 5. Inspect rankings of relevant documents
# ==========================================

detail_rows = []
case_report = []

for _, case in selected.iterrows():
    qid = case["query_id"]
    relevant_docs = {
        d: rel for d, rel in qrels[qid].items()
        if rel > 0
    }

    report_lines = [
        "=" * 70,
        f"CASE: {case['case_type']}",
        f"Query ID: {qid}",
        f"Query: {case['query']}",
        f"Adaptive BM25 weight: {case['adaptive_alpha']:.4f}",
        f"Recall change: {case['recall_change']:+.5f}",
        f"MRR change: {case['mrr_change']:+.5f}",
        f"nDCG change: {case['ndcg_change']:+.5f}",
        f"Relevant documents: {len(relevant_docs)}"
    ]

    for doc_id, rel in relevant_docs.items():
        ranks = {}

        for method, rankings in methods.items():
            # None means the document is outside saved top 100
            try:
                ranks[method] = (
                    rankings[qid].index(doc_id) + 1
                )
            except ValueError:
                ranks[method] = None

        title = corpus.get(doc_id, {}).get(
            "title", "Title unavailable"
        )

        detail_rows.append({
            "case_type": case["case_type"],
            "query_id": qid,
            "query": case["query"],
            "adaptive_alpha": case["adaptive_alpha"],
            "doc_id": doc_id,
            "document_title": title,
            "relevance": rel,
            "BM25_rank": ranks["BM25"],
            "Dense_rank": ranks["Dense"],
            "Equal_rank": ranks["Equal RRF"],
            "Adaptive_rank": ranks["Adaptive IDF-RRF"],
            "Fixed075_rank": ranks["Fixed 0.75"]
        })

        report_lines.extend([
            "-" * 55,
            f"Relevant document ID: {doc_id}",
            f"Title: {title}",
            f"BM25 rank: {ranks['BM25']}",
            f"Dense rank: {ranks['Dense']}",
            f"Equal RRF rank: {ranks['Equal RRF']}",
            f"Adaptive rank: {ranks['Adaptive IDF-RRF']}",
            f"Fixed 0.75 rank: {ranks['Fixed 0.75']}"
        ])

    case_report.extend(report_lines)
    case_report.append("")


# ==========================================
# 6. Save full and compact output
# ==========================================

pd.DataFrame(detail_rows).to_csv(
    f"{OUT_DIR}/relevant_document_ranks.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    f"{OUT_DIR}/case_report.txt", "w", encoding="utf-8"
) as f:
    f.write("\n".join(case_report))

print("\n========== CASE STUDY SUMMARY ==========")

for _, case in selected.iterrows():
    print(
        f"{case['case_type']:12s} "
        f"ID={case['query_id']:>5s} "
        f"alpha={case['adaptive_alpha']:.3f} "
        f"nDCG_change={case['ndcg_change']:+.5f}"
    )

print("\nSelected cases:", len(selected))
print("Relevant document records:", len(detail_rows))
print("Saved to:", OUT_DIR)
print("Detailed case study completed.")
