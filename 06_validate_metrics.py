
import json

from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval


# 1. Load qrels
_, queries, qrels = GenericDataLoader(
    data_folder="datasets/scifact"
).load(split="test")

qrels = {
    str(qid): {
        str(doc_id): int(rel)
        for doc_id, rel in docs.items()
    }
    for qid, docs in qrels.items()
}


# 2. Load retrieval results
systems = {
    "BM25": "results/bm25_results.json",
    "Dense": "results/dense_results.json",
    "Hybrid (RRF)": "results/rrf_results.json"
}


# 3. Evaluate using official BEIR metrics
print("\n========== BEIR Official Evaluation ==========")

for name, path in systems.items():

    with open(path, "r", encoding="utf-8") as f:
        rankings = json.load(f)

    # Convert ranked document lists into BEIR run format
    run = {}

    for qid, doc_ids in rankings.items():

        run[qid] = {
            doc_id: 1.0 / rank
            for rank, doc_id in enumerate(doc_ids, start=1)
        }

    # Official nDCG and Recall
    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(
        qrels, run, [10]
    )

    # Official MRR
    mrr = EvaluateRetrieval.evaluate_custom(
        qrels, run, [10], metric="mrr"
    )

    print(f"\n{name}")

    print("Recall@10:", recall["Recall@10"])
    print("MRR@10:", mrr["MRR@10"])
    print("nDCG@10:", ndcg["NDCG@10"])


print("\nOfficial evaluation completed!")
