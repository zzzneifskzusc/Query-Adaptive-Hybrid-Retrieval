from beir.datasets.data_loader import GenericDataLoader

DATASET_PATH = "datasets/scifact"

print("Loading SciFact training split...")

train_corpus, train_queries, train_qrels = GenericDataLoader(
    data_folder=DATASET_PATH
).load(split="train")

print("\nLoading SciFact test split...")

test_corpus, test_queries, test_qrels = GenericDataLoader(
    data_folder=DATASET_PATH
).load(split="test")

train_ids = set(map(str, train_queries.keys()))
test_ids = set(map(str, test_queries.keys()))

train_labeled = set(map(str, train_qrels.keys()))
test_labeled = set(map(str, test_qrels.keys()))

print("\n========== DATA SPLIT CHECK ==========")

print("Training documents:", len(train_corpus))
print("Training queries:", len(train_queries))
print("Training labeled queries:", len(train_labeled))

print("Test documents:", len(test_corpus))
print("Test queries:", len(test_queries))
print("Test labeled queries:", len(test_labeled))

print(
    "Query ID overlap:",
    len(train_ids & test_ids)
)

print(
    "Labeled query ID overlap:",
    len(train_labeled & test_labeled)
)

print("\n========== EXAMPLE TRAINING QUERY ==========")

if train_queries:
    qid = next(iter(train_queries))
    print("Query ID:", qid)
    print("Query:", train_queries[qid])
    print("Relevant documents:", train_qrels.get(qid, {}))

print("\nData split check completed.")
