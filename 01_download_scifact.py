from beir import util
from beir.datasets.data_loader import GenericDataLoader

# 1. Dataset name
dataset = "scifact"

# 2. Official download URL
url = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets/scifact.zip"
)

# 3. Download and unzip the dataset
print("Downloading SciFact dataset...")

data_path = util.download_and_unzip(
    url,
    "datasets"
)

print("Dataset downloaded successfully!")

# 4. Load the test split
print("\nLoading dataset...")

corpus, queries, qrels = GenericDataLoader(
    data_folder=data_path
).load(split="test")

# 5. Display dataset statistics
print("\n========== SciFact Dataset ==========")

print("Number of documents:", len(corpus))
print("Number of queries:", len(queries))
print("Number of query relevance records:", len(qrels))

# 6. Display one example query
sample_query_id = next(iter(queries))

print("\n========== Example Query ==========")

print("Query ID:", sample_query_id)
print("Query:", queries[sample_query_id])

# 7. Display relevant documents
relevant_docs = qrels[sample_query_id]

print("\n========== Relevant Documents ==========")

for doc_id, relevance in relevant_docs.items():
    print("Document ID:", doc_id)
    print("Relevance:", relevance)

    if doc_id in corpus:
        print("Title:", corpus[doc_id]["title"])

print("\nDataset inspection completed!")