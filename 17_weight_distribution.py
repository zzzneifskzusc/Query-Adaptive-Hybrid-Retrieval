import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results/weight_analysis"
os.makedirs(OUT_DIR, exist_ok=True)

scifact = pd.read_csv(
    "results/final_evaluation/query_weights.csv"
)

nfcorpus = pd.read_csv(
    "results/cross_dataset/nfcorpus_weights.csv"
)

datasets = {
    "SciFact": scifact,
    "NFCorpus": nfcorpus
}

rows = []

for name, df in datasets.items():
    alpha = df["adaptive_alpha"]

    rows.append({
        "Dataset": name,
        "Queries": len(alpha),
        "Mean alpha": alpha.mean(),
        "Std alpha": alpha.std(),
        "Median alpha": alpha.median(),
        "At lower bound": int(
            np.isclose(alpha, 0.15).sum()
        ),
        "At upper bound": int(
            np.isclose(alpha, 0.85).sum()
        ),
        "Boundary proportion": float(
            (
                np.isclose(alpha, 0.15)
                | np.isclose(alpha, 0.85)
            ).mean()
        )
    })

summary = pd.DataFrame(rows)

summary.to_csv(
    f"{OUT_DIR}/weight_distribution_summary.csv",
    index=False
)

print("\n========== WEIGHT DISTRIBUTION ==========")
print(summary.to_string(index=False))

# Plot 1: SciFact
plt.figure(figsize=(7, 4))
plt.hist(
    scifact["adaptive_alpha"],
    bins=np.linspace(0.15, 0.85, 15)
)
plt.xlabel("BM25 fusion weight (alpha)")
plt.ylabel("Number of queries")
plt.title("SciFact: Adaptive Weight Distribution")
plt.tight_layout()
plt.savefig(
    f"{OUT_DIR}/scifact_weight_distribution.png",
    dpi=200
)
plt.close()

# Plot 2: NFCorpus
plt.figure(figsize=(7, 4))
plt.hist(
    nfcorpus["adaptive_alpha"],
    bins=np.linspace(0.15, 0.85, 15)
)
plt.xlabel("BM25 fusion weight (alpha)")
plt.ylabel("Number of queries")
plt.title("NFCorpus: Adaptive Weight Distribution")
plt.tight_layout()
plt.savefig(
    f"{OUT_DIR}/nfcorpus_weight_distribution.png",
    dpi=200
)
plt.close()

print("\nWeight distribution analysis completed.")
print("Saved to:", OUT_DIR)
