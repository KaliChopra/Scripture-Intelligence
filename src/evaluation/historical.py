"""Results quoted from the original project description.

They were reported by the project's author on the real Bhagavad Gita dataset.
This repository has NOT reproduced them and never mixes them with its own scores.
"""

SOURCE = "Reported in the original project description; not reproduced by this repository."
# experiment, metric, reported value, scope
HISTORICAL_RESULTS: list[tuple[str, str, str, str]] = [
    ("KMeans + TF-IDF", "Silhouette", "0.01", "Chapters 2-3, 8 clusters"),
    ("KMeans + Word2Vec", "Silhouette", "0.05", "Chapters 2-3, 5 clusters"),
    ("KMeans + BERT", "Silhouette", "0.16", "Chapters 2-3"),
    ("Agglomerative + BERT", "V-measure", "0.28", "Chapters 2-3, 12 clusters merged to 5"),
    ("HDBSCAN + BERT", "V-measure", "0.48", "Chapters 2-3"),
    ("Initial chronological-semantic metric", "V-measure", "0.56", "Chapters 2-3"),
    ("Improved chronological-semantic metric", "V-measure", "0.64", "Chapters 2-3"),
    ("GPT-4 prompt-based clustering", "V-measure", "0.50", "Chapters 2-3"),
    ("Full Gita clustering", "Silhouette", "about 0.60", "All chapters, roughly 18 clusters"),
]


def historical_table():
    import pandas as pd

    return pd.DataFrame(HISTORICAL_RESULTS, columns=["experiment", "metric", "reported_result", "scope"])
