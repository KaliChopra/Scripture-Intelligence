"""Cluster-level TF-IDF: which words mark one cluster off from the others.

score(t, c) = tf(t, c) / words(c) * log(1 + A / f(t))

A is the average number of words per cluster and f(t) the total count of t.
``share`` is the fraction of all uses of the word that fall in the cluster.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.sanskrit.tokenizer import content_tokens


def cluster_tfidf(texts: list[str], labels: np.ndarray, top_n: int = 8, min_count: int = 1) -> pd.DataFrame:
    """Top terms per cluster: cluster, term, score, count, share, verses. Noise (-1) is skipped."""
    labels = np.asarray(labels)
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same length")
    counts: dict[int, Counter] = {}
    spread: dict[int, Counter] = {}
    for text, label in zip(texts, labels.tolist()):
        if label < 0:
            continue
        tokens = content_tokens(text)
        counts.setdefault(label, Counter()).update(tokens)
        spread.setdefault(label, Counter()).update(set(tokens))
    total = sum(counts.values(), Counter())
    average = sum(total.values()) / max(1, len(counts))
    rows = []
    for label in sorted(counts):
        size = max(1, sum(counts[label].values()))
        scored = [
            (label, term, count / size * float(np.log1p(average / total[term])), count, count / total[term], spread[label][term])
            for term, count in counts[label].items()
            if count >= min_count
        ]
        rows += sorted(scored, key=lambda r: (-r[2], r[1]))[:top_n]
    return pd.DataFrame(rows, columns=["cluster", "term", "score", "count", "share", "verses"])


def top_terms(table: pd.DataFrame, cluster: int, n: int = 5) -> list[str]:
    return table.loc[table["cluster"] == cluster, "term"].head(n).tolist()
