"""Representative terms from BERTopic for clusters that already exist.

BERTopic normally finds its own topics. Here its reduction and clustering steps
are switched off ("manual topic modelling") so that its topics are our clusters.
"""

from __future__ import annotations

import logging

import numpy as np

from src.sanskrit.tokenizer import content_tokens

logger = logging.getLogger(__name__)


def bertopic_terms(texts: list[str], vectors: np.ndarray, labels: np.ndarray, top_n: int = 8) -> dict[int, list[str]] | None:
    """{cluster: terms}, or None if BERTopic is not installed or fails."""
    try:
        from bertopic import BERTopic
        from bertopic.cluster import BaseCluster
        from bertopic.dimensionality import BaseDimensionalityReduction
        from bertopic.vectorizers import ClassTfidfTransformer
        from sklearn.feature_extraction.text import CountVectorizer
    except ImportError:
        logger.warning("BERTopic is not installed; using cluster TF-IDF terms alone.")
        return None
    labels = np.asarray(labels)
    try:
        model = BERTopic(
            language="multilingual",  # "english" would strip hyphens, diacritics and Devanagari
            embedding_model=None,
            umap_model=BaseDimensionalityReduction(),
            hdbscan_model=BaseCluster(),
            vectorizer_model=CountVectorizer(tokenizer=content_tokens, token_pattern=None, lowercase=False),
            ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
            top_n_words=top_n,
            verbose=False,
        )
        topics, _ = model.fit_transform(list(texts), embeddings=np.asarray(vectors), y=labels)
    except (ValueError, IndexError, TypeError, AttributeError) as error:
        logger.warning("BERTopic failed (%s); using cluster TF-IDF terms alone.", error)
        return None
    # BERTopic may renumber topics by size, so map them back through the verses.
    result = {}
    for cluster in sorted(set(labels.tolist()) - {-1}):
        topic = topics[int(np.flatnonzero(labels == cluster)[0])]
        result[cluster] = [term for term, _ in (model.get_topic(topic) or []) if term][:top_n]
    return result
