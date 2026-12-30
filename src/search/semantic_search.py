"""Search verses by concept, in English (or any language the model knows)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.embeddings.embedding_generator import EmbeddingGenerator, EmbeddingResult
from src.utils.config import Config

RESULT_FIELDS = [
    "verse_id",
    "scripture_name",
    "chapter_number",
    "verse_label",
    "sanskrit_shloka",
    "transliteration",
    "english_translation",
    "translation_author",
    "verse_meaning",
    "commentary",
    "theme",
    "subtheme",
]


@dataclass
class SearchResponse:
    """``results`` is ranked, best first. ``expanded_with`` lists the related terms used."""

    query: str
    results: pd.DataFrame
    expanded_with: list[str]
    embedding_label: str


class SemanticSearch:
    """Ranks verses by cosine similarity between the query and verse embeddings.

    A query that names a known concept (configs/concepts.yaml) is also searched by
    its related terms, slightly down-weighted; each verse keeps its best score.
    """

    def __init__(self, df: pd.DataFrame, embeddings: EmbeddingResult, config: Config, concepts: dict[str, list[str]] | None = None):
        if embeddings.verse_ids != df["verse_id"].tolist():
            raise ValueError("Embeddings and dataset list different verses")
        self.df, self.embeddings, self.config = df.reset_index(drop=True), embeddings, config
        if concepts is None:
            path = config.root / "configs" / "concepts.yaml"
            concepts = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.concepts = concepts or {}

    @classmethod
    def from_dataset(cls, df: pd.DataFrame, config: Config, generator: EmbeddingGenerator, model: str | None = None) -> SemanticSearch:
        return cls(df, generator.generate(df, model or "contextual"), config)

    def related_terms(self, query: str) -> list[str]:
        words = " ".join(re.findall(r"[\w-]+", query.lower()))
        related: list[str] = []
        for terms in self.concepts.values():
            if any(re.search(rf"(?<![\w-]){re.escape(t.lower())}(?![\w-])", words) for t in terms):
                related += [t for t in terms if t.lower() != words and t not in related]
        return related

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        scriptures: Sequence[str] | None = None,
        chapters: Sequence[int] | None = None,
        expand: bool | None = None,
    ) -> SearchResponse:
        query = " ".join((query or "").split())
        if not query:
            raise ValueError("Type a word or phrase to search for.")
        top_k = int(self.config.get("search.top_k", 10) if top_k is None else top_k)
        floor = float(self.config.get("search.min_similarity", 0.0) if min_similarity is None else min_similarity)
        expand = self.config.get("search.expand_concepts", True) if expand is None else expand
        related = self.related_terms(query) if expand else []
        similarity = self.embeddings.encode_queries([query, *related]) @ self.embeddings.vectors.T
        weights = np.array([1.0] + [float(self.config.get("search.expansion_weight", 0.9))] * len(related))
        weighted = similarity * weights[:, None]
        scores = weighted.max(axis=0)
        best_term = weighted.argmax(axis=0)

        keep = scores >= floor
        if scriptures:
            keep &= self.df["scripture_name"].isin(scriptures).to_numpy()
        if chapters:
            keep &= self.df["chapter_number"].isin([int(c) for c in chapters]).to_numpy()
        order = [i for i in np.argsort(-scores, kind="stable") if keep[i]][:top_k]
        columns = [c for c in RESULT_FIELDS if c in self.df.columns]
        results = self.df.iloc[order][columns].reset_index(drop=True)
        terms = [query, *related]
        results.insert(0, "rank", range(1, len(order) + 1))
        results.insert(1, "score", [round(float(scores[i]), 4) for i in order])
        results.insert(2, "matched_on", [terms[best_term[i]] for i in order])
        return SearchResponse(query, results, related, self.embeddings.label)


def format_result(row: dict[str, Any]) -> str:
    """Plain-text rendering for the command line."""
    lines = [
        f"{row['rank']}. {row['scripture_name']} {row['chapter_number']}.{row['verse_label']}   score {row['score']:.3f}, matched on '{row['matched_on']}'",
        row["sanskrit_shloka"],
    ]
    for label, key in (
        ("Translation", "english_translation"),
        ("Meaning", "verse_meaning"),
        ("Commentary", "commentary"),
        ("Theme", "theme"),
        ("Subtheme", "subtheme"),
    ):
        if row.get(key):
            lines.append(f"{label}: {row[key]}")
    return "\n".join(lines)
