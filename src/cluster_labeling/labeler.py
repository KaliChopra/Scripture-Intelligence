"""Combine the three label signals and manage human review.

A label always starts as a suggestion. The review workbook has a ``final_label``
column; whatever a reviewer types there replaces the suggestion everywhere.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.cluster_labeling.bertopic_labeler import bertopic_terms
from src.cluster_labeling.cluster_tfidf import cluster_tfidf, top_terms
from src.cluster_labeling.llm_labeler import LLMLabeler
from src.clustering.hierarchical_clustering import ThemeHierarchy, representative_indices
from src.data_processing.workbook_builder import write_table_workbook
from src.utils.config import Config

logger = logging.getLogger(__name__)
REVIEW_COLUMNS = ("final_label", "reviewer", "review_notes")
REVIEW_FILE = "theme_labels_review.xlsx"


def _signature(verse_ids: list[str]) -> str:
    """Identifies a cluster by its members, so a review never moves to a different cluster."""
    return hashlib.sha256("|".join(sorted(verse_ids)).encode()).hexdigest()[:10]


def _merge_terms(*lists: list[str]) -> list[str]:
    """Interleave ranked lists and drop repeats and simple inflections (work, works)."""
    merged: list[str] = []
    for rank in range(max((len(x) for x in lists), default=0)):
        for terms in lists:
            if rank < len(terms):
                term = terms[rank]
                stem = term[: max(4, len(term) - 3)]
                if not any(m.startswith(stem) or term.startswith(m[: max(4, len(m) - 3)]) for m in merged):
                    merged.append(term)
    return merged


def suggest_labels(
    df: pd.DataFrame, hierarchy: ThemeHierarchy, vectors: np.ndarray, config: Config, llm: LLMLabeler | None = None
) -> pd.DataFrame:
    """One row per theme (``subtheme_id`` = -1) and per subtheme."""
    top_n = config.get("labeling.top_terms", 8)
    english, sanskrit = df["text_english"].tolist(), df["sanskrit_segmented"].tolist()
    pairs = list(zip(hierarchy.themes.tolist(), hierarchy.subthemes.tolist()))
    codes = {pair: i for i, pair in enumerate(sorted(set(pairs)))}
    levels = [
        ("theme", hierarchy.themes, {int(t): (int(t), -1) for t in np.unique(hierarchy.themes)}),
        ("subtheme", np.array([codes[p] for p in pairs]), {i: pair for pair, i in codes.items()}),
    ]
    rows = []
    for level, labels, keys in levels:
        english_terms = cluster_tfidf(english, labels, top_n)
        sanskrit_terms = cluster_tfidf(sanskrit, labels, top_n)
        topics = bertopic_terms(english, vectors, labels, top_n) if config.get("labeling.use_bertopic", True) else None
        for cluster, (theme, subtheme) in keys.items():
            members = np.flatnonzero(labels == cluster)
            central = representative_indices(hierarchy.distances, members, config.get("labeling.representative_verses", 3))
            topic_words = (topics or {}).get(cluster, [])
            terms = _merge_terms(topic_words, top_terms(english_terms, cluster, top_n))
            sanskrit_words = top_terms(sanskrit_terms, cluster, 5)
            advice = llm.suggest(level, terms[:top_n], sanskrit_words, [english[i] or sanskrit[i] for i in central]) if llm else None
            by_terms = ", ".join(terms[:3]).capitalize() or ", ".join(sanskrit_words[:3]) or f"Unnamed {level}"
            ids = df["verse_id"].iloc[members].tolist()
            rows.append(
                {
                    "level": level,
                    "theme_id": theme,
                    "subtheme_id": subtheme,
                    "verses": len(members),
                    "suggested_label": advice.name if advice else by_terms,
                    "final_label": "",
                    "reviewer": "",
                    "review_notes": "",
                    "description": advice.description if advice else "",
                    "label_source": " + ".join(
                        filter(None, ["LLM" if advice else "", "BERTopic" if topic_words else "", "cluster TF-IDF"])
                    ),
                    "bertopic_terms": ", ".join(topic_words),
                    "english_terms": ", ".join(top_terms(english_terms, cluster, top_n)),
                    "sanskrit_terms": ", ".join(sanskrit_words),
                    "representative_verses": ", ".join(df["verse_id"].iloc[central]),
                    "signature": _signature(ids),
                }
            )
    # An identical name for two themes would merge them in a book, so number repeats.
    table = pd.DataFrame(rows)
    repeats = table.groupby(["level", table["theme_id"].where(table["level"] == "subtheme", -1), "suggested_label"]).cumcount()
    table["suggested_label"] = [f"{name} ({n + 1})" if n else name for name, n in zip(table["suggested_label"], repeats)]
    return table.sort_values(["theme_id", "subtheme_id"]).reset_index(drop=True)


def merge_review(labels: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Bring reviewer entries from an earlier workbook onto clusters with the same members."""
    labels = labels.copy()
    if not path.exists():
        return labels
    old = pd.read_excel(path, dtype=str).fillna("")
    if not {"signature", "level", *REVIEW_COLUMNS} <= set(old.columns):
        logger.warning("%s is not a label review workbook; ignoring it.", path)
        return labels
    entered = old[(old[list(REVIEW_COLUMNS)] != "").any(axis=1)]
    saved = {(r["level"], r["signature"]): r for r in entered.to_dict("records")}
    used = 0
    for index, row in labels.iterrows():
        review = saved.get((row["level"], row["signature"]))
        if review:
            used += 1
            for column in REVIEW_COLUMNS:
                labels.at[index, column] = review[column]
    if used < len(saved):
        logger.warning("%d reviewed label(s) belong to clusters that no longer exist; see the backup of the old file.", len(saved) - used)
        path.replace(path.with_suffix(".previous.xlsx"))
    return labels


def save_labels(labels: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, Path]:
    """Merge any earlier review, then write the review workbook and a CSV."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / REVIEW_FILE
    labels = merge_review(labels, path)
    labels.insert(4, "label", labels["final_label"].where(labels["final_label"].str.strip() != "", labels["suggested_label"]))
    labels.to_csv(folder / "theme_labels.csv", index=False, encoding="utf-8-sig")
    write_table_workbook(path, {"Label_Review": labels.drop(columns="label")}, input_columns=REVIEW_COLUMNS)
    return labels, path


def label_names(labels: pd.DataFrame) -> dict[tuple[int, int | None], str]:
    return {(int(r.theme_id), None if r.subtheme_id < 0 else int(r.subtheme_id)): r.label for r in labels.itertuples()}


def attach_labels(df: pd.DataFrame, assignments: pd.DataFrame, names: dict[tuple[int, int | None], str]) -> pd.DataFrame:
    """Add theme_id, subtheme_id, theme, subtheme and cluster_id to the verse table."""
    ids = assignments.set_index("verse_id")[["theme_id", "subtheme_id"]]
    out = df.drop(columns=["theme_id", "subtheme_id", "theme", "subtheme"], errors="ignore").join(ids, on="verse_id")
    out["theme"] = [names.get((int(t), None), "") if pd.notna(t) else "" for t in out["theme_id"]]
    out["subtheme"] = [names.get((int(t), int(s)), "") if pd.notna(t) else "" for t, s in zip(out["theme_id"], out["subtheme_id"])]
    out["cluster_id"] = out["theme_id"]
    return out
