"""Generate, cache and reload verse embeddings."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.embeddings.backends import BACKENDS, EmbeddingBackend, ModelUnavailableError
from src.utils.config import Config
from src.utils.runtime import set_seed, write_json

logger = logging.getLogger(__name__)
TEXT_SOURCES = ("english", "sanskrit", "combined")


@dataclass
class EmbeddingResult:
    """Vectors in the same order as ``verse_ids``."""

    vectors: np.ndarray
    verse_ids: list[str]
    requested: str
    backend: EmbeddingBackend
    text_source: str
    folder: Path
    from_cache: bool = False
    fallback_reason: str | None = None
    corpus: list[str] = field(default_factory=list, repr=False)
    _ready: bool = False

    @property
    def is_fallback(self) -> bool:
        return self.fallback_reason is not None

    @property
    def label(self) -> str:
        """Name for charts and tables. Never calls a substitute by the requested name."""
        if self.is_fallback:
            return f"{self.backend.display_name} (substitute for {BACKENDS[self.requested].display_name})"
        return self.backend.display_name

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        if self.backend.needs_fit and not self._ready:
            self.backend.fit(self.corpus)
        self._ready = True
        return self.backend.encode_query(queries)


class EmbeddingGenerator:
    def __init__(self, config: Config, cache_dir: Path | None = None):
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir else config.output_dir("embeddings")
        self._unavailable: dict[str, str] = {}
        self._backends: dict[str, EmbeddingBackend] = {}

    def resolve_name(self, name: str) -> str:
        """Turn the generic "contextual" into the configured BERT-family backend."""
        name = self.config.get("embeddings.contextual_backend") if name == "contextual" else name
        if name not in BACKENDS:
            raise ValueError(f"Unknown embedding model '{name}'. Choose from: {', '.join(BACKENDS)}")
        return name

    def _settings(self, name: str) -> dict[str, Any]:
        return self.config.get(f"model_config.models.{name}", {}) or {}

    def backend(self, name: str) -> EmbeddingBackend:
        # Pretrained models are reused; fitted ones hold corpus state, so each result gets its own.
        if BACKENDS[name].needs_fit:
            return BACKENDS[name](self._settings(name), self.config.seed)
        if name not in self._backends:
            device = self.config.get("model_config.device", "auto")
            self._backends[name] = BACKENDS[name](self._settings(name), self.config.seed, device)
        return self._backends[name]

    def _texts(self, df: pd.DataFrame, source: str) -> list[str]:
        if source not in TEXT_SOURCES:
            raise ValueError(f"text_source must be one of {TEXT_SOURCES}, not '{source}'")
        texts = df[f"text_{source}"].fillna("").astype(str)
        blank = texts.str.strip() == ""
        if blank.any():
            other = "text_sanskrit" if source == "english" else "text_english"
            logger.warning("%d verse(s) have no %s text; using %s for them.", blank.sum(), source, other)
            texts = texts.where(~blank, df[other].fillna(""))
        return texts.tolist()

    def _folder(self, name: str, source: str, verse_ids: list[str], texts: list[str]) -> Path:
        ignored = ("batch_size", "enabled", "ollama_url")
        settings = {k: v for k, v in self._settings(name).items() if k not in ignored}
        payload = json.dumps([name, settings, self.config.seed, verse_ids, texts], ensure_ascii=False, sort_keys=True)
        return self.cache_dir / f"{name}_{source}_{hashlib.sha256(payload.encode()).hexdigest()[:12]}"

    def generate(self, df: pd.DataFrame, model: str | None = None, text_source: str | None = None, force: bool = False) -> EmbeddingResult:
        """Embed each verse in ``df`` (one row per verse, already preprocessed)."""
        requested = self.resolve_name(model or "contextual")
        source = text_source or self.config.get("embeddings.text_source", "english")
        texts, verse_ids = self._texts(df, source), df["verse_id"].tolist()
        if len(set(verse_ids)) != len(verse_ids):
            raise ValueError("Embeddings need one row per verse; verse_id has duplicates.")
        name, reason = requested, self._unavailable.get(requested)
        if reason is None:
            try:
                return self._run(requested, requested, source, verse_ids, texts, force, None)
            except ModelUnavailableError as error:
                reason = str(error)
                if self.config.get("embeddings.on_model_unavailable") != "fallback":
                    raise
                self._unavailable[requested] = reason
                logger.warning("'%s' is unavailable (%s). Using LSA instead; results are labelled as such.", requested, reason)
        name = "lsa"
        return self._run(name, requested, source, verse_ids, texts, force, reason)

    def _run(
        self, name: str, requested: str, source: str, verse_ids: list[str], texts: list[str], force: bool, reason: str | None
    ) -> EmbeddingResult:
        folder, backend = self._folder(name, source, verse_ids, texts), self.backend(name)
        common = dict(
            verse_ids=verse_ids,
            requested=requested,
            backend=backend,
            text_source=source,
            folder=folder,
            fallback_reason=reason,
            corpus=texts,
        )
        vector_file = folder / "embeddings.npy"
        if not force and self.config.get("embeddings.use_cache", True) and vector_file.exists():
            vectors = np.load(vector_file, allow_pickle=False)
            if len(vectors) == len(verse_ids):
                logger.info("Embeddings %s: loaded from cache", folder.name)
                return EmbeddingResult(vectors=vectors, from_cache=True, **common)
        set_seed(self.config.seed)
        backend.fit(texts)
        vectors = backend.encode(texts)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(vector_file, vectors)
        pd.DataFrame({"row": range(len(verse_ids)), "verse_id": verse_ids}).to_csv(folder / "mapping.csv", index=False)
        write_json(
            folder / "meta.json",
            {
                "backend": name,
                "requested": requested,
                "fallback_reason": reason,
                "text_source": source,
                "shape": vectors.shape,
                "settings": self._settings(name),
                "seed": self.config.seed,
            },
        )
        logger.info("Embeddings %s: %d verses x %d dimensions", folder.name, *vectors.shape)
        return EmbeddingResult(vectors=vectors, _ready=True, **common)


def load_embeddings(folder: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read a cached folder back as (vectors, verse_ids)."""
    folder = Path(folder)
    mapping = pd.read_csv(folder / "mapping.csv", dtype={"verse_id": str})
    return np.load(folder / "embeddings.npy", allow_pickle=False), mapping["verse_id"].tolist()
