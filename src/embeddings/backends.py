"""Embedding backends with one interface: ``fit`` (if needed), ``encode``, ``encode_query``."""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sklearn.preprocessing import normalize

from src.sanskrit.tokenizer import content_tokens


class ModelUnavailableError(RuntimeError):
    """A pretrained model or optional package could not be loaded."""


class EmbeddingBackend(ABC):
    """Rows returned by ``encode`` are L2-normalised, so dot product = cosine."""

    name = "base"
    display_name = "Base"
    needs_fit = False

    def __init__(self, settings: dict[str, Any], seed: int = 42, device: str = "auto"):
        self.settings, self.seed, self.device = settings, seed, device

    def fit(self, texts: list[str]) -> None:  # noqa: B027 - optional hook
        """Learn from the corpus. Pretrained models need nothing here."""

    @abstractmethod
    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray: ...

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._finish(self._encode(texts, False))

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self._finish(self._encode(texts, True))

    @staticmethod
    def _finish(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("The embedding model returned non-finite values.")
        return normalize(matrix)


class TfidfBackend(EmbeddingBackend):
    name, display_name, needs_fit = "tfidf", "TF-IDF", True

    def _vectorizer(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        return TfidfVectorizer(
            analyzer="word",
            tokenizer=content_tokens,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
            ngram_range=tuple(self.settings.get("ngram_range", (1, 1))),
            min_df=self.settings.get("min_df", 1),
            max_features=self.settings.get("max_features"),
        )

    def fit(self, texts: list[str]) -> None:
        self.vectorizer = self._vectorizer().fit(texts)

    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()


class LsaBackend(EmbeddingBackend):
    """TF-IDF over words and character fragments, reduced by SVD. Needs no download."""

    name, display_name, needs_fit = "lsa", "LSA", True

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline, make_union

        features = make_union(
            TfidfVectorizer(tokenizer=content_tokens, token_pattern=None, lowercase=False, sublinear_tf=True),
            TfidfVectorizer(preprocessor=_joined_tokens, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        )
        matrix = features.fit_transform(texts)
        size = max(1, min(self.settings.get("n_components", 100), min(matrix.shape) - 1))
        self.svd = TruncatedSVD(size, random_state=self.seed).fit(matrix)
        self.pipeline = make_pipeline(features, self.svd)

    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        return self.pipeline.transform(texts)


def _joined_tokens(text: str) -> str:
    return " ".join(content_tokens(text))


def _stable_hash(word: str) -> int:
    # Python randomises str hashes per process, which would change Word2Vec's start.
    return zlib.crc32(word.encode("utf-8"))


class Word2VecBackend(EmbeddingBackend):
    """Word2Vec trained on this corpus; a verse is the IDF-weighted mean of its words."""

    name, display_name, needs_fit = "word2vec", "Word2Vec", True

    def fit(self, texts: list[str]) -> None:
        try:
            from gensim.models import Word2Vec
        except ImportError as error:
            raise ModelUnavailableError("gensim is not installed (pip install gensim)") from error
        sentences = [content_tokens(text) for text in texts]
        s = self.settings
        self.model = Word2Vec(
            sentences,
            vector_size=s.get("vector_size", 100),
            window=s.get("window", 5),
            min_count=s.get("min_count", 1),
            epochs=s.get("epochs", 60),
            sg=s.get("sg", 1),
            seed=self.seed,
            workers=1,
            hashfxn=_stable_hash,
        )
        counts: dict[str, int] = {}
        for sentence in sentences:
            for word in set(sentence):
                counts[word] = counts.get(word, 0) + 1
        self.idf = {word: float(np.log((1 + len(texts)) / (1 + n)) + 1) for word, n in counts.items()}

    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        rows = np.zeros((len(texts), self.model.vector_size), dtype=np.float32)
        for i, text in enumerate(texts):
            words = [w for w in content_tokens(text) if w in self.model.wv]
            if words:
                rows[i] = np.average([self.model.wv[w] for w in words], axis=0, weights=[self.idf[w] for w in words])
        return rows


class SentenceTransformerBackend(EmbeddingBackend):
    name, display_name = "sentence_transformer", "BERT"
    _model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                from src.utils.runtime import resolve_device

                self._model = SentenceTransformer(
                    self.settings["model_name"], revision=self.settings.get("revision"), device=resolve_device(self.device)
                )
            except Exception as error:  # network, missing files, missing package, bad ID
                raise ModelUnavailableError(f"{self.settings['model_name']}: {_short(error)}") from error
        return self._model

    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        prefix = self.settings.get("query_prefix" if is_query else "passage_prefix") or ""
        return self._load().encode(
            [prefix + text for text in texts],
            batch_size=self.settings.get("batch_size", 32),
            convert_to_numpy=True,
            show_progress_bar=False,
        )


class TransformerBackend(EmbeddingBackend):
    """Mean of the last hidden layer over real tokens, for any Hugging Face encoder."""

    name, display_name = "bert", "BERT"
    _model = None

    def _load(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                from src.utils.runtime import resolve_device

                self._device = resolve_device(self.device)
                options = {"revision": self.settings.get("revision") or "main"}
                self._tokenizer = AutoTokenizer.from_pretrained(self.settings["model_name"], **options)
                if self._tokenizer.pad_token is None:  # Llama has none
                    self._tokenizer.pad_token = self._tokenizer.eos_token
                self._tokenizer.padding_side = "right"
                dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
                model = AutoModel.from_pretrained(self.settings["model_name"], dtype=dtype, **options)
                self._model = model.to(self._device).eval()
            except Exception as error:
                raise ModelUnavailableError(f"{self.settings['model_name']}: {_short(error)}") from error
        return self._model

    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        model = self._load()
        import torch

        size, rows = self.settings.get("batch_size", 16), []
        for start in range(0, len(texts), size):
            batch = self._tokenizer(
                texts[start : start + size],
                padding=True,
                truncation=True,
                max_length=self.settings.get("max_length", 256),
                return_tensors="pt",
            ).to(self._device)
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1).float()
            rows.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy())
        return np.vstack(rows)


class LlamaBackend(EmbeddingBackend):
    """Optional. Runs a local Llama through transformers, or asks an Ollama server."""

    name, display_name = "llama", "Llama"

    def __init__(self, settings: dict[str, Any], seed: int = 42, device: str = "auto"):
        super().__init__(settings, seed, device)
        self._local = TransformerBackend(settings, seed, device)

    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        if not self.settings.get("enabled"):
            raise ModelUnavailableError("Llama embeddings are off. Set models.llama.enabled: true in model_config.yaml.")
        if self.settings.get("provider") != "ollama":
            return self._local._encode(texts, is_query)
        import requests

        try:
            url = self.settings["ollama_url"].rstrip("/") + "/api/embed"
            reply = requests.post(url, json={"model": self.settings["model_name"], "input": texts}, timeout=600)
            reply.raise_for_status()
            return np.asarray(reply.json()["embeddings"], dtype=np.float32)
        except (requests.RequestException, KeyError, ValueError) as error:
            raise ModelUnavailableError(f"Ollama: {_short(error)}") from error


def _short(error: Exception) -> str:
    return " ".join(str(error).split())[:220] or type(error).__name__


BACKENDS: dict[str, type[EmbeddingBackend]] = {
    cls.name: cls for cls in (TfidfBackend, LsaBackend, Word2VecBackend, SentenceTransformerBackend, TransformerBackend, LlamaBackend)
}
