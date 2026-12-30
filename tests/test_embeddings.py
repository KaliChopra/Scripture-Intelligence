import numpy as np
import pytest

from src.embeddings.backends import ModelUnavailableError
from src.embeddings.embedding_generator import EmbeddingGenerator, load_embeddings


@pytest.fixture(scope="session")
def tiny_bert(tmp_path_factory):
    """An untrained two-layer BERT on disk: exercises the real loading and pooling code offline."""
    transformers = pytest.importorskip("transformers")
    folder = tmp_path_factory.mktemp("bert")
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        *"abcdefghijklmnopqrstuvwxyz",
        *("##" + c for c in "abcdefghijklmnopqrstuvwxyz"),
    ]
    (folder / "vocab.txt").write_text("\n".join(vocabulary))
    transformers.BertTokenizerFast(str(folder / "vocab.txt")).save_pretrained(folder)
    transformers.set_seed(0)
    settings = transformers.BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    transformers.BertModel(settings).save_pretrained(folder)
    return str(folder)


@pytest.mark.parametrize("model", ["tfidf", "lsa", "word2vec"])
def test_offline_backends(generator, verses, model):
    if model == "word2vec":
        pytest.importorskip("gensim")
    result = generator.generate(verses, model)
    assert result.vectors.shape[0] == len(verses) and not result.is_fallback
    np.testing.assert_allclose(np.linalg.norm(result.vectors, axis=1), 1, atol=1e-5)
    again = generator.generate(verses, model, force=True)
    np.testing.assert_allclose(result.vectors, again.vectors, atol=1e-5)


def test_cache_and_mapping(config, verses):
    first = EmbeddingGenerator(config).generate(verses, "lsa")
    second = EmbeddingGenerator(config).generate(verses, "lsa")
    assert not first.from_cache and second.from_cache
    vectors, ids = load_embeddings(first.folder)
    assert ids == verses["verse_id"].tolist()
    np.testing.assert_array_equal(vectors, second.vectors)
    # A cached result can still encode queries, in the same space.
    query = verses["text_english"].tolist()[:2]
    np.testing.assert_allclose(second.encode_queries(query), first.vectors[:2], atol=1e-4)


def test_changed_text_is_not_served_from_cache(config, verses):
    generator = EmbeddingGenerator(config)
    generator.generate(verses, "lsa")
    edited = verses.copy()
    edited.loc[0, "text_english"] = "something else entirely"
    assert not generator.generate(edited, "lsa").from_cache


@pytest.mark.parametrize("backend", ["bert", "sentence_transformer", "llama"])
def test_transformer_backends_with_local_model(config, verses, tiny_bert, backend):
    if backend == "sentence_transformer":
        pytest.importorskip("sentence_transformers")
    settings = {
        f"model_config.models.{backend}.model_name": tiny_bert,
        "model_config.models.llama.enabled": True,
        "model_config.device": "cpu",
    }
    generator = EmbeddingGenerator(config.with_overrides(settings))
    result = generator.generate(verses.head(12), backend)
    assert result.vectors.shape == (12, 16) and not result.is_fallback
    # Padding must not change a verse's vector.
    alone = result.encode_queries([verses["text_english"].iloc[0]])
    np.testing.assert_allclose(alone[0], result.vectors[0], atol=1e-4)


def test_missing_model_is_labelled_or_raises(config, verses, tmp_path):
    settings = {"model_config.models.bert.model_name": str(tmp_path / "absent")}
    result = EmbeddingGenerator(config.with_overrides(settings)).generate(verses, "bert")
    assert result.is_fallback and result.label == "LSA (substitute for BERT)"
    strict = config.with_overrides({**settings, "embeddings.on_model_unavailable": "error"})
    with pytest.raises(ModelUnavailableError):
        EmbeddingGenerator(strict).generate(verses, "bert")


def test_text_sources(generator, verses):
    assert generator.generate(verses, "tfidf", "sanskrit").folder != generator.generate(verses, "tfidf", "english").folder
    with pytest.raises(ValueError):
        generator.generate(verses, "tfidf", "klingon")
