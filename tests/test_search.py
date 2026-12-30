import pytest

from src.search.semantic_search import SemanticSearch, format_result


@pytest.fixture
def engine(verses, config, generator):
    return SemanticSearch.from_dataset(verses, config, generator)


@pytest.mark.parametrize(
    "query, theme",
    [("fear", "Fearlessness"), ("anger", "Anger"), ("devotion", "Devotion"), ("karma", "Action"), ("discipline", "Discipline")],
)
def test_concepts_find_their_theme(engine, verses, query, theme):
    ids = engine.search(query, top_k=5).results["verse_id"]
    found = verses.set_index("verse_id").loc[ids, "manual_theme"]
    assert (found == theme).sum() >= 4


def test_fear_finds_verses_without_the_word(engine):
    results = engine.search("fear", top_k=10).results
    text = results["english_translation"] + " " + results["verse_meaning"]
    assert (~text.str.lower().str.contains(r"\bfear\b")).any()


def test_ranking_threshold_and_filters(engine, verses):
    results = engine.search("courage", top_k=70, min_similarity=0.1).results
    assert results["score"].is_monotonic_decreasing and (results["score"] >= 0.1).all()
    scripture = verses["scripture_name"].iloc[-1]
    only = engine.search("courage", scriptures=[scripture], chapters=[1], min_similarity=0).results
    assert set(only["scripture_name"]) == {scripture}
    assert engine.search("courage", min_similarity=1.01).results.empty
    assert {"sanskrit_shloka", "english_translation", "verse_meaning", "commentary", "chapter_number", "verse_label"} <= set(only.columns)
    assert "matched on" in format_result(only.iloc[0].to_dict())


def test_expansion_matches_whole_words(engine):
    assert "fearless" in engine.related_terms("Fear")
    assert engine.related_terms("network") == []  # contains "work"
    assert engine.search("fear", expand=False).expanded_with == []


def test_empty_query(engine):
    with pytest.raises(ValueError):
        engine.search("  ")


def test_mismatched_embeddings(verses, config, generator):
    with pytest.raises(ValueError):
        SemanticSearch(verses.iloc[::-1], generator.generate(verses, "lsa"), config)
