import sys

import pytest

from src.data_processing.preprocessing import clean_english, normalize_sanskrit, sanskrit_for_nlp
from src.sanskrit.sandhi_vicheda import FallbackSplitter, SandhiSegmenter, build_segmenter
from src.sanskrit.tokenizer import content_tokens, tokenize
from src.sanskrit.transliteration import to_iast


def test_sanskrit_normalisation_keeps_letters_and_lines():
    assert normalize_sanskrit("रामः   गच्छति ||\u200b\r\nपुनः ।। १ ।।") == "रामः गच्छति ॥\nपुनः ॥ १ ॥"
    assert normalize_sanskrit("क्\u200dष") == "क्\u200dष"  # joiners affect display, so they stay


def test_sanskrit_nlp_form_drops_marks_only():
    assert sanskrit_for_nlp("रामः गच्छति ।\nसोऽपि ॥ २-४७ ॥ (abc)") == "रामः गच्छति सोऽपि"
    assert sanskrit_for_nlp("अ॒ग्निम्") == "अग्निम्"  # Vedic accent


def test_english_cleaning_keeps_diacritics():
    assert clean_english("2.47 <b>K\u1e5b\u1e63\u1e47a</b> &amp; dharma\u2019s  path .") == "Kṛṣṇa & dharma's path."


def test_devanagari_words_are_not_split_at_vowel_signs():
    assert tokenize("निर्भयः बालकः गच्छति") == ["निर्भयः", "बालकः", "गच्छति"]
    assert content_tokens("the self-control of kṛṣṇa च") == ["self-control", "kṛṣṇa"]


def test_transliteration():
    assert to_iast("शान्तिः ज्ञानं ॥") == "śāntiḥ jñānaṃ ||"


def test_fallback_splits_only_at_avagraha():
    assert SandhiSegmenter(FallbackSplitter())(["सोऽपि नैव"]) == ["सो अपि नैव"]


def test_lookup_file(config, tmp_path):
    table = tmp_path / "splits.txt"
    table.write_text("नैव\t=>\tन+एव\nbroken line\n", encoding="utf-8")
    segment = build_segmenter(config.with_overrides({"sandhi.provider": "lookup", "sandhi.lookup_file": str(table)}))
    assert segment(["नैव गच्छति"]) == ["न एव गच्छति"] and segment.provider_used == "lookup"


def test_command_adapter_and_its_failure(config, tmp_path):
    script = tmp_path / "split.py"
    script.write_text("import json,sys\nw=json.load(sys.stdin)\nprint(json.dumps({x:['a','b'] for x in w if len(x)>4}))", encoding="utf-8")
    segment = build_segmenter(config.with_overrides({"sandhi.provider": "command", "sandhi.command": [sys.executable, str(script)]}))
    assert segment(["गच्छति न"]) == ["a b न"]
    broken = build_segmenter(
        config.with_overrides({"sandhi.provider": "command", "sandhi.command": [sys.executable, "-c", "raise SystemExit(1)"]})
    )
    assert broken(["सोऽपि"]) == ["सो अपि"] and broken.provider_used == "fallback"


@pytest.mark.parametrize("provider", ["lookup", "command", "http"])
def test_unconfigured_provider_falls_back(config, provider):
    assert build_segmenter(config.with_overrides({"sandhi.provider": provider})).provider_used == "fallback"


def test_segmented_text_is_stored_apart(verses):
    assert {"sanskrit_shloka", "sanskrit_segmented"} <= set(verses.columns)
    assert verses["sanskrit_shloka"].str.contains("।").all() and not verses["sanskrit_segmented"].str.contains("।").any()
