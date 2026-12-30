"""Word tokenizers for Sanskrit and English.

scikit-learn's default pattern splits Devanagari words at every vowel sign,
because Python's ``\\w`` does not match combining marks. These do not.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[\u0900-\u0963\u0970-\u097F]+|[^\W\d_]+(?:['’\u0300-\u036f-]*[^\W\d_\u0900-\u097F]+)*")

# Particles and pronouns that carry little topical meaning.
SANSKRIT_STOPWORDS = frozenset(
    "च वा हि तु एव न अपि इति इव स्म वै ह चेत् यदि तथा यथा यदा तदा यत्र तत्र अत्र "
    "सः सा तत् ते तान् तेन तस्य तस्मात् तस्मिन् यः या यत् ये येन यस्य यस्मात् "
    "अयम् अयं इयम् इदम् इदं एतत् एषः एषा अहम् अहं मम मे मां माम् मया त्वम् त्वं तव त्वा "
    "किम् किं कः का अथ खलु नु उ आह उवाच अस्ति भवति".split()
)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN.findall(text)]


def content_tokens(text: str) -> list[str]:
    """Tokens without English or Sanskrit stop words and without one-letter tokens."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return [t for t in tokenize(text) if len(t) > 1 and t not in ENGLISH_STOP_WORDS and t not in SANSKRIT_STOPWORDS]
