"""Devanagari to IAST, used to fill the transliteration of the synthetic sample."""

from __future__ import annotations

_VOWELS = dict(zip("अआइईउऊऋॠऌएऐओऔ", "a ā i ī u ū ṛ ṝ ḷ e ai o au".split()))
_SIGNS = dict(zip("ािीुूृॄॢेैोौ", "ā i ī u ū ṛ ṝ ḷ e ai o au".split()))
_CONSONANTS = dict(
    zip(
        "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
        "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l v ś ṣ s h ḻ".split(),
    )
)
_OTHER = {"ं": "ṃ", "ः": "ḥ", "ँ": "m̐", "ऽ": "'", "।": "|", "॥": "||", "ॐ": "oṃ"}
_OTHER.update({chr(0x0966 + i): str(i) for i in range(10)})


def to_iast(text: str) -> str:
    out: list[str] = []
    pending = False  # a consonant still waiting for its inherent "a"
    for char in text:
        if char in _CONSONANTS:
            out.append(("a" if pending else "") + _CONSONANTS[char])
            pending = True
        elif char in _SIGNS:
            out.append(_SIGNS[char])
            pending = False
        elif char == "्":
            pending = False
        else:
            out.append(("a" if pending else "") + (_VOWELS.get(char) or _OTHER.get(char, char)))
            pending = False
    return "".join(out) + ("a" if pending else "")
