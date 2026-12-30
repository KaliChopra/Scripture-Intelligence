"""Synthetic records for tests and demonstrations.

NOTHING HERE IS SCRIPTURE. The Sanskrit lines are simple sentences assembled
from word lists for this repository, and the English was written alongside them.
Every record names its source as SYNTHETIC. Scores on this data only show that
the code runs; the themes were built to be separable.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_processing.schema import COLUMN_NAMES
from src.sanskrit.transliteration import to_iast

TEXT_A = "SYNTHETIC Test Text A (not scripture)"
TEXT_B = "SYNTHETIC Test Text B (not scripture)"
AUTHOR = "Synthetic generator"
NOTE = "Synthetic test record. Not scripture, not a translation of any real verse."

# theme: subthemes, Sanskrit openings and endings (joined to make lines), English lines, meanings
THEMES: dict[str, dict[str, list[str]]] = {
    "Fearlessness": {
        "subthemes": ["Courage", "Overcoming anxiety"],
        "openings": ["निर्भयः बालकः वने गच्छति", "धीरस्य मनसि भयं नास्ति", "अभयं वीरस्य भूषणम्", "भीतः जनः साहसं शिक्षते"],
        "endings": ["साहसं तस्य मित्रम्", "भयं दूरे तिष्ठति", "धैर्येण भयं नश्यति"],
        "english": [
            "The fearless child walks through the dark forest with courage.",
            "A brave mind leaves no room for fear or dread.",
            "Courage is the ornament of one who is not afraid.",
            "The anxious traveller learns bravery one step at a time.",
            "Fear stands far away from a steady and brave heart.",
            "Whoever faces the storm without dread becomes fearless.",
            "Anxiety fades when courage is practised every day.",
            "The brave sailor is not afraid of the deep water.",
            "Dread grows in hiding and shrinks when it is faced bravely.",
            "One lamp of courage is enough for a night of fear.",
        ],
        "meanings": ["Being unafraid comes from inner courage.", "Bravery removes fear and anxiety."],
    },
    "Discipline": {
        "subthemes": ["Daily practice", "Self-control"],
        "openings": ["छात्रः नित्यं अभ्यासं करोति", "संयमः जीवनस्य आधारः", "नियमेन कार्यं सुलभं भवति", "प्रातः उत्थाय सः पठति"],
        "endings": ["अभ्यासेन संयमः वर्धते", "नियमः तस्य मार्गः", "संयमेन बलं लभ्यते"],
        "english": [
            "The student keeps a regular practice every single morning.",
            "Restraint of the senses is the foundation of a disciplined life.",
            "Regular habits make difficult practice easy.",
            "Rising early, she studies with steady self-control.",
            "Self-control grows through patient daily practice.",
            "A disciplined schedule is the road the student follows.",
            "Strength is gained by restraint and regular training.",
            "The musician repeats the same scale with discipline each day.",
            "Moderate food and moderate sleep support steady practice.",
            "Without self-control even a good routine falls apart.",
        ],
        "meanings": ["Steady daily practice builds self-control.", "Discipline is regular restraint and training."],
    },
    "Anger": {
        "subthemes": ["Harm of anger", "Calming anger"],
        "openings": ["क्रोधः मित्राणि नाशयति", "कुपितः नरः मार्गं न पश्यति", "क्रोधस्य फलं दुःखम्", "रोषेण वाणी कठोरा भवति"],
        "endings": ["शान्त्या क्रोधः शाम्यति", "क्रोधं त्यज", "रोषः अग्निः इव दहति"],
        "english": [
            "Anger destroys friendships that took years to build.",
            "The furious man cannot see the road before him.",
            "Sorrow is the fruit that grows from rage.",
            "In wrath the voice turns harsh and cruel.",
            "Rage cools when it is met with calm words.",
            "Put down your anger before you speak.",
            "Wrath burns like fire in the one who holds it.",
            "An angry reply starts a second quarrel.",
            "Hatred and rage cloud every judgement.",
            "He counted slowly until his fury had passed.",
        ],
        "meanings": ["Rage harms the angry person first.", "Anger should be calmed before acting."],
    },
    "Devotion": {
        "subthemes": ["Worship", "Loving surrender"],
        "openings": ["भक्तः प्रेम्णा गीतं गायति", "मन्दिरे दीपः भक्त्या ज्वलति", "भक्तिः हृदयस्य पुष्पम्", "सा श्रद्धया पुष्पाणि अर्पयति"],
        "endings": ["भक्त्या हृदयं पूर्णम्", "श्रद्धा तस्याः धनम्", "प्रेम भक्तेः मूलम्"],
        "english": [
            "The devotee sings the hymn with love.",
            "A lamp of worship burns in the temple with devotion.",
            "Devotion is the flower of a loving heart.",
            "She offers flowers in worship with faith.",
            "A heart full of devotion needs few words of prayer.",
            "Faith is the only treasure the worshipper carries.",
            "Love is the root from which devotion and prayer grow.",
            "The pilgrim bows and surrenders everything with love.",
            "Prayer offered with faith is worship enough.",
            "Every evening the devotees gather to sing hymns.",
        ],
        "meanings": ["Loving worship and faith are devotion.", "Devotion expresses itself in prayer and offering."],
    },
    "Action": {
        "subthemes": ["Duty", "Work without reward"],
        "openings": ["कृषकः क्षेत्रे कर्म करोति", "कर्म कुर्वन् जनः शोभते", "कर्तव्यं प्रथमं कुरु", "श्रमेण कार्याणि सिध्यन्ति"],
        "endings": ["कर्म तस्य धर्मः", "फलं पश्चात् आगच्छति", "कार्यं कुशलेन कृतम्"],
        "english": [
            "The farmer does the work of the field without delay.",
            "A person shines while performing useful action.",
            "Do your duty first and rest afterwards.",
            "Tasks are completed through effort and labour.",
            "Work done skilfully needs no announcement.",
            "The result of labour arrives in its own time.",
            "Duty is performed for the task and not for the reward.",
            "The potter's action continues whether or not anyone is watching.",
            "Idle hands complete no work and earn no result.",
            "She treats each ordinary task as her duty.",
        ],
        "meanings": ["Action and duty should be carried out well.", "Work matters more than the reward for it."],
    },
    "Knowledge": {
        "subthemes": ["Learning", "Discernment"],
        "openings": ["विद्या दीपः इव प्रकाशते", "शिष्यः ज्ञानं गुरोः लभते", "ज्ञानेन अज्ञानं नश्यति", "पण्डितः सत्यं विचारयति"],
        "endings": ["ज्ञानं श्रेष्ठं धनम्", "बुद्धिः तस्य नेत्रम्", "विद्यया विवेकः जायते"],
        "english": [
            "Learning shines like a lamp in a dark room.",
            "The pupil receives knowledge from a patient teacher.",
            "Ignorance is removed by true understanding.",
            "The scholar reflects on truth with discernment.",
            "Wisdom is the finest wealth a person can hold.",
            "Understanding is the eye of the wise teacher.",
            "From learning arises discernment between true and false.",
            "A question asked honestly opens the door of knowledge.",
            "The wise scholar knows the limits of his learning.",
            "Knowledge shared with a pupil is never reduced.",
        ],
        "meanings": ["Knowledge and wisdom remove ignorance.", "Learning leads to discernment."],
    },
    "Detachment": {
        "subthemes": ["Letting go", "Freedom from craving"],
        "openings": ["विरक्तः मुनिः सुखेन वसति", "तृष्णा नदी इव वहति", "लोभं त्यक्त्वा सः तुष्यति", "पक्षी शाखां त्यजति"],
        "endings": ["त्यागेन शान्तिः लभ्यते", "इच्छाः मेघाः इव गच्छन्ति", "वैराग्यं तस्य गृहम्"],
        "english": [
            "The detached hermit lives simply and is content.",
            "Craving flows on like a river that is never full.",
            "Having given up greed, he is satisfied with little.",
            "The bird lets go of the branch without regret.",
            "Peace is found by renouncing what cannot be kept.",
            "Desires pass like clouds before a detached mind.",
            "Renunciation is a house with open doors.",
            "Longing for more possessions makes the rich man poor.",
            "She released her craving for praise and felt light.",
            "Greed asks for another cup before the first is empty.",
        ],
        "meanings": ["Letting go of craving brings peace.", "Detachment is freedom from greed and desire."],
    },
}

# Runs of neighbouring verses on one theme, with each theme returning in another
# chapter: the "scattered but locally continuous" pattern the project is about.
_F, _D, _A, _B, _K, _J, _T = THEMES
LAYOUT_A = [
    [(_F, 4), (_D, 5), (_A, 3), (_J, 4), (_T, 3)],
    [(_K, 5), (_B, 4), (_F, 4), (_T, 5)],
    [(_A, 5), (_J, 4), (_D, 3), (_B, 4), (_K, 3)],
]
LAYOUT_B = [[(theme, 2) for theme in THEMES]]


def synthetic_records() -> pd.DataFrame:
    """70 records: 56 in a three-chapter text, 14 in a second text."""
    used = dict.fromkeys(THEMES, 0)
    rows: list[dict[str, Any]] = []
    for name, layout in ((TEXT_A, LAYOUT_A), (TEXT_B, LAYOUT_B)):
        for chapter, runs in enumerate(layout, start=1):
            verse = 0
            for theme, length in runs:
                parts = THEMES[theme]
                for _ in range(length):
                    n = used[theme]
                    used[theme] += 1
                    verse += 1
                    opening = parts["openings"][n % len(parts["openings"])]
                    ending = parts["endings"][n % len(parts["endings"])]
                    shloka = f"{opening} ।\n{ending} ॥"
                    rows.append(
                        {
                            "scripture_name": name,
                            "chapter_number": chapter,
                            "verse_number": verse,
                            "sanskrit_shloka": shloka,
                            "transliteration": to_iast(shloka),
                            "english_translation": parts["english"][n],
                            "translation_author": AUTHOR,
                            "verse_meaning": parts["meanings"][n % 2],
                            "commentary": NOTE,
                            "manual_theme": theme,
                            "manual_subtheme": parts["subthemes"][n % 2],
                        }
                    )
    return pd.DataFrame(rows, columns=COLUMN_NAMES)
