# Data dictionary

One row per verse **and translator**. If several rows share a verse, analysis uses one: the first author in `data.preferred_translation_authors`, or else the first row.

| Column | Status | Meaning |
|---|---|---|
| `scripture_name` | Required | Name of the text. Common spellings of Bhagavad Gita are unified. |
| `chapter_number` | Required | Whole number, 1 or more. Use 1 for texts without chapters. |
| `verse_number` | Required | Whole number, or a range such as `4-6`. |
| `verse_id` | Generated | `CODE_chapter_verse`, e.g. `BG_02_047`. |
| `sanskrit_shloka` | Required | Unicode Devanagari. Never altered. |
| `transliteration` | Optional | IAST recommended. |
| `english_translation` | Recommended | Embedded by default. |
| `translation_author` | Recommended | Tells rows for the same verse apart. |
| `verse_meaning` | Recommended | Embedded by default. |
| `commentary` | Optional | Shown in search and books. |
| `manual_theme` | Optional | Human label: the ground truth. Do not fill it from model output. |
| `manual_subtheme` | Optional | Human label. |
| `cluster_id` | Generated | Theme number in `outputs/clusters/clustered_dataset.xlsx`. |

Other headers are recognised, such as `Chapter`, `Verse No`, `Shloka`, `Translation` and `Author`. The list is `ALIASES` in `src/data_processing/schema.py`.

## Checks

Rows with an **error** are left out; rows with a **warning** are kept. Both are listed with their Excel row number in the `Issues` sheet of `outputs/processed/cleaned_dataset.xlsx`.

| Check | Severity |
|---|---|
| `missing_required`, `invalid_chapter`, `invalid_verse` | Error |
| `chapter_out_of_range`, `verse_out_of_range` (texts listed under `scriptures` in the configuration) | Error |
| `duplicate_removed`: same verse and translator as an earlier row | Warning, row removed |
| `conflicting_sanskrit`: Sanskrit differs between rows of one verse | Warning |
| `repeated_sanskrit`: same Sanskrit under two references | Warning |
| `not_devanagari`: probably a legacy font such as Kruti Dev | Warning |
| `missing_recommended` | Warning |

## Columns added in processing

`sanskrit_normalized` (tidied for display), `sanskrit_nlp` (words only), `sanskrit_segmented` (after Sandhi-Vicheda), `translation_clean`, `meaning_clean`, `commentary_clean`, `text_english`, `text_sanskrit`, `text_combined`, `verse_position`.

## Ground-truth file

`input_data/ground_truth/chapters_2_3_labels.csv` has `scripture_name, chapter_number, verse_number, theme_label`. It overrides `manual_theme`. For verses judged to be outliers, either leave the label out so they are not scored, or give them a shared label such as `Noise`.
