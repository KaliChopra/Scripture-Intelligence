# Input data

| Path | Contents |
|---|---|
| `bhagavad_gita_dataset.xlsx` | The input workbook. `Dataset` is empty and waiting for verses; `Sample_Data` holds synthetic records. |
| `sample_data/synthetic_sample.xlsx` | The synthetic records alone. |
| `ground_truth/chapters_2_3_labels.csv` | Optional manual labels. Ships with headers only. |
| `private/` | Put real datasets here. Git ignores it. |

**The original dataset of about 700 verses is not included.** The synthetic records were invented for testing and are not scripture.

Every column is explained in [docs/data_dictionary.md](../docs/data_dictionary.md).

To convert an existing workbook:

```bash
python scripts/generate_input_excel.py --import-from my_gita.xlsx --scripture "Bhagavad Gita" --output input_data/private/gita.xlsx
```

Then set `SCRIPTURE_DATASET=input_data/private/gita.xlsx` in `.env`. Check that you have the right to use each translation and commentary before publishing it.
