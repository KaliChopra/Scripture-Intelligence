# Experimental results

## Historical results: reported, not reproduced

These come from the original project description. The dataset, manual labels, model versions and parameters behind them were not supplied, so **this repository has not reproduced them**.

| Experiment | Reported result | Scope |
|---|---:|---|
| KMeans + TF-IDF | Silhouette 0.01 | Chapters 2-3, 8 clusters |
| KMeans + Word2Vec | Silhouette 0.05 | Chapters 2-3, 5 clusters |
| KMeans + BERT | Silhouette 0.16 | Chapters 2-3 |
| Agglomerative + BERT | V-measure 0.28 | Chapters 2-3, 12 clusters merged to 5 |
| HDBSCAN + BERT | V-measure 0.48 | Chapters 2-3 |
| Initial chronological-semantic metric | V-measure 0.56 | Chapters 2-3 |
| Improved chronological-semantic metric | V-measure 0.64 | Chapters 2-3 |
| GPT-4 prompt-based clustering | V-measure 0.50 | Chapters 2-3 |
| Full Gita clustering | Silhouette about 0.60 | All chapters, roughly 18 clusters |

Two points when reading the table:

- Silhouette and V-measure measure different things and cannot be compared with each other.
- The description does not say which distance the 0.60 silhouette used. If it was the combined distance, part of it comes from the positional term, and it cannot be set beside the 0.16 for KMeans.

GPT-4 clustering is listed for the record and is not implemented here.

## Results produced by this repository

Only on the synthetic sample. They show that the code runs and are **not evidence about any algorithm**. See [examples/evaluation_report.md](examples/evaluation_report.md).

## Reproducing the original experiment

1. Put the real verses in the workbook.
2. Add the manual Chapter 2 and 3 themes to `input_data/ground_truth/chapters_2_3_labels.csv`.
3. Run `python scripts/evaluate_models.py --chapters 2 3`.
4. Check that no row in the report says "substitute for BERT".

Each run is appended to `outputs/evaluations/experiment_log.jsonl` with its settings, seed and library versions.
