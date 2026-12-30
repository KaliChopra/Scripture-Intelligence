# Evaluation report

> **These scores come from the SYNTHETIC sample. They show that the code runs and say nothing about any scripture or about which algorithm is better.**
>
> **The configured BERT model could not be loaded, so rows marked "substitute for BERT" used LSA. They are not BERT results.**
>

## Results from this run

| display_name | n_clusters | noise | v_measure | homogeneity | completeness | adjusted_rand | silhouette_semantic | silhouette_native | davies_bouldin | labelled_verses |
|---|---|---|---|---|---|---|---|---|---|---|
| KMeans + TF-IDF | 14 | 0 | 0.849 | 1.000 | 0.737 | 0.582 | 0.349 | 0.291 | 1.478 | 70 |
| KMeans + Word2Vec | 11 | 0 | 0.908 | 1.000 | 0.831 | 0.789 | 0.341 | 0.777 | 1.705 | 70 |
| KMeans + LSA (substitute for BERT) | 12 | 0 | 0.887 | 1.000 | 0.797 | 0.726 | 0.352 | 0.352 | 1.648 | 70 |
| Agglomerative + LSA (substitute for BERT) | 13 | 0 | 0.868 | 1.000 | 0.766 | 0.657 | 0.358 | 0.358 | 1.480 | 70 |
| HDBSCAN + LSA (substitute for BERT) | 11 | 0 | 0.908 | 1.000 | 0.831 | 0.789 | 0.336 | 0.336 | 1.712 | 70 |
| Chronological-semantic, initial + LSA (substitute for BERT) | 17 | 0 | 0.745 | 0.911 | 0.630 | 0.400 | -0.110 | 0.239 | 2.820 | 70 |
| Chronological-semantic, improved + LSA (substitute for BERT) | 10 | 0 | 0.930 | 1.000 | 0.869 | 0.850 | 0.307 | 0.221 | 1.790 | 70 |

- V-measure, homogeneity, completeness and adjusted Rand compare with manual labels; n/a means there are none.
- Compare algorithms on `silhouette_semantic`. `silhouette_native` uses each algorithm's own distance.
- V-measure tends to rise with the number of clusters; adjusted Rand corrects for chance.

## Alpha and cap sweep

Ten best by V-measure:

| version | alpha | cap | n_clusters | v_measure | adjusted_rand | silhouette_semantic |
|---|---|---|---|---|---|---|
| improved | 0.600 | 3.000 | 7 | 1.000 | 1.000 | 0.260 |
| improved | 0.700 | 6.000 | 10 | 0.930 | 0.850 | 0.307 |
| improved | 0.700 | 3.000 | 10 | 0.929 | 0.848 | 0.326 |
| initial | 0.900 | n/a | 12 | 0.869 | 0.703 | 0.279 |
| improved | 0.800 | 6.000 | 13 | 0.868 | 0.660 | 0.351 |
| improved | 0.800 | 10.000 | 13 | 0.868 | 0.660 | 0.351 |
| improved | 1.000 | 10.000 | 13 | 0.868 | 0.657 | 0.358 |
| improved | 0.900 | 10.000 | 13 | 0.868 | 0.657 | 0.358 |
| improved | 0.900 | 6.000 | 13 | 0.868 | 0.657 | 0.358 |
| improved | 1.000 | 6.000 | 13 | 0.868 | 0.657 | 0.358 |

Choosing parameters and quoting the score on the same labels overstates performance. Tune on some chapters and report on others.

## Historical results

Reported in the original project description; not reproduced by this repository.

| experiment | metric | reported_result | scope |
|---|---|---|---|
| KMeans + TF-IDF | Silhouette | 0.01 | Chapters 2-3, 8 clusters |
| KMeans + Word2Vec | Silhouette | 0.05 | Chapters 2-3, 5 clusters |
| KMeans + BERT | Silhouette | 0.16 | Chapters 2-3 |
| Agglomerative + BERT | V-measure | 0.28 | Chapters 2-3, 12 clusters merged to 5 |
| HDBSCAN + BERT | V-measure | 0.48 | Chapters 2-3 |
| Initial chronological-semantic metric | V-measure | 0.56 | Chapters 2-3 |
| Improved chronological-semantic metric | V-measure | 0.64 | Chapters 2-3 |
| GPT-4 prompt-based clustering | V-measure | 0.50 | Chapters 2-3 |
| Full Gita clustering | Silhouette | about 0.60 | All chapters, roughly 18 clusters |
