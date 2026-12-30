# Methodology

## Text

Sanskrit is normalised to Unicode NFC. The original text is stored untouched; models read a separate copy without dandas, digits, verse marks and Vedic accents. Tokenising uses a Devanagari-aware pattern, because the usual `\w+` cuts words at every vowel sign.

By default every model embeds the **English translation plus meaning**, so that comparisons differ only in the model. `embeddings.text_source` can be `sanskrit` or `combined`. English is the default because general multilingual encoders see little Sanskrit in training; test this on your own data.

## Sandhi-Vicheda

Joined words look like new vocabulary and distort TF-IDF. The segmenter sits behind one interface:

| `sandhi.provider` | What it does |
|---|---|
| `fallback` | Splits only at an avagraha, restoring the elided अ. Other words stay whole. |
| `lookup` | Reads known splits from a file of `word => a+b` lines. |
| `command` | Runs your program: a JSON list of words on stdin, `{word: [parts]}` on stdout. |
| `http` | POSTs `{"words": [...]}` to a service you host. |

The IIT Delhi work is [Neural Compound-Word (Sandhi) Generation and Splitting in Sanskrit Language](https://arxiv.org/abs/2010.12940), with code at [IITD-DataScience/Sandhi_Prakarana](https://github.com/IITD-DataScience/Sandhi_Prakarana). When this was written the repository held training scripts and data, with no trained weights, inference command or web API, and pinned TensorFlow 2.5. It is GPL-3.0, so it is not copied here. To use it:

1. Clone it separately. Its `Data/sandhiset.txt` already works as a `lookup_file`.
2. For the neural model, train it in its own environment, write a small script that loads it and speaks the `command` protocol above, and set `sandhi.command: [path/to/python, path/to/your_script.py]`.

## Embeddings

| Backend | Notes |
|---|---|
| `tfidf` | Words and word pairs, sublinear term frequency. |
| `word2vec` | Trained on the loaded text only. A verse is the IDF-weighted mean of its words. |
| `sentence_transformer` | Default "BERT": a multilingual BERT sentence encoder. |
| `bert` | Mean-pooled MuRIL. Not tuned for similarity, so expect weaker clusters than a sentence encoder. |
| `llama` | Optional; local weights or an Ollama server. |
| `lsa` | TF-IDF of words and character fragments, reduced by SVD. The offline substitute. |

## Chronological-semantic distance

Neighbouring verses often continue one thought. The metric lets position pull them together.

**Initial**

$$D_{ij} = \alpha E_{ij} + (1-\alpha)\log(1+|i-j|)$$

E is cosine distance, at most 2, while the logarithm passes 6 for verses 700 apart. Position then dominates whatever alpha says.

**Improved**

$$D_{ij} = \alpha\,\frac{E_{ij}}{\max E} + (1-\alpha)\,\frac{\min(|i-j|,\,c)}{c}$$

Both parts lie between 0 and 1, so alpha is a real trade-off, and verses more than *c* apart are not pushed further away. That lets a theme recur in distant chapters.

- **Scaling:** `max` keeps ratios. `minmax` also subtracts the smallest distance, which helps models whose similarities bunch together.
- **Across scriptures:** `max` gives such pairs the full positional distance. `semantic_only` uses meaning alone for them.
- **Properties:** the matrix is symmetric, non-negative, finite and zero on the diagonal. It is not a strict metric, since cosine distance breaks the triangle inequality. Average, complete and single linkage work; Ward does not and is refused.
- **Alpha 1 and alpha 0** are the meaning-only and position-only baselines. If neither loses to the combination, the combination is not helping.

## Choosing the number of clusters

`auto` takes the count with the best silhouette on the algorithm's own distance. It never looks at manual labels. For a fair comparison at one granularity, set `clustering.n_clusters` to a number. HDBSCAN finds its own count and may leave verses unassigned.

## Themes and subthemes

One average-linkage tree is cut twice: at the theme height, and at `subtheme_ratio` times that height. Both cuts come from the same tree, so subthemes always nest.

## Labels

1. **BERTopic** gives representative terms, with its clustering switched off so its topics are our clusters.
2. **Cluster TF-IDF** finds distinctive Sanskrit and English words: `tf / cluster length * log(1 + A / total count)`, with A the mean words per cluster.
3. **An LLM**, if configured, proposes a name and description from those terms and the most central verses.

The result is a *suggestion*. Reviewers fill `final_label` in `outputs/clusters/theme_labels_review.xlsx`, and the next run uses it.

## Evaluation

| Metric | Reads | Caution |
|---|---|---|
| V-measure, homogeneity, completeness | Manual labels | Tends to rise with more clusters. |
| Adjusted Rand | Manual labels | Corrected for chance; read it beside V-measure. |
| Silhouette (shared embedding) | One embedding for all | Use this to compare algorithms. |
| Silhouette (own distance) | The algorithm's distance | Favours the chronological metric by construction. |
| Davies-Bouldin | Shared embedding | Lower is better. |

Tuning alpha and the cap on the same labelled chapters you report inflates the score. Hold chapters out.

## Search

The query and its related words from `configs/concepts.yaml` are embedded; each verse is ranked by its best cosine similarity, with related words weighted at 0.9. The word list is editable and can be turned off.
