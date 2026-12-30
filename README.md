# Scripture Intelligence

Group Sanskrit verses by theme, search them by concept, and publish them as Word and PDF books.

![Themes found in the synthetic sample](docs/examples/dendrogram.png)

> **About the data.** The original dataset of about 700 Bhagavad Gita verses is **not included**. The repository ships an empty Excel template and 70 **synthetic** records that are not scripture. Any score you see before loading real data only shows that the code runs.

## Contents

[Problem](#the-problem) · [Features](#features) · [Architecture](#architecture) · [Method](#method) · [Results](#results) · [Install](#install) · [Data](#prepare-your-data) · [Run](#run-the-pipeline) · [Dashboard](#dashboard) · [Search](#search) · [Books](#books) · [Configuration](#configuration) · [Limits](#limitations)

## The problem

Verses about discipline, devotion, anger or fearlessness are scattered across the chapters of the Bhagavad Gita and the Upanishads. A keyword search misses verses that express an idea in other words, and collecting them by hand is slow even for teachers.

## Why this project

It grew out of a non-profit effort to make holy texts easier to explore online. The Bhagavad Gita is the first dataset. Nothing in the code is specific to it: verses are identified by scripture, chapter and number.

## Features

- **Excel in, checked:** validation with row numbers, duplicate removal, several translators per verse, flexible headers.
- **Six embedding backends:** TF-IDF, Word2Vec, Sentence Transformers, BERT (MuRIL), optional Llama, and LSA for offline use. Results are cached.
- **Seven clustering setups** that run separately and compare on equal terms.
- **A distance that respects verse order**, in its initial and improved versions.
- **Themes and subthemes** with a dendrogram.
- **Label suggestions** from BERTopic, an open LLM and Sanskrit TF-IDF, with a review workbook.
- **Concept search** with scripture and chapter filters.
- **Word and PDF books** with correct Devanagari shaping.
- **A Streamlit dashboard** over all of it.

## Architecture

```mermaid
flowchart LR
    A[Excel workbook] --> B[Validate and clean]
    B --> C[Sandhi-Vicheda]
    C --> D[Embeddings]
    D --> E[Clustering]
    D --> F[Themes and subthemes]
    E --> G[Evaluation]
    F --> H[Label suggestions]
    H --> I{{Human review}}
    I --> J[Search]
    I --> K[Word and PDF books]
    D --> J
```

A typical session:

```mermaid
sequenceDiagram
    actor User
    participant P as Pipeline
    participant R as Review workbook
    User->>P: run_pipeline.py
    P->>P: clean, embed, cluster, evaluate
    P->>R: suggested theme names
    User->>R: fill in final_label
    User->>P: run_clustering.py --algorithm chrono_semantic
    R->>P: reviewed names
    User->>P: search, generate books
```

More in [docs/architecture.md](docs/architecture.md).

## Method

Each verse becomes a vector. Verses are then clustered on a distance that mixes meaning with position in the text.

**Initial version**

```
D = alpha * embedding_distance + (1 - alpha) * log(1 + |i - j|)
```

**Improved version**, with both parts scaled to 0-1 and the gap capped:

```
D = alpha * embedding_distance / max + (1 - alpha) * min(|i - j|, cap) / cap
```

`alpha` weighs meaning against order (default 0.7) and `cap` is the gap beyond which verses count as equally far (default 6). Positions are counted inside each scripture, never across two. Full reasoning: [docs/methodology.md](docs/methodology.md).

## Results

### Historical results: reported, not reproduced here

Quoted from the original project description, on data that is not included.

| Experiment | Reported result |
|---|---:|
| KMeans + TF-IDF | Silhouette 0.01 |
| KMeans + Word2Vec | Silhouette 0.05 |
| KMeans + BERT | Silhouette 0.16 |
| Agglomerative + BERT | V-measure 0.28 |
| HDBSCAN + BERT | V-measure 0.48 |
| Initial chronological-semantic metric | V-measure 0.56 |
| Improved chronological-semantic metric | V-measure 0.64 |
| GPT-4 prompt-based clustering | V-measure 0.50 |
| Full Gita clustering | Silhouette about 0.60 |

### Results from this repository

Only on the synthetic sample, and not meaningful as research: [docs/examples/evaluation_report.md](docs/examples/evaluation_report.md). How to repeat the original experiment: [docs/experimental_results.md](docs/experimental_results.md).

## Technology

Python 3.11+, pandas, openpyxl, scikit-learn, SciPy, gensim, PyTorch, Transformers, Sentence Transformers, BERTopic, python-docx, fpdf2 with HarfBuzz, Matplotlib, Streamlit, pytest.

## Repository structure

```
app/streamlit_app.py      Dashboard
assets/fonts/             Bundled open fonts and font instructions
configs/                  Settings, models, concept list, book templates
docs/                     Architecture, method, data dictionary, results, examples
input_data/               Excel template, synthetic sample, ground-truth template
notebooks/                Four worked notebooks
outputs/                  Everything generated (ignored by git)
scripts/                  Command-line tools
src/
  data_processing/        Workbook, loading, validation, cleaning
  sanskrit/               Tokenizer, transliteration, Sandhi-Vicheda
  embeddings/             Backends and cache
  clustering/             Algorithms, distance metric, hierarchy
  evaluation/             Metrics, charts, reports
  cluster_labeling/       BERTopic, LLM, cluster TF-IDF, review
  search/                 Concept search
  book_generation/        Word and PDF
  pipeline.py             The steps joined together
tests/                    pytest suite, synthetic data only
```

## Install

```bash
git clone https://github.com/<your-username>/scripture-intelligence.git
cd scripture-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` includes PyTorch, a download of a few gigabytes on Linux. For a computer without a GPU, install the smaller build first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. To skip neural models altogether, use `requirements-core.txt`.

The first run downloads the default multilingual BERT model (about 470 MB) from Hugging Face. Without internet access the pipeline still works with LSA and labels those results as a substitute.

## Prepare your data

```bash
python scripts/generate_input_excel.py
```

This creates `input_data/bhagavad_gita_dataset.xlsx`. Fill in the `Dataset` sheet, or convert a workbook you already have:

```bash
python scripts/generate_input_excel.py --import-from my_gita.xlsx --scripture "Bhagavad Gita" --output input_data/private/gita.xlsx
```

Required columns: `scripture_name`, `chapter_number`, `verse_number`, `sanskrit_shloka`. All thirteen are described in [docs/data_dictionary.md](docs/data_dictionary.md). While `Dataset` is empty, the synthetic sample is used.

Keep real data in `input_data/private/`, which git ignores, and point `SCRIPTURE_DATASET` in `.env` at it.

## Run the pipeline

```bash
python scripts/run_pipeline.py          # everything below, in order

python scripts/preprocess_data.py       # validate and clean
python scripts/generate_embeddings.py   # embed and cache
python scripts/run_clustering.py        # all algorithms, then themes
python scripts/evaluate_models.py       # scores, charts, alpha and cap sweep
```

Useful options (`--help` lists the rest):

```bash
python scripts/run_clustering.py --algorithm chrono_semantic --alpha 0.6 --cap 6 --n-clusters 18
python scripts/evaluate_models.py --chapters 2 3
python scripts/run_pipeline.py --input path/to/verses.xlsx
```

To name themes, edit `final_label` in `outputs/clusters/theme_labels_review.xlsx` and run the clustering again.

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

Opens at http://localhost:8501 with sections for the dataset, embeddings, clustering, evaluation, themes, search and books.

![Search in the dashboard](docs/examples/dashboard_search.png)

## Search

```bash
python scripts/search_verses.py fear --top-k 5
python scripts/search_verses.py "control of the mind" --chapters 2 6
```

Searching "fear" also searches fearlessness, courage and related words from `configs/concepts.yaml`. Use `--no-expand` to turn that off.

## Books

```bash
python scripts/generate_book.py --title "Bhagavad Gita Study Edition"
python scripts/generate_book.py --template thematic --title "Verses by Theme"
python scripts/generate_book.py --template pocket --devanagari-font Kokila --formats pdf
```

Templates in `configs/book_templates/` set the page size, margins, fonts, sizes, spacing, numbering and fields. Copy one to make your own.

Mangal, Kokila and Samyak must be installed on your computer. PDFs fall back to the bundled Noto font. See [assets/fonts/README.md](assets/fonts/README.md). In Word, right-click the contents page and choose **Update Field** to add page numbers.

## Configuration

| File | Controls |
|---|---|
| `configs/config.yaml` | Paths, data checks, clustering, evaluation, search, Sandhi-Vicheda |
| `configs/model_config.yaml` | Device, embedding models, LLM |
| `configs/concepts.yaml` | Related words for search |
| `.env` (copy `.env.example`) | Dataset path, tokens and API keys |

Optional integrations, all off by default:

| Integration | To enable |
|---|---|
| LLM labels | `llm.provider: ollama`, or `openai_compatible` with `LLM_API_KEY` |
| Llama embeddings | `models.llama.enabled: true`; the default weights are gated and need `HF_TOKEN` |
| Neural Sandhi-Vicheda | `sandhi.provider`; see [docs/methodology.md](docs/methodology.md#sandhi-vicheda) |

## Notebooks

`pip install jupyterlab`, then `jupyter lab notebooks`. They ship with outputs from the synthetic sample.

## Tests

```bash
pytest -v
```

Tests use synthetic data and need no network or paid API.

## Limitations

- The method has not been validated here on real scripture. That needs the dataset and the manual labels.
- Clustering and search read English by default, so they depend on the translation. General models know little Sanskrit.
- Without a Sandhi-Vicheda provider, joined words count as separate vocabulary.
- References have two levels, chapter and verse. Texts numbered 1.2.3 need their levels combined.
- Two translators who number verses differently (4-6 as one, or 4, 5 and 6) produce separate entries.
- Word files name their fonts but do not embed them.
- Suggested theme names are drafts for a knowledgeable reader to correct.

## Future improvements

- Reproduce the historical experiments on the original data, with held-out chapters.
- Fine-tune an encoder on Sanskrit and translation pairs.
- Package a ready-made Sandhi-Vicheda service.
- Detect section boundaries instead of using a fixed cap.
- Multi-level references for the Upanishads.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please never commit copyrighted translations or present invented text as scripture.

## License

Code: [MIT](LICENSE). Bundled Noto fonts: SIL Open Font License 1.1. Scripture translations and commentary belong to their authors.
