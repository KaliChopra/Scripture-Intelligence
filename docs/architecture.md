# Architecture

```mermaid
flowchart TB
    subgraph Input
        X[Excel workbook] --> L[excel_loader<br/>validate, de-duplicate, IDs, positions]
        G[Ground-truth CSV]
    end
    subgraph Text
        L --> P[preprocessing<br/>Sanskrit and English kept apart]
        S[sandhi_vicheda<br/>lookup / command / HTTP / fallback] --> P
    end
    P --> E[embedding_generator<br/>backends + cache]
    E --> C[clustering<br/>KMeans, Agglomerative, HDBSCAN,<br/>chronological-semantic]
    E --> H[hierarchical_clustering<br/>themes and subthemes]
    C --> V[evaluation]
    G --> V
    H --> B[cluster_labeling<br/>BERTopic + LLM + cluster TF-IDF]
    B --> R{{Human review workbook}}
    R --> B
    E --> Q[semantic_search]
    B --> Q
    B --> K[book_generation<br/>Word and PDF]
    Q & K & V --> U[Scripts and Streamlit dashboard]
```

## Layers

- `src/` modules do one job each and take their inputs as arguments. Clustering functions accept arrays, not files, so each runs on its own.
- `src/pipeline.py` joins them. Scripts, notebooks and the dashboard all call it, so they give the same results.
- `src/utils/config.py` merges the YAML files with the environment. `with_overrides` returns a copy, so an experiment cannot change another's settings.

## Decisions worth knowing

| Decision | Reason |
|---|---|
| Verse positions are counted per scripture, before any chapter filter | Studying Chapters 2 and 5 must not make their edges look adjacent. Different scriptures have no shared order. |
| A model that cannot load is replaced by LSA, and named "LSA (substitute for BERT)" in every table and chart | The pipeline still finishes offline, and a substitute is never mistaken for BERT. Set `embeddings.on_model_unavailable: error` to stop instead. |
| The embedding cache key covers the text, settings, seed and verse list | Editing a translation or changing the model cannot return stale vectors. Delete `outputs/embeddings` if you replace a local model in place. |
| Label reviews are matched to clusters by their member verses | After a re-run, a reviewed name cannot attach itself to a different cluster. |
| fpdf2 with HarfBuzz writes the PDFs | Devanagari needs shaping: without it conjuncts break and vowel signs land in the wrong place. |

## Adding things

- **A scripture:** add its rows to the workbook. Optionally list it under `scriptures` in `config.yaml` for a short code and verse limits.
- **An embedding model:** change `model_name`, or subclass `EmbeddingBackend` and add it to `BACKENDS`.
- **An algorithm:** write a function returning `ClusteringResult` and add it to `ALGORITHMS` in `runner.py`.
