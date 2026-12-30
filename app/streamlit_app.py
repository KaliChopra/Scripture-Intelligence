"""Scripture Intelligence dashboard. Run with: streamlit run app/streamlit_app.py"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.book_generation.book_config import (  # noqa: E402
    BOOK_FIELDS,
    NUMBERING,
    PAGE_SIZES_MM,
    available_templates,
    load_book_config,
)
from src.book_generation.fonts import DEVANAGARI_FONTS  # noqa: E402
from src.book_generation.generator import generate_books  # noqa: E402
from src.clustering.runner import ALGORITHMS, run_algorithm, save_run  # noqa: E402
from src.data_processing.schema import COLUMN_NAMES  # noqa: E402
from src.embeddings.backends import BACKENDS, ModelUnavailableError  # noqa: E402
from src.embeddings.embedding_generator import TEXT_SOURCES, EmbeddingGenerator  # noqa: E402
from src.evaluation import plots  # noqa: E402
from src.evaluation.historical import SOURCE, historical_table  # noqa: E402
from src.evaluation.metrics import load_ground_truth  # noqa: E402
from src.evaluation.reports import (  # noqa: E402
    compare_algorithms,
    data_notes,
    parameter_sweep,
    write_evaluation_report,
)
from src.pipeline import (  # noqa: E402
    attach_saved_themes,
    dataset_is_synthetic,
    discover_themes,
    prepare,
    save_prepared,
)
from src.search.semantic_search import SemanticSearch  # noqa: E402
from src.utils.config import Config, load_config  # noqa: E402
from src.utils.runtime import set_seed, setup_logging  # noqa: E402

PROBLEMS = (ValueError, FileNotFoundError, ModelUnavailableError)
METRIC_COLUMNS = [
    "display_name",
    "n_clusters",
    "noise",
    "v_measure",
    "homogeneity",
    "completeness",
    "adjusted_rand",
    "silhouette_semantic",
    "silhouette_native",
    "davies_bouldin",
]
state = st.session_state


@st.cache_resource
def base_config() -> Config:
    config = load_config()
    setup_logging(config.get("project.log_level", "INFO"))
    set_seed(config.seed)
    return config


@st.cache_resource
def shared_generator(device: str) -> EmbeddingGenerator:
    """One generator for the app, so a pretrained model is loaded once."""
    return EmbeddingGenerator(base_config())


def generator_for(config: Config) -> EmbeddingGenerator:
    generator = shared_generator(config.get("model_config.device", "auto"))
    generator.config = config
    return generator


def current_config() -> Config:
    return base_config().with_overrides(state.get("overrides", {}))


def set_override(**values) -> Config:
    state.setdefault("overrides", {}).update({k.replace("__", "."): v for k, v in values.items()})
    return current_config()


def load_data(source=None, name: str | None = None, scripture: str | None = None) -> None:
    report, df = prepare(current_config(), source, default_scripture=scripture)
    for key in ("table", "runs", "sweep", "themes", "books", "embedding", "single_run"):
        state.pop(key, None)
    state.report, state.source_name = report, name or current_config().path("dataset").name
    state.df = attach_saved_themes(df, current_config())


def verse_card(row: dict, extra: str = "") -> None:
    with st.container(border=True):
        st.markdown(f"**{row['scripture_name']} {row['chapter_number']}.{row['verse_label']}**{extra}")
        st.text(row["sanskrit_shloka"])
        if row.get("transliteration"):
            st.caption(row["transliteration"].replace("\n", "  \n").replace("|", "\\|"))
        if row.get("english_translation"):
            author = f" ({row['translation_author']})" if row.get("translation_author") else ""
            st.write(row["english_translation"] + author)
        if row.get("verse_meaning"):
            st.markdown("**Meaning**")
            st.write(row["verse_meaning"])
        if row.get("theme"):
            st.caption("Theme: " + " › ".join(filter(None, [row["theme"], row.get("subtheme")])))
        if row.get("commentary"):
            with st.expander("Commentary"):
                st.write(row["commentary"])


# ------------------------------------------------------------------------------------ pages


def dataset_page() -> None:
    st.header("Dataset")
    left, right = st.columns([3, 2])
    upload = left.file_uploader("Excel file (.xlsx)", type=["xlsx"])
    scripture = right.text_input("Scripture name", placeholder="Only if the file has no such column")
    if upload and left.button("Load this file", type="primary"):
        try:
            load_data(io.BytesIO(upload.getvalue()), upload.name, scripture.strip() or None)
        except PROBLEMS as error:
            st.error(f"Could not use this file. {error}")
    report, df = state.report, state.df
    summary = report.summary
    st.subheader(state.source_name)
    st.caption(f"Sheet: {report.sheet}")
    for column, (label, key) in zip(
        st.columns(5),
        (
            ("Rows read", "rows_read"),
            ("Verses", "unique_verses"),
            ("Duplicates removed", "duplicates_removed"),
            ("Errors", "errors"),
            ("Warnings", "warnings"),
        ),
    ):
        column.metric(label, summary[key])
    preview, issues = st.tabs(["Preview", f"Issues ({len(report.issues)})"])
    preview.dataframe(report.records[COLUMN_NAMES], width="stretch", hide_index=True, height=360)
    if report.issues.empty:
        issues.success("No problems found.")
    else:
        issues.write("Rows with errors are left out. Rows with warnings are kept.")
        issues.dataframe(report.issues, width="stretch", hide_index=True)
    if st.button("Prepare cleaned dataset"):
        paths = save_prepared(report, df, current_config())
        state.cleaned = paths["cleaned"].read_bytes()
    if state.get("cleaned"):
        st.download_button("Download cleaned dataset", state.cleaned, "cleaned_dataset.xlsx")


def embeddings_page() -> None:
    st.header("Embeddings")
    config = current_config()
    left, right = st.columns(2)
    names = list(BACKENDS)
    default = names.index(config.get("embeddings.contextual_backend"))
    model = left.selectbox("Model", names, index=default, help="Model names and settings are in configs/model_config.yaml.")
    source = right.selectbox(
        "Text to embed",
        TEXT_SOURCES,
        index=TEXT_SOURCES.index(config.get("embeddings.text_source")),
        help="English is the translation plus the meaning.",
    )
    model_name = config.get(f"model_config.models.{model}.model_name")
    if model_name:
        st.caption(f"Uses {model_name}. The first run downloads it.")
    force = st.checkbox("Ignore the cache and recompute")
    if st.button("Generate embeddings", type="primary"):
        config = set_override(embeddings__text_source=source)
        with st.status(f"Embedding {len(state.df)} verses...") as status:
            try:
                result = generator_for(config).generate(state.df, model, force=force)
                state.embedding = result
                status.update(label="Done", state="complete")
            except PROBLEMS as error:
                status.update(label="Failed", state="error")
                st.error(str(error))
    if result := state.get("embedding"):
        if result.is_fallback:
            st.warning(f"'{result.requested}' could not be loaded, so LSA was used instead. Reason: {result.fallback_reason}")
        a, b, c = st.columns(3)
        a.metric("Verses", result.vectors.shape[0])
        b.metric("Dimensions", result.vectors.shape[1])
        c.metric("Source", "Cache" if result.from_cache else "Computed")
        st.caption(f"{result.label}, {result.text_source} text. Saved in {result.folder}")


def clustering_page() -> None:
    st.header("Clustering")
    config = current_config()
    algorithm = st.selectbox(
        "Algorithm",
        list(ALGORITHMS),
        index=list(ALGORITHMS).index("chrono_semantic"),
        format_func=lambda a: ALGORITHMS[a][2].format({"contextual": "BERT", "tfidf": "TF-IDF", "word2vec": "Word2Vec"}[ALGORITHMS[a][1]]),
    )
    chrono, hdbscan = algorithm.startswith("chrono"), algorithm.startswith("hdbscan")
    left, middle, right = st.columns(3)
    alpha = left.slider(
        "Alpha",
        0.0,
        1.0,
        float(config.get("clustering.chrono_semantic.alpha")),
        0.05,
        disabled=not chrono,
        help="1 uses meaning only. 0 uses verse order only.",
    )
    cap = middle.slider(
        "Chronological cap",
        1,
        20,
        int(config.get("clustering.chrono_semantic.chronological_cap")),
        disabled=algorithm != "chrono_semantic",
        help="Verses further apart than this count as equally far.",
    )
    auto = right.checkbox("Automatic number of clusters", value=config.get("clustering.n_clusters") == "auto", disabled=hdbscan)
    limit = max(3, min(60, len(state.df) - 1))
    count = right.number_input("Number of clusters", 2, limit, min(8, limit), disabled=auto or hdbscan)
    if hdbscan:
        st.caption("HDBSCAN finds its own number of clusters and leaves outliers unassigned.")
    if st.button("Run clustering", type="primary"):
        config = set_override(
            clustering__chrono_semantic__alpha=alpha,
            clustering__chrono_semantic__chronological_cap=cap,
            clustering__n_clusters="auto" if auto else int(count),
        )
        try:
            with st.spinner("Clustering..."):
                run = run_algorithm(algorithm, state.df, config, generator_for(config))
                save_run(run, state.df, config)
                state.single_run = run
        except PROBLEMS as error:
            st.error(str(error))
    if run := state.get("single_run"):
        if run.embedding.is_fallback:
            st.warning("The BERT model could not be loaded, so this run used LSA.")
        st.subheader(run.display_name)
        a, b = st.columns(2)
        a.metric("Clusters", run.result.n_clusters)
        b.metric("Unassigned verses", run.result.n_noise)
        st.pyplot(plots.plot_cluster_sizes({run.display_name: run.result.labels}, synthetic=dataset_is_synthetic(state.df)), width=460)
        table = state.df[["verse_id", "chapter_number", "verse_label", "sanskrit_shloka", "english_translation"]].assign(
            cluster=run.result.labels
        )
        st.dataframe(table.sort_values("cluster", kind="stable"), width="stretch", hide_index=True)
        st.download_button("Download assignments", table.to_csv(index=False).encode("utf-8-sig"), f"{run.algorithm}.csv")


def evaluation_page() -> None:
    st.header("Evaluation")
    config, synthetic = current_config(), dataset_is_synthetic(state.df)
    labelled = sum(bool(t) for t in load_ground_truth(state.df, config))
    st.write(
        f"{labelled} of {len(state.df)} verses have a manual theme."
        + ("" if labelled else " Without manual themes only the silhouette and Davies-Bouldin scores can be computed.")
    )
    sweep = st.checkbox("Also try a range of alpha and cap values", value=True)
    if st.button("Compare all algorithms", type="primary"):
        try:
            with st.spinner("Running every algorithm..."):
                generator = generator_for(config)
                table, runs = compare_algorithms(state.df, config, generator)
                state.table, state.runs = table, runs
                state.sweep = parameter_sweep(state.df, config, generator) if sweep else None
                write_evaluation_report(config, table, runs, state.sweep, synthetic)
        except PROBLEMS as error:
            st.error(str(error))
    if state.get("table") is not None:
        table = state.table
        for note in data_notes(table, synthetic):
            st.warning(note)
        st.dataframe(
            table[METRIC_COLUMNS]
            .rename(columns={"display_name": "Algorithm", "n_clusters": "Clusters", "noise": "Noise", **plots.METRIC_NAMES})
            .style.format(precision=3, na_rep="n/a"),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Compare algorithms on the shared-embedding silhouette. The own-distance silhouette favours the chronological metric by design."
        )
        st.pyplot(plots.plot_comparison(table, synthetic=synthetic))
        st.pyplot(plots.plot_cluster_sizes({r.display_name: r.result.labels for r in state.runs.values()}, synthetic=synthetic))
        if state.get("sweep") is not None:
            metric = "v_measure" if state.sweep["v_measure"].notna().any() else "silhouette_semantic"
            if figure := plots.plot_sweep(state.sweep, metric, synthetic=synthetic):
                st.pyplot(figure)
    st.subheader("Historical results")
    st.write(SOURCE)
    st.dataframe(historical_table(), width="stretch", hide_index=True)


def themes_page() -> None:
    st.header("Themes")
    config = current_config()
    left, right = st.columns(2)
    auto = left.checkbox("Choose the number of themes automatically", value=True)
    limit = max(3, min(60, len(state.df) - 1))
    count = left.number_input("Number of themes", 2, limit, min(8, limit), disabled=auto)
    ratio = right.slider(
        "Subtheme cut", 0.4, 1.0, float(config.get("hierarchy.subtheme_ratio")), 0.05, help="Lower values split themes into more subthemes."
    )
    if st.button("Find themes", type="primary"):
        config = set_override(hierarchy__n_themes="auto" if auto else int(count), hierarchy__subtheme_ratio=ratio)
        try:
            with st.spinner("Building the hierarchy and naming clusters..."):
                state.themes = discover_themes(state.df, config, generator_for(config))
                state.df = state.themes.verses
        except PROBLEMS as error:
            st.error(str(error))
    themes = state.get("themes")
    if not themes:
        if "theme" in state.df:
            st.info("Themes from an earlier run are loaded and used by search and books. Find themes again to view them here.")
        return
    st.write(f"{themes.hierarchy.n_themes} themes and {themes.hierarchy.n_subthemes} subthemes, using {themes.embedding_label} embeddings.")
    st.info(
        "Names are suggestions. Edit the final_label column in outputs/clusters/theme_labels_review.xlsx, then find themes again to apply them."
    )
    st.image(str(config.output_dir("visualizations") / "dendrogram.png"))
    labels, verses = themes.labels, themes.verses
    for theme in labels[labels["level"] == "theme"].to_dict("records"):
        with st.expander(f"{theme['label']} ({theme['verses']} verses)"):
            if theme["description"]:
                st.write(theme["description"])
            st.caption(
                f"Sanskrit words: {theme['sanskrit_terms']}  \nEnglish terms: {theme['english_terms']}  \nNamed from: {theme['label_source']}"
            )
            for sub in labels[(labels["theme_id"] == theme["theme_id"]) & (labels["level"] == "subtheme")].to_dict("records"):
                st.markdown(f"**{sub['label']}** ({sub['verses']} verses)")
                shown = verses[verses["verse_id"].isin(sub["representative_verses"].split(", "))]
                for row in shown.head(2).to_dict("records"):
                    st.text(f"{row['chapter_number']}.{row['verse_label']}  {row['sanskrit_shloka']}")
                    st.write(row["english_translation"])


def search_page() -> None:
    st.header("Search")
    config, df = current_config(), state.df
    with st.form("search"):
        query = st.text_input("Topic", placeholder="fear, karma, desire, devotion, self-realization")
        a, b, c, d = st.columns(4)
        scriptures = a.multiselect("Scripture", list(dict.fromkeys(df["scripture_name"])))
        chapters = b.multiselect("Chapter", sorted(df["chapter_number"].unique().tolist()))
        top_k = c.number_input("Most results", 1, 100, int(config.get("search.top_k")))
        floor = d.slider("Least similarity", 0.0, 1.0, float(config.get("search.min_similarity")), 0.05)
        expand = st.checkbox("Include related words", value=True, help="Word groups are in configs/concepts.yaml.")
        go = st.form_submit_button("Search", type="primary")
    if not go:
        return
    try:
        with st.spinner("Searching..."):
            engine = SemanticSearch.from_dataset(df, config, generator_for(config))
            response = engine.search(query, int(top_k), floor, scriptures, chapters, expand)
    except PROBLEMS as error:
        st.error(str(error))
        return
    if engine.embeddings.is_fallback:
        st.warning("The BERT model could not be loaded. Results use LSA, which matches wording more than meaning.")
    if response.results.empty:
        st.info("No verse is similar enough. Lower the least similarity or remove a filter.")
        return
    st.write(
        f"{len(response.results)} verses" + (f". Also searched: {', '.join(response.expanded_with)}" if response.expanded_with else "")
    )
    for row in response.results.to_dict("records"):
        verse_card(row, f" · similarity {row['score']:.2f}, matched on “{row['matched_on']}”")


def books_page() -> None:
    st.header("Books")
    config, df = current_config(), state.df
    templates = list(available_templates(config))
    template = st.selectbox("Start from template", templates, index=templates.index(config.get("book.template", "study")))
    base = load_book_config(config, template)
    has_themes = "theme" in df
    left, right = st.columns(2)
    title = left.text_input("Title", "Selected Verses", key=f"title_{template}")
    subtitle = right.text_input("Subtitle", key=f"subtitle_{template}")
    scriptures = left.multiselect("Scriptures", list(dict.fromkeys(df["scripture_name"])), placeholder="All")
    chapters = right.multiselect("Chapters", sorted(df["chapter_number"].unique().tolist()), placeholder="All")
    options = ["chapter", "theme"] if has_themes else ["chapter"]
    organize = left.radio(
        "Organise by",
        options,
        index=options.index(base.organize_by) if base.organize_by in options else 0,
        horizontal=True,
        key=f"organise_{template}",
    )
    themes = right.multiselect(
        "Themes",
        list(dict.fromkeys(df.sort_values("theme_id")["theme"])) if has_themes else [],
        placeholder="All" if has_themes else "Find themes first",
        disabled=not has_themes,
    )
    chosen = st.multiselect(
        "Fields to print", list(BOOK_FIELDS), default=base.fields, format_func=BOOK_FIELDS.get, key=f"fields_{template}"
    )
    with st.expander("Page layout and fonts"):
        a, b, c = st.columns(3)
        sizes = list(PAGE_SIZES_MM)
        page = a.selectbox("Page size", sizes, index=sizes.index(base.page_size), key=f"page_{template}")
        numbering = a.selectbox(
            "Verse numbering",
            NUMBERING,
            index=NUMBERING.index(base.verse_numbering),
            format_func=lambda n: n.replace("_", " and "),
            key=f"num_{template}",
        )
        spacing = a.slider("Line spacing", 1.0, 2.5, float(base.line_spacing), 0.05, key=f"space_{template}")
        fonts = list(dict.fromkeys([base.devanagari_font, *DEVANAGARI_FONTS]))
        devanagari = b.selectbox("Sanskrit font", fonts, key=f"deva_{template}")
        latin = b.text_input("English font", base.latin_font, key=f"latin_{template}")
        size = b.slider("Text size (pt)", 8.0, 18.0, float(base.font_size), 0.5, key=f"size_{template}")
        sanskrit_size = b.slider("Sanskrit size (pt)", 10.0, 28.0, float(base.sanskrit_font_size), 0.5, key=f"ssize_{template}")
        margins = {
            side: c.number_input(f"{side.capitalize()} margin (mm)", 5, 60, int(base.margins_mm[side]), key=f"{side}_{template}")
            for side in ("top", "bottom", "left", "right")
        }
        toc = c.checkbox("Contents page", base.include_toc, key=f"toc_{template}")
        breaks = c.checkbox("New page for each chapter or theme", base.page_break_between_sections, key=f"break_{template}")
        st.caption(
            "PDFs use the bundled Noto fonts if a chosen font is not installed on this computer. Word files need the font on the reader's computer."
        )
    formats = st.pills(
        "Formats", ["docx", "pdf"], default=["docx", "pdf"], selection_mode="multi", format_func={"docx": "Word", "pdf": "PDF"}.get
    )
    if st.button("Generate book", type="primary", disabled=not formats):
        try:
            book = load_book_config(
                config,
                template,
                title=title.strip() or "Selected Verses",
                subtitle=subtitle,
                scriptures=scriptures,
                chapters=chapters,
                themes=themes,
                organize_by=organize,
                fields=chosen,
                page_size=page,
                verse_numbering=numbering,
                line_spacing=spacing,
                devanagari_font=devanagari,
                latin_font=latin,
                font_size=size,
                sanskrit_font_size=sanskrit_size,
                margins_mm=margins,
                include_toc=toc,
                page_break_between_sections=breaks,
            )
            with st.spinner("Writing the book..."):
                state.books = {kind: (path.name, path.read_bytes()) for kind, path in generate_books(df, book, config, formats).items()}
        except PROBLEMS as error:
            state.pop("books", None)
            st.error(str(error))
    for kind, (name, data) in (state.get("books") or {}).items():
        st.download_button(f"Download {'Word' if kind == 'docx' else 'PDF'} file", data, name, key=f"download_{kind}")


PAGES = {
    "Dataset": dataset_page,
    "Embeddings": embeddings_page,
    "Clustering": clustering_page,
    "Evaluation": evaluation_page,
    "Themes": themes_page,
    "Search": search_page,
    "Books": books_page,
}


def main() -> None:
    st.set_page_config(page_title="Scripture Intelligence", page_icon="📖", layout="wide")
    if "df" not in state:
        try:
            load_data()
        except PROBLEMS as error:
            st.error(f"{error} Run `python scripts/generate_input_excel.py` to create the default workbook, then reload.")
            st.stop()
    with st.sidebar:
        st.title("Scripture Intelligence")
        page = st.radio("Section", list(PAGES), label_visibility="collapsed")
        st.divider()
        st.caption(f"{state.source_name}  \n{len(state.df)} verses")
    if dataset_is_synthetic(state.df):
        st.info("You are viewing the synthetic sample, which is not scripture. Load your own workbook on the Dataset page.")
    PAGES[page]()


main()
