"""Everything in order: clean, embed, cluster, evaluate, label, search, books."""

from _common import configure, load, parser, run


def main() -> None:
    p = parser("Run the complete pipeline.")
    p.add_argument("--no-sweep", action="store_true", help="skip the alpha and cap sweep")
    p.add_argument("--no-books", action="store_true", help="skip the Word and PDF books")
    args = p.parse_args()
    config = configure(args)
    from src.book_generation.book_config import load_book_config
    from src.book_generation.generator import generate_books
    from src.embeddings.embedding_generator import EmbeddingGenerator
    from src.evaluation.reports import compare_algorithms, data_notes, parameter_sweep, write_evaluation_report
    from src.pipeline import dataset_is_synthetic, discover_themes, save_prepared

    if not config.path("dataset").exists():
        from src.data_processing.workbook_builder import build_input_workbook

        build_input_workbook(config.path("dataset"))
    print("1/4 Cleaning")
    report, df = load(args, config)
    save_prepared(report, df, config)
    synthetic = dataset_is_synthetic(df)
    print("2/4 Embedding, clustering and evaluation")
    generator = EmbeddingGenerator(config)
    table, runs = compare_algorithms(df, config, generator)
    sweep = None if args.no_sweep else parameter_sweep(df, config, generator)
    paths = write_evaluation_report(config, table, runs, sweep, synthetic)
    print("3/4 Themes and labels")
    themes = discover_themes(df, config, generator)
    print("4/4 Books")
    if not args.no_books:
        generate_books(themes.verses, load_book_config(config, title="Verses by Chapter"), config)
        generate_books(themes.verses, load_book_config(config, "thematic", title="Verses by Theme"), config)
    print(f"\n{report.summary['unique_verses']} verses, {themes.hierarchy.n_themes} themes, {themes.hierarchy.n_subthemes} subthemes")
    for note in data_notes(table, synthetic):
        print(f"NOTE: {note}")
    print(f"Report: {paths['report']}\nAll outputs: {config.path('outputs')}")


run(main)
