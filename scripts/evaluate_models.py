"""Score every algorithm, sweep alpha and cap, and write the report."""

from _common import configure, load, parser, run


def main() -> None:
    p = parser("Compare the clustering algorithms and write an evaluation report.")
    p.add_argument("--no-sweep", action="store_true", help="skip the alpha and cap sweep")
    args = p.parse_args()
    config = configure(args)
    from src.embeddings.embedding_generator import EmbeddingGenerator
    from src.evaluation.reports import compare_algorithms, data_notes, parameter_sweep, write_evaluation_report
    from src.pipeline import dataset_is_synthetic

    _, df = load(args, config)
    generator = EmbeddingGenerator(config)
    table, runs = compare_algorithms(df, config, generator)
    sweep = None if args.no_sweep else parameter_sweep(df, config, generator)
    paths = write_evaluation_report(config, table, runs, sweep, dataset_is_synthetic(df))
    columns = ["display_name", "n_clusters", "noise", "v_measure", "adjusted_rand", "silhouette_semantic"]
    print(table[columns].to_string(index=False, float_format="{:.3f}".format, na_rep="n/a"))
    for note in data_notes(table, dataset_is_synthetic(df)):
        print(f"\nNOTE: {note}")
    print(f"\nReport: {paths['report']}")


run(main)
