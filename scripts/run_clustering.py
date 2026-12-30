"""Cluster with one algorithm or all of them, then find themes and subthemes."""

from _common import configure, load, number_or_auto, parser, run


def main() -> None:
    from src.clustering.runner import ALGORITHMS

    p = parser("Cluster verses, then build and label the theme hierarchy.")
    p.add_argument("--algorithm", choices=[*ALGORITHMS, "all"], default="all")
    p.add_argument("--embedding", help="use this backend instead of the algorithm's usual one")
    p.add_argument("--n-clusters", type=number_or_auto, help="a number or 'auto'")
    p.add_argument("--n-themes", type=number_or_auto, help="themes in the hierarchy: a number or 'auto'")
    p.add_argument("--alpha", type=float, help="weight of meaning, 0 to 1")
    p.add_argument("--cap", type=float, help="chronological cap")
    p.add_argument("--no-themes", action="store_true", help="skip the theme hierarchy")
    args = p.parse_args()
    config = configure(
        args,
        **{
            "clustering.n_clusters": args.n_clusters,
            "hierarchy.n_themes": args.n_themes,
            "clustering.chrono_semantic.alpha": args.alpha,
            "clustering.chrono_semantic.chronological_cap": args.cap,
        },
    )
    from src.clustering.runner import run_algorithm, save_run
    from src.embeddings.embedding_generator import EmbeddingGenerator
    from src.pipeline import discover_themes

    _, df = load(args, config)
    generator = EmbeddingGenerator(config)
    for name in ALGORITHMS if args.algorithm == "all" else [args.algorithm]:
        result = run_algorithm(name, df, config, generator, args.embedding)
        save_run(result, df, config)
        print(f"{result.display_name}: {result.result.n_clusters} clusters, {result.result.n_noise} noise")
    if not args.no_themes:
        themes = discover_themes(df, config, generator)
        print(f"\n{themes.hierarchy.n_themes} themes, {themes.hierarchy.n_subthemes} subthemes (suggested names):")
        for row in themes.labels.itertuples():
            print(f"{'  ' if row.level == 'theme' else '      '}{row.label} [{row.verses} verses]")
    print(f"\nResults in {config.output_dir('clusters')}")


run(main)
