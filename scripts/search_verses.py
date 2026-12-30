"""Search verses by concept from the command line."""

from _common import configure, load, parser, run


def main() -> None:
    p = parser("Search verses by concept, e.g. search_verses.py fear --top-k 5")
    p.add_argument("query", nargs="+")
    p.add_argument("--top-k", type=int)
    p.add_argument("--min-similarity", type=float)
    p.add_argument("--model", help="embedding backend (default: the configured one)")
    p.add_argument("--no-expand", action="store_true", help="do not add related terms from concepts.yaml")
    args = p.parse_args()
    # Embed the whole text and filter afterwards, so every chapter choice shares one cache.
    chapters, args.chapters = args.chapters, None
    config = configure(args)
    from src.embeddings.embedding_generator import EmbeddingGenerator
    from src.pipeline import attach_saved_themes
    from src.search.semantic_search import SemanticSearch, format_result

    _, df = load(args, config)
    engine = SemanticSearch.from_dataset(attach_saved_themes(df, config), config, EmbeddingGenerator(config), args.model)
    response = engine.search(
        " ".join(args.query), args.top_k, args.min_similarity, chapters=chapters, expand=False if args.no_expand else None
    )
    print(f"\n'{response.query}' using {response.embedding_label}")
    if response.expanded_with:
        print("Also searched:", ", ".join(response.expanded_with))
    for row in response.results.to_dict("records"):
        print("\n" + format_result(row))
    if response.results.empty:
        print("No verse is similar enough. Try --min-similarity 0.")


run(main)
