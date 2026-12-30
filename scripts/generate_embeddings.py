"""Embed every verse with one or more models."""

from _common import configure, load, parser, run


def main() -> None:
    p = parser("Embed every verse. Results are cached under outputs/embeddings.")
    p.add_argument(
        "--models",
        nargs="+",
        default=["tfidf", "word2vec", "contextual"],
        help="tfidf lsa word2vec sentence_transformer bert llama, or contextual for the configured one",
    )
    p.add_argument("--text-source", choices=["english", "sanskrit", "combined"])
    p.add_argument("--force", action="store_true", help="ignore the cache")
    args = p.parse_args()
    config = configure(args, **{"embeddings.text_source": args.text_source})
    from src.embeddings.embedding_generator import EmbeddingGenerator

    _, df = load(args, config)
    generator = EmbeddingGenerator(config)
    for name in args.models:
        result = generator.generate(df, name, force=args.force)
        print(f"{name}: {result.label}, {result.vectors.shape[0]} x {result.vectors.shape[1]} -> {result.folder}")


run(main)
