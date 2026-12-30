"""Write a Word and/or PDF book from a layout template."""

from _common import configure, load, parser, run


def main() -> None:
    p = parser("Generate a Word and/or PDF book.")
    p.add_argument("--template", help="study, pocket, thematic, or a path to a YAML file")
    p.add_argument("--title")
    p.add_argument("--organize-by", choices=["chapter", "theme"])
    p.add_argument("--themes", nargs="+", help="only these theme names")
    p.add_argument("--fields", nargs="+", help="fields to print, e.g. sanskrit_shloka english_translation")
    p.add_argument("--devanagari-font", help="Mangal, Kokila, Samyak, Noto Serif Devanagari ...")
    p.add_argument("--formats", nargs="+", choices=["docx", "pdf"], default=["docx", "pdf"])
    args = p.parse_args()
    chapters, args.chapters = args.chapters, None
    config = configure(args)
    from src.book_generation.book_config import load_book_config
    from src.book_generation.generator import generate_books
    from src.pipeline import attach_saved_themes

    _, df = load(args, config)
    book = load_book_config(
        config,
        args.template,
        title=args.title,
        organize_by=args.organize_by,
        themes=args.themes,
        fields=args.fields,
        devanagari_font=args.devanagari_font,
        chapters=chapters,
    )
    for path in generate_books(attach_saved_themes(df, config), book, config, args.formats).values():
        print(f"Created {path}")


run(main)
