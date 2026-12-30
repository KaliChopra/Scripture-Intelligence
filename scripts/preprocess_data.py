"""Validate and clean the dataset."""

from _common import configure, load, parser, run


def main() -> None:
    args = parser("Validate and clean the dataset.").parse_args()
    config = configure(args)
    from src.pipeline import save_prepared

    report, df = load(args, config)
    paths = save_prepared(report, df, config)
    for key, value in report.summary.items():
        print(f"{key:>20}: {value}")
    for issue in report.issues.head(15).itertuples():
        print(f"  [{issue.severity}] row {issue.excel_row} ({issue.verse}): {issue.message}")
    if len(report.issues) > 15:
        print(f"  ... and {len(report.issues) - 15} more in the Issues sheet")
    print("Wrote", *paths.values(), sep="\n  ")


run(main)
