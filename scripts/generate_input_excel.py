"""Create the input workbook, or convert an existing Excel file into it."""

from _common import configure, parser, run


def main() -> None:
    p = parser("Create the input workbook: empty, or filled from an existing Excel file.", data=False)
    p.add_argument("--output", help="where to write (default: paths.dataset)")
    p.add_argument("--import-from", help="existing workbook whose verses should be copied in")
    p.add_argument("--sheet", help="sheet to import")
    p.add_argument("--scripture", help="scripture name if the source has no such column")
    p.add_argument("--force", action="store_true", help="replace a workbook that already has records")
    args = p.parse_args()
    config = configure(args)
    from src.data_processing.excel_loader import load_dataset
    from src.data_processing.synthetic_data import synthetic_records
    from src.data_processing.workbook_builder import build_input_workbook, write_table_workbook

    records = None
    if args.import_from:
        report = load_dataset(config.resolve(args.import_from), config, args.sheet, args.scripture)
        records = report.records.assign(verse_number=[int(v) if v.isdigit() else v for v in report.records["verse_label"]])
        print(f"Importing {len(records)} records; {report.summary['errors']} errors, {report.summary['warnings']} warnings.")
        for issue in report.issues[report.issues["severity"] == "error"].head(20).itertuples():
            print(f"  row {issue.excel_row}: {issue.message}")
    path = build_input_workbook(config.resolve(args.output) if args.output else config.path("dataset"), records, args.force)
    print(f"Created {path}")
    if records is None and not args.output:
        sample = config.root / "input_data" / "sample_data" / "synthetic_sample.xlsx"
        print(f"Created {write_table_workbook(sample, {'Sample_Data': synthetic_records()})}")


run(main)
