# Contributing

1. Fork, then create a branch.
2. `pip install -r requirements.txt ruff`
3. Make the change, with a test for it.
4. `ruff check . && ruff format . && pytest`
5. Open a pull request that says what changed and why.

Ground rules:

- Never commit real datasets, copyrighted translations or commentary, API keys or model files.
- Never present invented text as scripture. Test data must be marked SYNTHETIC.
- Report results with the dataset, model and configuration used. Do not mix them with the historical table.
