# Coding standards

## Lint

- `ruff check .` must pass (rules in `ruff.toml`).
- Imports go at the top of a `.py` file, or in the first code cell of a notebook. `tests/test_lint.py` checks this.
- Any `# noqa` names its rule and gives a reason, for example `# noqa: E402  (must come after the stub above)`.
