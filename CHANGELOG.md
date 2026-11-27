# Changelog

## 0.3.1 - 2026-11-27

Behaviour change: CLI input errors and the BM25-only notice.

### Fixed
- A corpus line whose `text` is not a string (`{"text": 123}`) ended in a traceback; it is now `rerankgate: file:LINE: 'text' must be a string`, exit 2.
- A qrels line with a non-string `query`, or `relevant_ids` that is not a list of strings (a bare `"rag"` was silently read as the letters r, a, g), is refused with its line number, exit 2.
- `--max-retries -1` crashed with an AssertionError; it is now a usage error.
- Without the `[local]` extra, every command printed a Python `UserWarning` (with a source line) on top of the CLI's own "BM25-only" note. The CLI now prints only its own note; library users still get the warning.

## 0.3.0 - 2026-11-27

- `rerankgate demo`: a 30-second trial on built-in sample data. It writes no files.
- `python -m rerankgate` now works.
