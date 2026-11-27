<!-- Image URLs are absolute on purpose: GitHub resolves relative paths, PyPI does not. -->
![rerankgate: Agentic RAG quality gate.](https://raw.githubusercontent.com/calasdan-sketch/rerankgate/master/docs/brand/rerankgate-banner.png)

**A retrieval pipeline with a quality gate between retrieval and generation: if the retrieved evidence is not good enough, the answer is never generated.**

```bash
pip install rerankgate && rerankgate demo
```

Needs Python 3.10 or newer. No dependencies for BM25-only mode; `pip install "rerankgate[local]"` adds vector search (pulls PyTorch, about 2 GB).

A real run of `rerankgate demo` (built-in mini corpus, BM25-only, writes no files):

```
question: What is retrieval-augmented generation?
verdict:  answerable  (reasons: PASS)

question: How do I renew a passport in Canada?
verdict:  insufficient  (reasons: NO_CONSENSUS)

The second question is not in the corpus, so the gate abstains instead of letting a generator guess.
(demo corpus, BM25-only, no files were written; use `rerankgate ingest` on your own JSONL next)
```

- **Gate before generation.** A weighted heuristic over top score, query-term coverage, ranking margin and cross-chunk support decides PASS or abstain, with stable reason codes and a plain explanation.
- **Retries without an LLM.** A failed attempt triggers an RM3 query rewrite and a retry (at most 2, with early stop). Still not enough: it abstains and hands back the evidence and the reasons.
- **Local-first.** Hybrid BM25 + vectors with RRF fusion, a CLI for ingest, query and eval (with a threshold sweep), and pluggable embeddings, reranker and judge.

[![PyPI](https://img.shields.io/pypi/v/rerankgate)](https://pypi.org/project/rerankgate/)
![License](https://img.shields.io/badge/license-MIT-blue)
![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)

## Limits up front

- The heuristic gate is tuned for English keyword overlap; synonym-heavy, cross-lingual or abstract queries can under-score.
- Threshold defaults are starting points, sanity-checked on a toy corpus, not tuned constants. Calibrate on your data with `rerankgate eval`.
- The default faithfulness judge is token overlap: free, but gameable by extractive copying.
- Not thread-safe. The one benchmark here (SciFact, BM25-only, one run) is not comparable with the BEIR leaderboard.

Full list: [Limitations](#limitations-honest). Changes: [CHANGELOG.md](CHANGELOG.md).

## How it flows

```
query -> hybrid retrieval (BM25 + vectors, RRF fusion)
      -> rerank
      -> sufficiency gate -- PASS --> evidence (+ optional generation & faithfulness check)
                           FAIL --> rewrite query (RM3, no LLM) -> retry (<=2, early-stop)
                           exhausted -> ABSTAIN with evidence + reasons
```

**The rule:** if the retrieval wasn't good enough, the answer never gets generated.
Local-first: the sufficiency gate works with zero LLM calls by default.

## Install

```bash
pip install rerankgate            # zero hard dependencies (BM25-only mode)
pip install "rerankgate[local]"   # + sentence-transformers, numpy (hybrid vectors)
```

## Try it in 30 seconds

```bash
pip install rerankgate
rerankgate demo     # built-in mini corpus: one answered question, one abstention
```

## Quickstart

```python
from rerankgate import RAGPipeline, Document

pipe = RAGPipeline()  # degrades to BM25-only if embeddings aren't installed
pipe.ingest([
    Document(id="rag", text="Retrieval-augmented generation pairs a retriever..."),
    Document(id="bm25", text="BM25 is a classic probabilistic ranking function..."),
])

result = pipe.ask("What is retrieval-augmented generation?")
print(result.verdict)          # "answerable" | "insufficient" | "needs_review"
print(result.gate.reasons)     # e.g. ["PASS"] or ["LOW_COVERAGE", ...]
print(result.gate.explanation) # human-readable why

# Suspected false negative? Override it — the override is recorded in the trace.
result = pipe.ask("...", gate_override=True)

# Optional: run your own generator through the faithfulness check.
result = pipe.ask("...", generator=lambda q, ev: my_llm(q, [c.chunk.text for c in ev]))
# verdict flips to "needs_review" if the answer isn't grounded in the evidence.
```

Every `ask()` returns a full `trace`: per-stage timings, retrieval modes,
retry count, gate features, and whether the run was degraded.

## CLI

```bash
# JSONL corpus: {"id": ..., "text": ..., ...metadata}
rerankgate ingest --input corpus.jsonl --store ./store

rerankgate query --store ./store "What is RAG?"
rerankgate query --store ./store --gate-preset lenient --json "..."
rerankgate query --store ./store --fail-on-insufficient "..."  # exit 3 on insufficient

# Evaluate retrieval + gate on labeled data, then tune the threshold.
# qrels JSONL: {"query": ..., "relevant_ids": [...], "answerable": true/false}
rerankgate eval --store ./store --qrels eval.jsonl
rerankgate eval --store ./store --qrels eval.jsonl --summary  # aggregates only
rerankgate eval --store ./store --qrels eval.jsonl --sweep    # threshold table
rerankgate eval --store ./store --qrels eval.jsonl --sweep --from 0.3 --to 0.8 --step 0.05
```

`rerankgate eval` reports recall@k, MRR (over answerable items), the gate
confusion matrix (precision/recall of PASS vs your labels), and the abstention
rate — use it to pick a threshold/preset instead of trusting the defaults.

`--sweep` runs retrieval once and prints gate precision, gate recall, and
abstention rate for each threshold in the range. Rows that match a preset's
threshold are labelled. It does not recommend a threshold: the trade-off
between answering and abstaining is yours. Two limits: it uses each query's
first-attempt gate score, so rewrite retries are not re-run per threshold
(compare it with `eval --max-retries 0`), and the hard floors (minimum coverage
and top score) stay those of `--gate-preset`, while a real preset also changes
its minimum coverage.

Bad input exits with code 2 and one line on stderr instead of a traceback,
e.g. `rerankgate: corpus.jsonl:3: invalid JSON (Expecting value)`. A missing
`query` in a qrels file and a missing or unreadable `--store` are reported the
same way.

`query` exits 0 by default whatever the verdict. With `--fail-on-insufficient`
it exits 3 when the verdict is `insufficient`, so a script or CI step can stop
there. `needs_review` never fails the run: it only happens when a generator
ran, and the CLI does not run one.

## BEIR datasets

`ingest --beir DIR` reads a BEIR dataset's `corpus.jsonl` (title and text are
joined). `eval --beir DIR [--split test]` reads `queries.jsonl` and
`qrels/{split}.tsv`; a qrels score above 0 counts as relevant, and only queries
with qrels in that split are evaluated. Only the standard library is used.

### SciFact, BM25-only (one run, 2026-11-07)

Run on rerankgate 0.2.0 from source, BM25-only mode, default settings
(`balanced` preset, up to 2 rewrite retries), on the BEIR SciFact test split
(5,183 documents chunked into 22,496 chunks, 300 queries):

```bash
rerankgate ingest --beir scifact --store scifact_store --no-vectors
rerankgate eval --store scifact_store --beir scifact --no-vectors --summary
```

| metric | value |
|---|---|
| recall@1 | 0.4467 |
| recall@3 | 0.5467 |
| recall@5 | 0.5900 |
| recall@10 | 0.6867 |
| MRR | 0.5135 |
| abstention rate | 0.1667 |

How to read these numbers:

- rerankgate's recall@k is the share of queries with at least one relevant
  document in the top k evidence chunks (a hit rate). It is not BEIR's
  recall@k (share of all relevant documents found) and not nDCG@10, so it
  cannot be compared directly with the BEIR leaderboard.
- The evidence is the final output of the pipeline (rerank and any rewrite
  retries included), not a raw BM25 ranking.
- BEIR has no unanswerable queries, so every query is labelled answerable.
  Gate precision is therefore 1.0 by construction and means nothing here. The
  abstention rate is the useful number: the gate held back 50 of 300 queries
  that do have a relevant document in the corpus.
- This is one dataset, one run, BM25-only. Hybrid mode was not measured.

## How the gate works

The sufficiency gate is a fixed weighted heuristic over interpretable features —
top rerank score, query-term coverage, ranking margin, and cross-chunk support —
plus hard floors on coverage and top score. Every decision carries stable
machine-readable reason codes (`PASS`, `LOW_TOP_SCORE`, `LOW_COVERAGE`,
`NO_MARGIN`, `NO_CONSENSUS`, `NO_EVIDENCE`) and a human explanation. Nothing is
learned, so there's nothing to overfit; tune it with the eval CLI.

Presets: `strict` (0.70) · `balanced` (0.55, default) · `lenient` (0.40).

## Design notes

- **Fusion:** Reciprocal Rank Fusion (k=60) — rank-based, no cross-system score
  normalization hacks. Per-system weights available in `PipelineConfig`.
- **Retries:** RM3-style pseudo-relevance feedback expands the query from the
  failed attempt's top docs — no LLM needed. Retries are capped (default 2,
  `max_retries` / `--max-retries`) plus a diminishing-returns early stop: the
  loop always terminates.
- **Abstention > hallucination:** on `insufficient` the pipeline returns
  best-effort evidence with gate reasons so the caller can decide — it never
  silently hands weak context to an LLM.
- **Pluggable:** `EmbeddingBackend`, `Reranker`, and `Judge` are protocols.
  Bring your own embeddings (OpenAI, Cohere…), a cross-encoder, or an
  LLM-as-judge without touching the pipeline.

## Limitations (honest)

- The heuristic gate is tuned for English keyword overlap. Synonym-heavy,
  cross-lingual, or highly abstract queries can under-score — use hybrid vectors
  and/or the `lenient` preset, and calibrate with `rerankgate eval`.
- The default faithfulness judge is token-overlap based: free and instant, but
  gameable by extractive copying. For adversarial settings, plug in `LLMJudge`.
- Default chunking is a sentence-aware character window, not semantic chunking;
  tables and structured text chunk naively.
- `pip install rerankgate[local]` pulls PyTorch (~2GB) via sentence-transformers —
  the price of local dense retrieval. BM25-only mode needs nothing.
- The gate threshold defaults are starting points, not tuned constants — they
  were sanity-checked on a toy corpus, not a benchmark. Calibrate on your data.
- Not thread-safe; one pipeline per thread. At 500K+ vectors, prefer the numpy
  path (installed with `[local]`) over the pure-Python fallback.

## License

MIT — Calas Automations Inc.
