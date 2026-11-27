"""eval --sweep: one pass, per-threshold gate metrics from first-attempt scores."""

import json

from rerankgate.cli import main
from rerankgate.config import PipelineConfig
from rerankgate.metrics import EvalItem, sweep
from rerankgate.pipeline import RAGPipeline

ITEMS = [
    EvalItem("What is the Python programming language?", ["doc-python"], True),
    EvalItem("Rust borrow checker memory safety", ["doc-rust"], True),
    EvalItem("How does reranking improve retrieval-augmented generation?", ["doc-rag"], True),
    EvalItem("garbage collector", ["doc-rust"], True),
    EvalItem("xylophone concerto tickets", [], False),
    EvalItem("best sourdough starter recipe", [], False),
]


def _pipe(docs, max_retries):
    cfg = PipelineConfig(use_vectors=False)
    cfg.retry.max_retries = max_retries
    pipe = RAGPipeline(config=cfg)
    pipe.ingest(docs)
    return pipe


def test_sweep_row_matches_plain_eval_without_retries(docs):
    plain = _pipe(docs, 0).evaluate(ITEMS)
    results = _pipe(docs, 2).evaluate_results(ITEMS)
    rows = {r["threshold"]: r for r in sweep(ITEMS, results, [0.30, 0.55, 0.80])}
    row = rows[0.55]
    assert row["gate_precision"] == plain["gate_precision"]
    assert row["gate_recall"] == plain["gate_recall"]
    assert row["abstention_rate"] == plain["abstention_rate"]
    # mixed fixture: both answerable and abstained verdicts at 0.55
    assert 0 < plain["abstention_rate"] < 1
    # a higher threshold never passes more queries
    assert rows[0.80]["abstention_rate"] >= row["abstention_rate"] >= rows[0.30]["abstention_rate"]


def test_cli_eval_sweep_prints_table_and_footer(docs, tmp_path, capsys):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("\n".join(json.dumps({"id": d.id, "text": d.text}) for d in docs))
    store = str(tmp_path / "s")
    assert main(["ingest", "--input", str(corpus), "--store", store, "--no-vectors"]) == 0
    qrels = tmp_path / "q.jsonl"
    qrels.write_text(
        "\n".join(
            json.dumps(
                {"query": i.query, "relevant_ids": i.relevant_ids, "answerable": i.answerable}
            )
            for i in ITEMS
        )
    )
    capsys.readouterr()
    rc = main(["eval", "--store", store, "--qrels", str(qrels), "--no-vectors", "--sweep"])
    assert rc == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln[:4] in ("0.30", "0.55", "0.80")]
    assert len(lines) == 3
    assert "balanced" in next(ln for ln in lines if ln.startswith("0.55"))
    assert "sweep uses first-attempt gate scores; retries not re-run per threshold" in out
    assert "recommended" not in out.lower()
