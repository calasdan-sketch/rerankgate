"""BEIR-format input: ingest --beir DIR and eval --beir DIR [--split]."""

import json

from rerankgate.cli import main


def _beir(tmp_path):
    d = tmp_path / "beir"
    (d / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "d1", "title": "Sourdough", "text": "A starter of flour and water ferments."},
        {"_id": "d2", "title": "Rust", "text": "The borrow checker enforces memory safety."},
        {"_id": "d3", "title": "", "text": "BM25 is a probabilistic ranking function."},
    ]
    (d / "corpus.jsonl").write_text("\n".join(json.dumps(c) for c in corpus))
    queries = [
        {"_id": "q1", "text": "sourdough starter flour"},
        {"_id": "q2", "text": "borrow checker memory safety"},
        {"_id": "q3", "text": "probabilistic ranking BM25"},
        {"_id": "q9", "text": "query with no qrels in this split"},
    ]
    (d / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    (d / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\nq2\td3\t0\nq3\td3\t2\n"
    )
    (d / "qrels" / "dev.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n")
    return d


def test_beir_ingest_and_eval(tmp_path, capsys):
    d = _beir(tmp_path)
    store = str(tmp_path / "store")
    assert main(["ingest", "--beir", str(d), "--store", store, "--no-vectors"]) == 0
    chunks = (tmp_path / "store" / "chunks.jsonl").read_text()
    assert "Sourdough" in chunks and "flour and water" in chunks  # title joined with text
    capsys.readouterr()
    assert main(["eval", "--store", store, "--beir", str(d), "--no-vectors", "--summary"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["n"] == 3  # q9 has no qrels in the test split
    assert rep["recall_at_k"]["1"] == 1.0
    assert rep["mrr"] == 1.0

    assert main(["eval", "--store", store, "--beir", str(d), "--split", "dev", "--summary"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 1


def test_beir_needs_input_or_beir(tmp_path, capsys):
    try:
        main(["ingest", "--store", str(tmp_path / "s")])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected exit 2")
