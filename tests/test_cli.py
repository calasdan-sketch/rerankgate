"""CLI end-to-end: ingest -> query -> eval."""

import json
import os

import pytest

from rerankgate.cli import main

CORPUS = [
    {
        "id": "c1",
        "text": "Retrieval-augmented generation pairs a retriever with a generator. " * 8,
        "title": "RAG",
    },
    {
        "id": "c2",
        "text": "Sourdough bread needs a starter, flour, water, and patience. " * 8,
        "title": "Bread",
    },
]


@pytest.fixture
def store(tmp_path):
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text("\n".join(json.dumps(d) for d in CORPUS))
    store_dir = str(tmp_path / "store")
    rc = main(["ingest", "--input", str(corpus_file), "--store", store_dir, "--no-vectors"])
    assert rc == 0
    assert os.path.exists(os.path.join(store_dir, "chunks.jsonl"))
    return store_dir


def test_cli_query_answerable(store, capsys):
    rc = main(
        ["query", "--store", store, "--no-vectors", "What is retrieval-augmented generation?"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "verdict:  answerable" in out
    assert "gate:" in out


def test_cli_query_json(store, capsys):
    rc = main(
        [
            "query",
            "--store",
            store,
            "--no-vectors",
            "--json",
            "What is retrieval-augmented generation?",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "answerable"
    assert payload["evidence"]


def test_cli_query_abstains_off_topic(store, capsys):
    rc = main(
        [
            "query",
            "--store",
            store,
            "--no-vectors",
            "--gate-preset",
            "strict",
            "xylophone concerto tickets",
        ]
    )
    assert rc == 0
    assert "verdict:  insufficient" in capsys.readouterr().out


def test_cli_eval(store, tmp_path, capsys):
    qrels = tmp_path / "qrels.jsonl"
    qrels.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query": "What is retrieval-augmented generation?",
                        "relevant_ids": ["c1"],
                        "answerable": True,
                    }
                ),
                json.dumps(
                    {"query": "xylophone concerto tickets", "relevant_ids": [], "answerable": False}
                ),
            ]
        )
    )
    rc = main(["eval", "--store", store, "--no-vectors", "--qrels", str(qrels)])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["n"] == 2
    assert "recall_at_k" in report
    assert "gate_precision" in report
    assert "abstention_rate" in report


def test_cli_query_fail_on_insufficient_exits_3(store, capsys):
    argv = ["query", "--store", store, "--no-vectors", "--gate-preset", "strict"]
    assert main([*argv, "--fail-on-insufficient", "xylophone concerto tickets"]) == 3
    assert main([*argv, "xylophone concerto tickets"]) == 0
    assert main([*argv, "--fail-on-insufficient", "--json", "xylophone concerto tickets"]) == 3


def test_cli_query_fail_on_insufficient_passes_answerable(store):
    argv = ["query", "--store", store, "--no-vectors", "--fail-on-insufficient"]
    assert main([*argv, "What is retrieval-augmented generation?"]) == 0


def test_demo_shows_an_answer_and_an_abstention(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "verdict:  answerable" in out
    assert "verdict:  insufficient" in out
    assert "no files were written" in out


def test_python_dash_m_works():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "rerankgate", "--version"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "rerankgate" in r.stdout


def test_cli_does_not_dump_python_warning_when_embeddings_missing(tmp_path, capsys):
    """Without the [local] extra the CLI already says "BM25-only" itself; a raw
    Python UserWarning with a source line on top of that is noise."""
    import warnings

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text("\n".join(json.dumps(d) for d in CORPUS))
    store_dir = str(tmp_path / "store")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert main(["ingest", "--input", str(corpus_file), "--store", store_dir]) == 0
        assert main(["query", "--store", store_dir, "What is retrieval-augmented generation?"]) == 0
    assert not [w for w in caught if "embeddings unavailable" in str(w.message)]


def test_cli_ingest_non_string_text_is_a_clean_error(tmp_path, capsys):
    f = tmp_path / "c.jsonl"
    f.write_text('{"id": "x", "text": 123}\n')
    with pytest.raises(SystemExit) as e:
        main(["ingest", "--input", str(f), "--store", str(tmp_path / "s"), "--no-vectors"])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "c.jsonl:1" in err and "text" in err


def test_cli_negative_max_retries_is_a_usage_error(store, capsys):
    with pytest.raises(SystemExit) as e:
        main(["query", "--store", store, "--no-vectors", "--max-retries", "-1", "rag"])
    assert e.value.code == 2


@pytest.mark.parametrize(
    "line",
    ['{"query": 5}', '{"query": "x", "relevant_ids": "c1"}', '{"query": "x", "relevant_ids": [1]}'],
)
def test_cli_qrels_wrong_types_are_a_clean_error(store, tmp_path, capsys, line):
    q = tmp_path / "q.jsonl"
    q.write_text(line + "\n")
    with pytest.raises(SystemExit) as e:
        main(["eval", "--store", store, "--no-vectors", "--qrels", str(q)])
    assert e.value.code == 2
    assert "q.jsonl:1" in capsys.readouterr().err
