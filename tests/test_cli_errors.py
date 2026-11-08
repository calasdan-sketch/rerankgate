"""CLI input errors: one clean line on stderr, exit 2, no traceback."""

import json

import pytest

from rerankgate.cli import main


def _run(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return exc.value.code, err


def test_ingest_bad_json_line_names_line_number(tmp_path, capsys):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text('{"id": "a", "text": "x"}\n{"id": "b", "text": "y"}\n{oops\n')
    code, err = _run(
        ["ingest", "--input", str(corpus), "--store", str(tmp_path / "s"), "--no-vectors"], capsys
    )
    assert code == 2
    assert f"rerankgate: {corpus}:3: invalid JSON" in err
    assert not (tmp_path / "s").exists()


def test_eval_missing_query_names_line(tmp_path, capsys):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(json.dumps({"id": "a", "text": "alpha beta gamma"}) + "\n")
    store = str(tmp_path / "s")
    assert main(["ingest", "--input", str(corpus), "--store", store, "--no-vectors"]) == 0
    qrels = tmp_path / "q.jsonl"
    qrels.write_text(json.dumps({"query": "alpha"}) + "\n" + json.dumps({"relevant_ids": []}))
    code, err = _run(["eval", "--store", store, "--qrels", str(qrels), "--no-vectors"], capsys)
    assert code == 2
    assert f"{qrels}:2: missing 'query'" in err


def test_query_missing_store_is_one_line(tmp_path, capsys):
    code, err = _run(["query", "--store", str(tmp_path / "nope"), "--no-vectors", "q"], capsys)
    assert code == 2
    assert err.strip().count("\n") == 0
    assert err.startswith("rerankgate: ")


def test_missing_input_file_is_one_line(tmp_path, capsys):
    code, err = _run(
        ["ingest", "--input", str(tmp_path / "x.jsonl"), "--store", str(tmp_path / "s")], capsys
    )
    assert code == 2
    assert err.startswith("rerankgate: ")
