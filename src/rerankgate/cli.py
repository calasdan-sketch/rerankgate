"""rerankgate CLI: ingest | query | eval."""

from __future__ import annotations

import argparse
import json
import sys

from rerankgate.config import GateConfig, PipelineConfig
from rerankgate.documents import Document
from rerankgate.metrics import EvalItem, sweep
from rerankgate.pipeline import RAGPipeline


def _die(msg: str) -> None:
    print(f"rerankgate: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _read_jsonl(path: str) -> list[tuple[int, dict]]:
    """Return (line_no, object) pairs; bad input exits 2 with one clean line."""
    rows: list[tuple[int, dict]] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    _die(f"{path}:{line_no}: invalid JSON ({exc.msg})")
                if not isinstance(obj, dict):
                    _die(f"{path}:{line_no}: expected a JSON object")
                rows.append((line_no, obj))
    except (OSError, UnicodeDecodeError) as exc:
        _die(f"cannot read {path}: {exc}")
    return rows


def _pipeline_for(args: argparse.Namespace, *, for_ingest: bool = False) -> RAGPipeline:
    cfg = PipelineConfig()
    if args.gate_preset:
        cfg.gate_preset = args.gate_preset
    if args.max_retries is not None:
        cfg.retry.max_retries = args.max_retries
    if args.no_vectors:
        cfg.use_vectors = False
    if for_ingest:
        return RAGPipeline(config=cfg)
    try:
        return RAGPipeline.load(args.store, config=cfg)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        _die(f"cannot load store {args.store!r}: {exc}")


def cmd_ingest(args: argparse.Namespace) -> int:
    docs: list[Document] = []
    for line_no, obj in _read_jsonl(args.input):
        text = obj.get("text", "")
        meta = {k: v for k, v in obj.items() if k not in ("id", "text")}
        docs.append(Document(id=str(obj.get("id", f"doc-{line_no - 1}")), text=text, metadata=meta))
    pipe = _pipeline_for(args, for_ingest=True)
    n_chunks = pipe.ingest(docs)
    pipe.save(args.store)
    print(f"ingested {len(docs)} documents -> {n_chunks} chunks -> {args.store}")
    if pipe.degraded_reason:
        print("note: BM25-only mode (no embeddings installed)")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    pipe = _pipeline_for(args)
    result = pipe.ask(args.query)
    out = result.to_dict()
    # needs_review only happens when a generator ran, which the CLI never does,
    # so only `insufficient` fails the run.
    rc = 3 if args.fail_on_insufficient and out["verdict"] == "insufficient" else 0
    if args.json:
        print(json.dumps(out, indent=2))
        return rc
    print(f"verdict:  {out['verdict']}")
    print(
        f"gate:     {'PASS' if out['gate']['passed'] else 'FAIL'} "
        f"(score {out['gate']['score']} vs threshold {out['gate']['threshold']})"
    )
    print(f"reasons:  {', '.join(out['gate']['reasons'])}")
    print(
        f"attempts: {out['trace']['attempts']}  "
        f"modes: {','.join(out['trace']['modes'])}  "
        f"total: {out['trace']['total_ms']}ms"
    )
    if out["trace"]["degraded"]:
        print("degraded: BM25-only (embeddings unavailable)")
    print("evidence:")
    for ev in out["evidence"][:10]:
        snippet = ev["text"][:120].replace("\n", " ")
        print(f"  [{ev['score']:.3f}] {ev['chunk_id']}: {snippet}...")
    return rc


def cmd_eval(args: argparse.Namespace) -> int:
    pipe = _pipeline_for(args)
    items: list[EvalItem] = []
    for line_no, obj in _read_jsonl(args.qrels):
        if "query" not in obj:
            _die(f"{args.qrels}:{line_no}: missing 'query'")
        items.append(
            EvalItem(
                query=obj["query"],
                relevant_ids=list(obj.get("relevant_ids", [])),
                answerable=bool(obj.get("answerable", True)),
            )
        )
    if args.sweep:
        return _print_sweep(args, items, pipe.evaluate_results(items))
    report = pipe.evaluate(items)
    if args.summary:
        report = {k: v for k, v in report.items() if k != "per_query"}
    print(json.dumps(report, indent=2))
    return 0


def _print_sweep(args: argparse.Namespace, items: list[EvalItem], results: list[dict]) -> int:
    if args.step <= 0 or args.sweep_from > args.sweep_to:
        _die("--sweep needs --step > 0 and --from <= --to")
    n = int((args.sweep_to - args.sweep_from) / args.step + 1e-9) + 1
    thresholds = [round(args.sweep_from + i * args.step, 4) for i in range(n)]
    presets = {GateConfig().preset(p).threshold: p for p in ("strict", "balanced", "lenient")}
    print("threshold  gate_precision  gate_recall  abstention_rate  preset")
    for row in sweep(items, results, thresholds):
        print(
            f"{row['threshold']:.2f}       {row['gate_precision']:<15.4f} "
            f"{row['gate_recall']:<12.4f} {row['abstention_rate']:<16.4f} "
            f"{presets.get(row['threshold'], '')}"
        )
    print(
        f"\n{len(items)} queries; hard floors from --gate-preset "
        f"{args.gate_preset or 'balanced'}.\n"
        "sweep uses first-attempt gate scores; retries not re-run per threshold"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    import rerankgate

    p = argparse.ArgumentParser(prog="rerankgate", description="Agentic RAG quality gate")
    p.add_argument("--version", action="version", version=f"%(prog)s {rerankgate.__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def _common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--gate-preset", choices=["strict", "balanced", "lenient"], default=None)
        sp.add_argument("--max-retries", type=int, default=None)
        sp.add_argument("--no-vectors", action="store_true", help="force BM25-only mode")

    pi = sub.add_parser("ingest", help="ingest a JSONL corpus into a store")
    pi.add_argument("--input", required=True, help="JSONL with {id, text, ...metadata}")
    pi.add_argument("--store", required=True, help="output store directory")
    _common(pi)
    pi.set_defaults(func=cmd_ingest)

    pq = sub.add_parser("query", help="ask a question against a store")
    pq.add_argument("--store", required=True)
    pq.add_argument("query")
    pq.add_argument("--json", action="store_true")
    pq.add_argument(
        "--fail-on-insufficient",
        action="store_true",
        help="exit 3 when the verdict is insufficient (default: always exit 0)",
    )
    _common(pq)
    pq.set_defaults(func=cmd_query)

    pe = sub.add_parser("eval", help="evaluate retrieval + gate on labeled qrels")
    pe.add_argument("--store", required=True)
    pe.add_argument("--qrels", required=True, help="JSONL with {query, relevant_ids, answerable}")
    pe.add_argument(
        "--summary",
        action="store_true",
        help="print aggregate metrics only, without the per-query detail",
    )
    pe.add_argument(
        "--sweep",
        action="store_true",
        help="print gate precision/recall/abstention per threshold from one pass",
    )
    pe.add_argument("--from", dest="sweep_from", type=float, default=0.30)
    pe.add_argument("--to", dest="sweep_to", type=float, default=0.80)
    pe.add_argument("--step", type=float, default=0.05)
    _common(pe)
    pe.set_defaults(func=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    # Windows pipes/redirects default to cp1252, which can't encode gate
    # explanations or corpus text; emit UTF-8 instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
