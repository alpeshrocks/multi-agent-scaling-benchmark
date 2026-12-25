"""Command line: run a chunk of the study, rebuild the report, or replay the offline demo."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from agentscale.llm import OllamaModel
from agentscale.runner import run_chunk, write_manifest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def raw_path(model: str, *, dev: bool = False) -> Path:
    tag = model.replace(":latest", "").replace(":", "-").replace("/", "-")
    return RESULTS / "raw" / f"{tag}{'.dev' if dev else ''}.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentscale")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one resumable chunk against a local Ollama model")
    r.add_argument("--model", required=True)
    r.add_argument("--families", default="split,chain")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--max-seconds", type=float, default=420)
    r.add_argument("--dev", action="store_true", help="development items, kept out of the report")
    sub.add_parser("report", help="rebuild results/summary.json, RESULTS.md and the README table")
    d = sub.add_parser("demo", help="offline: replay recorded episodes and print the summary")
    d.add_argument("--item", default="")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if a.cmd == "run":
        families = [f for f in a.families.split(",") if f]
        out = raw_path(a.model, dev=a.dev)
        if not a.dev:
            write_manifest(RESULTS / "manifest.json", families, a.n)
        stats = run_chunk(
            OllamaModel(a.model), families, a.n, out, max_seconds=a.max_seconds, dev=a.dev
        )
        print(json.dumps({"out": str(out.relative_to(ROOT)), **stats}))
        return 0
    if a.cmd == "report":
        from agentscale.report import build_report

        print(build_report(RESULTS, ROOT / "README.md"))
        return 0
    from agentscale.demo import replay

    print(replay(RESULTS, a.item))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
