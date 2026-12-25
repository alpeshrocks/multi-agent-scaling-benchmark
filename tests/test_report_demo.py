from __future__ import annotations

import json
from pathlib import Path

from agentscale.cli import raw_path
from agentscale.demo import replay
from agentscale.report import END, START, build_report
from agentscale.runner import run_chunk, write_manifest
from agentscale.scripted import scripted_agent


def _readme(tmp: Path) -> Path:
    p = tmp / "README.md"
    p.write_text(f"intro\n{START}\nold table\n{END}\nafter\n")
    return p


def test_report_on_a_complete_run(results_dir: Path) -> None:
    readme = _readme(results_dir)
    text = build_report(results_dir, readme)
    assert "complete run" in text
    body = readme.read_text()
    assert "old table" not in body and "| scripted-0.3 | split | leader + workers |" in body
    assert body.startswith("intro") and body.endswith("after\n")
    summary = json.loads((results_dir / "summary.json").read_text())
    assert summary["configs"] and summary["paired"]
    assert "## How errors spread" in (results_dir / "RESULTS.md").read_text()


def test_report_on_a_partial_run(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    write_manifest(tmp_path / "manifest.json", ["split", "chain"], 4)
    ticks = iter(range(1000))
    run_chunk(
        scripted_agent(0.3),
        ["split", "chain"],
        4,
        tmp_path / "raw" / "p.jsonl",
        max_seconds=12,
        clock=lambda: next(ticks),
    )
    readme = _readme(tmp_path)
    text = build_report(tmp_path, readme)
    assert "partial run" in text
    assert "partial run" in readme.read_text()


def test_report_ignores_dev_rows(results_dir: Path) -> None:
    (results_dir / "raw" / "x.dev.jsonl").write_text("not json at all\n")
    assert "rows" in build_report(results_dir)


def test_demo_replays_recorded_rows(results_dir: Path) -> None:
    text = replay(results_dir)
    assert "No model is called" in text
    assert "Handoff pipeline, 4 agents" in text and "Debate" in text
    assert "Accuracy by number of agents" in text


def test_demo_without_rows(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    assert "make results" in replay(tmp_path)


def test_raw_path_names() -> None:
    assert raw_path("llama3.2:latest").name == "llama3.2.jsonl"
    assert raw_path("qwen2.5-coder:latest", dev=True).name == "qwen2.5-coder.dev.jsonl"
