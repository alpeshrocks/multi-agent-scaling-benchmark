from __future__ import annotations

import json
from pathlib import Path

from agentscale.runner import PLAN, jobs_for, load_rows, pending, run_chunk, suite, write_manifest
from agentscale.scripted import scripted_agent


def test_jobs_are_item_major_with_prerequisites_first() -> None:
    jobs = jobs_for(suite("arith", 1)[0], PLAN)
    kinds = [j.kind for j in jobs]
    assert kinds.index("single") < kinds.index("review")
    assert max(i for i, k in enumerate(kinds) if k == "sample") < kinds.index("debate")


def test_run_is_resumable_and_stops_at_time_limit(tmp_path: Path) -> None:
    out = tmp_path / "rows.jsonl"
    ticks = iter(range(1000))
    stats = run_chunk(
        scripted_agent(0.2), ["split", "chain"], 2, out, max_seconds=5, clock=lambda: next(ticks)
    )
    assert stats["ran"] > 0 and stats["left"] > 0
    partial = load_rows(out)
    stats2 = run_chunk(scripted_agent(0.2), ["split", "chain"], 2, out, max_seconds=60)
    assert stats2["left"] == 0 and stats2["ran"] == stats["left"]
    rows = load_rows(out)
    assert len({r.key for r in rows}) == len(rows)
    assert rows[: len(partial)] == partial
    assert run_chunk(scripted_agent(0.2), ["split", "chain"], 2, out, max_seconds=60)["ran"] == 0


def test_families_are_interleaved() -> None:
    order = [
        item.family for item, _ in pending("m", ["split", "chain"], 2, Path("/nonexistent"), PLAN)
    ]
    first_chain = order.index("chain")
    assert "split" in order[first_chain:]


def test_dev_items_are_distinct_from_test_items() -> None:
    dev = suite("chain", 3, dev=True)
    test = suite("chain", 3)
    assert all("-dev-" in it.id for it in dev)
    assert {it.steps for it in dev}.isdisjoint({it.steps for it in test})


def test_manifest_records_labels(tmp_path: Path) -> None:
    write_manifest(tmp_path / "m.json", ["split"], 2)
    data = json.loads((tmp_path / "m.json").read_text())
    assert data["n_per_family"] == 2
    assert [x["answer"] for x in data["items"]["split"]] == [it.answer for it in suite("split", 2)]
