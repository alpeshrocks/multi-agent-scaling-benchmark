from __future__ import annotations

from pathlib import Path

import pytest

from agentscale.analysis import (
    boot_ci,
    config_stats,
    debate_spread,
    expected_vote,
    leader_spread,
    paired_diffs,
    pipeline_spread,
    review_spread,
    tool_spread,
)
from agentscale.runner import load_rows, suite


def test_expected_vote_averages_every_subset() -> None:
    answers: list[int | None] = [1, 1, 2]
    assert expected_vote(answers, 1, 1) == pytest.approx(2 / 3)
    # pairs: (1,1)->1, (1,2)->0.5, (1,2)->0.5
    assert expected_vote(answers, 1, 2) == pytest.approx(2 / 3)
    assert expected_vote(answers, 1, 3) == 1.0


def test_boot_ci_brackets_the_mean() -> None:
    vals = [0.0, 1.0] * 20
    lo, hi = boot_ci(vals)
    assert lo < 0.5 < hi
    assert boot_ci([1.0] * 5) == (1.0, 1.0)
    assert boot_ci([]) == (0.0, 0.0)


def test_config_stats_cover_every_topology(results_dir: Path) -> None:
    rows = load_rows(results_dir / "raw" / "s.jsonl")
    stats = config_stats(rows)
    topologies = {(s.family, s.topology) for s in stats}
    assert ("split", "leader") in topologies and ("chain", "pipeline") in topologies
    assert ("arith", "debate") in topologies and ("tool", "team") in topologies
    for s in stats:
        assert 0.0 <= s.lo <= s.accuracy <= s.hi <= 1.0
        assert s.n_items == 3 and s.tokens > 0


def test_vote_cost_scales_with_n(results_dir: Path) -> None:
    rows = load_rows(results_dir / "raw" / "s.jsonl")
    votes = {
        s.n_agents: s for s in config_stats(rows) if (s.family, s.topology) == ("split", "vote")
    }
    assert votes[3].tokens == pytest.approx(3 * votes[1].tokens)


def test_paired_diffs_pick_a_vote_reference(results_dir: Path) -> None:
    diffs = paired_diffs(load_rows(results_dir / "raw" / "s.jsonl"))
    leaders = [d for d in diffs if d.topology == "leader"]
    assert {d.against.split("@")[0] for d in leaders} == {"single agent", "vote"}
    assert all(-1.0 <= d.lo <= d.diff <= d.hi <= 1.0 for d in diffs)


def test_spread_summaries_count_episodes(results_dir: Path) -> None:
    rows = load_rows(results_dir / "raw" / "s.jsonl")
    items = {it.id: it for f in ("split", "chain") for it in suite(f, 3)}
    pipe = pipeline_spread(rows, items)
    assert sum(v["episodes"] for v in pipe.values()) == 9
    lead = leader_spread(rows, items)
    for v in lead.values():
        assert v["episodes"] == 3
    deb = debate_spread(rows)
    assert sum(sum(v.values()) for k, v in deb.items() if "copied" not in k) > 0
    assert review_spread(rows)
    assert tool_spread(rows)
