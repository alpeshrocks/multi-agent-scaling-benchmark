"""Offline demo: replay recorded episodes from results/raw and show where an error entered
and how it travelled between agents. No model is called."""

from __future__ import annotations

from pathlib import Path

from agentscale.analysis import config_stats
from agentscale.parse import format_state
from agentscale.report import pivot
from agentscale.runner import Row, load_rows, suite
from agentscale.tasks import Item, segment


def _short(text: str, width: int = 110) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _pick(rows: list[Row], kind: str, n: int, item_id: str) -> Row | None:
    """Prefer an episode where the multi-agent version failed but the single agent did not,
    because that is where the transcript shows an error being introduced or spread."""
    cands = [r for r in rows if r.kind == kind and r.n_agents == n]
    if item_id:
        cands = [r for r in cands if r.item_id == item_id]
    singles = {r.item_id: r for r in rows if r.kind == "single"}
    for r in sorted(cands, key=lambda r: r.item_id):
        s = singles.get(r.item_id)
        if r.answer != r.gold and s is not None and s.answer == s.gold:
            return r
    return sorted(cands, key=lambda r: r.item_id)[0] if cands else None


def _chain(row: Row, item: Item) -> list[str]:
    out = [
        f"Handoff pipeline, {row.n_agents} agents, item {row.item_id} (model {row.model})",
        f"Start: {format_state(item.start)}; asked about {item.target}; right answer {item.answer}",
    ]
    for c, (start, steps) in zip(row.calls, segment(item.steps, row.n_agents), strict=True):
        gold = item.checkpoints[start + len(steps) - 1]
        got = format_state(c.state) if c.state else "unreadable"
        mark = "ok" if c.state == gold else f"WRONG (should be {format_state(gold)})"
        out.append(f"  {c.agent} steps {start + 1}-{start + len(steps)}: hands over {got}  {mark}")
    out.append(f"  final answer {row.answer}, right answer {row.gold}")
    return out


def _debate(row: Row, rows: list[Row]) -> list[str]:
    first = {r.sample: r for r in rows if r.item_id == row.item_id and r.kind == "sample"}
    out = [f"Debate, {row.n_agents} agents, item {row.item_id}; right answer {row.gold}"]
    for j, c in enumerate(row.calls):
        r1 = first.get(j)
        out.append(f"  {c.agent}: round 1 said {r1.answer if r1 else '?'}, round 2 says {c.value}")
        out.append(f"     {_short(c.output)}")
    out.append(f"  majority after round 2: {row.answer}")
    return out


def replay(results: Path, item_id: str = "") -> str:
    rows = [
        r
        for p in sorted((results / "raw").glob("*.jsonl"))
        if ".dev" not in p.name
        for r in load_rows(p)
    ]
    if not rows:
        return "No recorded rows in results/raw. Run `make results` first."
    lines = ["Offline replay of recorded episodes. No model is called.", ""]
    model = sorted({r.model for r in rows})[0]
    mine = [r for r in rows if r.model == model]
    chain_items = {it.id: it for it in suite("chain", 200)}
    pipe = _pick(mine, "pipeline", 4, item_id)
    if pipe is not None and pipe.item_id in chain_items:
        lines += [*_chain(pipe, chain_items[pipe.item_id]), ""]
    deb = _pick(mine, "debate", 4, item_id) or _pick(mine, "debate", 2, item_id)
    if deb is not None:
        lines += [*_debate(deb, mine), ""]
    lines += ["Accuracy by number of agents (all recorded rows):", "", *pivot(config_stats(rows))]
    return "\n".join(lines)
