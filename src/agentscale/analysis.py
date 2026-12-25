"""Turn raw rows into per-configuration accuracy, cost and error-spread numbers.

Accuracy is a mean of per-item credit in [0, 1] (vote ties give fractional credit), so the
intervals are percentile bootstrap intervals over items rather than binomial ones."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from statistics import mean

from agentscale.runner import Row
from agentscale.tasks import Item, shard
from agentscale.topologies import vote_credit

LABELS = {
    "single": "single agent",
    "vote": "self-consistency vote",
    "debate": "debate, 2 rounds",
    "review": "review pipeline",
    "pipeline": "handoff pipeline",
    "leader": "leader + workers",
    "team": "planner + workers",
}
GOOD_PARSE = {"tag", "state", "vote", "last-stage"}


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    credit: float
    calls: float
    tokens: float
    parse_ok: float


@dataclass(frozen=True)
class ConfigStat:
    model: str
    family: str
    topology: str
    n_agents: int
    n_items: int
    accuracy: float
    lo: float
    hi: float
    calls: float
    tokens: float
    acc_per_1k: float
    parse_fail: float


def boot_ci(values: list[float], iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def expected_vote(answers: list[int | None], gold: int, k: int) -> float:
    """Average vote credit over every subset of k samples: the unbiased estimate of vote@k
    from a larger pool, with less noise than using only the first k samples."""
    subsets = list(combinations(answers, k))
    return sum(vote_credit(list(s), gold) for s in subsets) / len(subsets)


def _index(rows: list[Row]) -> dict[tuple[str, str, str], dict[tuple[str, int, int], Row]]:
    by: dict[tuple[str, str, str], dict[tuple[str, int, int], Row]] = defaultdict(dict)
    for r in rows:
        by[(r.model, r.family, r.item_id)][(r.kind, r.n_agents, r.sample)] = r
    return by


def item_scores(rows: list[Row]) -> dict[tuple[str, str, str, int], list[ItemScore]]:
    """Per configuration, one score per item that has every row the configuration needs."""
    out: dict[tuple[str, str, str, int], list[ItemScore]] = defaultdict(list)
    for (model, family, item_id), got in sorted(_index(rows).items()):
        single = got.get(("single", 1, -1))
        samples = sorted(
            (r for (k, _, _), r in got.items() if k == "sample"), key=lambda r: r.sample
        )
        if single is not None:
            ok = float(single.how in GOOD_PARSE)
            out[(model, family, "single", 1)].append(
                ItemScore(
                    item_id,
                    float(single.answer == single.gold),
                    len(single.calls),
                    single.tokens,
                    ok,
                )
            )
        if samples:
            gold = samples[0].gold
            answers = [r.answer for r in samples]
            per_tok = mean(r.tokens for r in samples)
            per_call = mean(len(r.calls) for r in samples)
            ok = mean(float(r.how in GOOD_PARSE) for r in samples)
            for k in range(1, len(samples) + 1):
                out[(model, family, "vote", k)].append(
                    ItemScore(
                        item_id, expected_vote(answers, gold, k), k * per_call, k * per_tok, ok
                    )
                )
        for (kind, n, _), r in got.items():
            if kind == "debate":
                first = [s for s in samples if s.sample < n]
                if len(first) < n:
                    continue
                round2 = [c.value for c in r.calls]
                out[(model, family, "debate", n)].append(
                    ItemScore(
                        item_id,
                        vote_credit(round2, r.gold),
                        len(r.calls) + sum(len(s.calls) for s in first),
                        r.tokens + sum(s.tokens for s in first),
                        mean(float(c.value is not None) for c in r.calls),
                    )
                )
            elif kind == "review" and single is not None:
                tokens, calls = float(single.tokens), float(len(single.calls))
                for stage, c in enumerate(r.calls, start=2):
                    tokens += c.prompt_tokens + c.output_tokens
                    calls += 1
                    out[(model, family, "review", stage)].append(
                        ItemScore(
                            item_id,
                            float(c.value == r.gold),
                            calls,
                            tokens,
                            float(c.value is not None),
                        )
                    )
            elif kind in ("pipeline", "leader", "team"):
                out[(model, family, kind, n)].append(
                    ItemScore(
                        item_id,
                        float(r.answer == r.gold),
                        len(r.calls),
                        r.tokens,
                        float(r.how in GOOD_PARSE),
                    )
                )
    return out


def config_stats(rows: list[Row]) -> list[ConfigStat]:
    stats = []
    for (model, family, topo, n), scores in sorted(item_scores(rows).items()):
        credits = [s.credit for s in scores]
        lo, hi = boot_ci(credits)
        acc = mean(credits)
        tokens = mean(s.tokens for s in scores)
        stats.append(
            ConfigStat(
                model,
                family,
                topo,
                n,
                len(scores),
                acc,
                lo,
                hi,
                mean(s.calls for s in scores),
                tokens,
                acc / (tokens / 1000) if tokens else 0.0,
                1 - mean(s.parse_ok for s in scores),
            )
        )
    return stats


@dataclass(frozen=True)
class Diff:
    model: str
    family: str
    topology: str
    n_agents: int
    against: str
    n_items: int
    diff: float
    lo: float
    hi: float
    tokens_ratio: float


def paired_diffs(rows: list[Row]) -> list[Diff]:
    """Each multi-agent configuration against the single agent and against the vote whose
    token cost is closest, on the items both have."""
    scores = item_scores(rows)
    out = []
    for (model, family, topo, n), mine in sorted(scores.items()):
        if topo in ("single", "vote") and n == 1:
            continue
        refs: list[tuple[str, list[ItemScore]]] = [
            ("single agent", scores.get((model, family, "single", 1), []))
        ]
        if topo != "vote":
            votes = [
                (k, s) for (m, f, t, k), s in scores.items() if (m, f, t) == (model, family, "vote")
            ]
            if votes:
                my_tok = mean(s.tokens for s in mine)
                k, best = min(votes, key=lambda kv: abs(mean(s.tokens for s in kv[1]) - my_tok))
                refs.append((f"vote@{k}", best))
        for name, ref in refs:
            ref_by = {s.item_id: s for s in ref}
            pairs = [(s, ref_by[s.item_id]) for s in mine if s.item_id in ref_by]
            if not pairs:
                continue
            d = [a.credit - b.credit for a, b in pairs]
            lo, hi = boot_ci(d, seed=1)
            ratio = mean(a.tokens for a, _ in pairs) / max(1.0, mean(b.tokens for _, b in pairs))
            out.append(Diff(model, family, topo, n, name, len(pairs), mean(d), lo, hi, ratio))
    return out


def debate_spread(rows: list[Row]) -> dict[str, dict[str, int]]:
    """How answers move between rounds: kept, fixed by peers, or broken by peers. A broken
    answer that equals a peer's wrong first-round answer counts as copied."""
    idx = _index(rows)
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for (model, family, _), got in idx.items():
        for (kind, n, _), r in got.items():
            if kind != "debate":
                continue
            first = {s.sample: s.answer for (k, _, _), s in got.items() if k == "sample"}
            key = f"{model} {family} N={n}"
            for j, c in enumerate(r.calls):
                before, after = first.get(j), c.value
                peers = {first.get(i) for i in range(n) if i != j}
                was, now = before == r.gold, after == r.gold
                if was and now:
                    out[key]["right->right"] += 1
                elif not was and now:
                    out[key]["wrong->right"] += 1
                elif was and not now:
                    out[key]["right->wrong"] += 1
                    if after in peers:
                        out[key]["right->wrong, copied a peer"] += 1
                else:
                    out[key]["wrong->wrong"] += 1
                    if after != before and after in peers:
                        out[key]["wrong->other wrong, copied a peer"] += 1
    return {k: dict(v) for k, v in out.items()}


def review_spread(rows: list[Row]) -> dict[str, dict[str, int]]:
    idx = _index(rows)
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for (model, family, _), got in idx.items():
        single, rev = got.get(("single", 1, -1)), None
        for (kind, _, _), r in got.items():
            if kind == "review":
                rev = r
        if single is None or rev is None:
            continue
        prev = single.answer
        for stage, c in enumerate(rev.calls, start=2):
            was, now = prev == rev.gold, c.value == rev.gold
            label = {
                (True, True): "kept right",
                (False, True): "fixed",
                (True, False): "broke",
                (False, False): "stayed wrong",
            }[(was, now)]
            out[f"{model} {family} stage {stage}"][label] += 1
            prev = c.value
    return {k: dict(v) for k, v in out.items()}


def pipeline_spread(rows: list[Row], items: dict[str, Item]) -> dict[str, dict[str, int]]:
    """For each failed handoff pipeline, find the first agent whose handed-over state was
    wrong, and whether any later agent recovered the right state."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.kind != "pipeline" or r.item_id not in items:
            continue
        item = items[r.item_id]
        key = f"{r.model} N={r.n_agents}"
        size, extra = divmod(len(item.steps), r.n_agents)
        end, first_bad, recovered = 0, None, False
        for i, c in enumerate(r.calls):
            end += size + (1 if i < extra else 0)
            gold = item.checkpoints[end - 1]
            ok = c.state == gold
            if c.state is None:
                out[key]["handoffs unreadable"] += 1
            if not ok and first_bad is None:
                first_bad = i + 1
            elif ok and first_bad is not None:
                recovered = True
        out[key]["episodes"] += 1
        if first_bad is None:
            out[key]["all handoffs right"] += 1
        else:
            out[key][f"first wrong at agent {first_bad}"] += 1
            if recovered:
                out[key]["recovered later"] += 1
    return {k: dict(v) for k, v in out.items()}


def leader_spread(rows: list[Row], items: dict[str, Item]) -> dict[str, dict[str, int]]:
    """Blame for leader + workers failures: a worker reported a wrong subtotal, or the
    leader added correct reports wrongly, or both."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.kind != "leader" or r.item_id not in items:
            continue
        item = items[r.item_id]
        parts = shard(item.facts, r.n_agents)
        truth = [
            sum(int(f.split()[3]) for f in p if f.endswith(f"of {item.target}.")) for p in parts
        ]
        workers = [c for c in r.calls if c.role == "worker"]
        worker_ok = all(c.value == t for c, t in zip(workers, truth, strict=True))
        reported = [c.value for c in workers]
        leader_faithful = None not in reported and r.answer == sum(
            v for v in reported if v is not None
        )
        key = f"{r.model} N={r.n_agents}"
        out[key]["episodes"] += 1
        out[key]["wrong worker subtotals"] += sum(
            c.value != t for c, t in zip(workers, truth, strict=True)
        )
        out[key]["worker reports"] += len(workers)
        if r.answer == r.gold:
            out[key]["correct"] += 1
        elif worker_ok:
            out[key]["workers right, leader wrong"] += 1
        elif leader_faithful:
            out[key]["worker wrong, leader added faithfully"] += 1
        else:
            out[key]["worker wrong and leader wrong"] += 1
    return {k: dict(v) for k, v in out.items()}


def tool_spread(rows: list[Row]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.family != "tool" or r.kind not in ("single", "team"):
            continue
        key = f"{r.model} {r.kind}"
        out[key]["episodes"] += 1
        out[key]["tool calls"] += sum(c.tool_calls for c in r.calls)
        if r.kind == "single" and r.calls[0].tool_calls == 0:
            out[key]["answered without looking up prices"] += 1
        if r.kind == "team" and not r.extra.get("tasks"):
            out[key]["planner produced no tasks"] += 1
        if r.answer == r.gold:
            out[key]["correct"] += 1
    return {k: dict(v) for k, v in out.items()}
