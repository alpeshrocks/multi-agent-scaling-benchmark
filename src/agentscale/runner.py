"""Plan the study as a list of small jobs, run them in resumable chunks and append one raw
row per job. A chunk stops starting new jobs at its time limit, so every chunk fits in the
heavy lane, and a rerun skips every job already on disk."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agentscale.llm import ChatModel
from agentscale.tasks import Item, build_suite
from agentscale.topologies import (
    Episode,
    run_chain_pipeline,
    run_debate,
    run_review,
    run_sample,
    run_single,
    run_split_leader,
    run_tool_team,
)

log = logging.getLogger(__name__)

TEST_SEED = 2026
DEV_SEED = 7


@dataclass(frozen=True)
class StudyPlan:
    """What runs for each family. Frozen before the test run; see DESIGN.md for the reasons."""

    samples: dict[str, int]
    sizes: dict[str, tuple[int, ...]]
    debate: dict[str, tuple[int, ...]]
    review_stages: dict[str, int]


PLAN = StudyPlan(
    samples={"arith": 4, "split": 3, "chain": 3, "tool": 3},
    sizes={"split": (2, 4, 8), "chain": (2, 4, 8), "tool": (3,)},
    debate={"arith": (2, 4)},
    review_stages={"arith": 2},
)


class CallRow(BaseModel):
    agent: str
    role: str
    round: int
    output: str
    prompt_tokens: int
    output_tokens: int
    value: int | None
    error: str | None = None
    tool_calls: int = 0
    state: dict[str, int] | None = None


class Row(BaseModel):
    model: str
    family: str
    item_id: str
    kind: str
    n_agents: int
    sample: int = -1
    answer: int | None
    gold: int
    how: str
    calls: list[CallRow]
    extra: dict[str, Any] = {}
    load_avg_1m: float = 0.0
    created: str = ""

    @property
    def key(self) -> tuple[str, str, str, str, int, int]:
        return (self.model, self.family, self.item_id, self.kind, self.n_agents, self.sample)

    @property
    def tokens(self) -> int:
        return sum(c.prompt_tokens + c.output_tokens for c in self.calls)


@dataclass(frozen=True)
class Job:
    family: str
    item_id: str
    kind: str
    n_agents: int
    sample: int = -1


def jobs_for(item: Item, plan: StudyPlan) -> list[Job]:
    """Item-major order: every configuration of one item before the next item, so a
    partial run still gives paired comparisons on the items it finished."""
    f, i = item.family, item.id
    out = [Job(f, i, "single", 1)]
    out += [Job(f, i, "sample", 1, k) for k in range(plan.samples.get(f, 0))]
    out += [Job(f, i, "debate", n) for n in plan.debate.get(f, ())]
    stages = plan.review_stages.get(f, 0)
    if stages:
        out.append(Job(f, i, "review", 1 + stages))
    kind = {"split": "leader", "chain": "pipeline", "tool": "team"}.get(f)
    if kind:
        out += [Job(f, i, kind, n) for n in plan.sizes.get(f, ())]
    return out


def load_rows(path: Path) -> list[Row]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(Row.model_validate_json(line))
    return rows


def _episode_row(model: ChatModel, item: Item, job: Job, ep: Episode) -> Row:
    return Row(
        model=model.name,
        family=item.family,
        item_id=item.id,
        kind=job.kind,
        n_agents=job.n_agents,
        sample=job.sample,
        answer=ep.answer,
        gold=item.answer,
        how=ep.how,
        calls=[CallRow(**asdict(c)) for c in ep.calls],
        extra=ep.extra,
        load_avg_1m=round(os.getloadavg()[0], 2),
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )


def run_job(model: ChatModel, item: Item, job: Job, done: dict[tuple[Any, ...], Row]) -> Episode:
    if job.kind == "single":
        return run_single(model, item)
    if job.kind == "sample":
        return run_sample(model, item, job.sample)
    if job.kind == "debate":
        round1 = []
        for k in range(job.n_agents):
            r = done[(model.name, item.family, item.id, "sample", 1, k)]
            round1.append(r.calls[-1].output)
        return run_debate(model, item, round1)
    if job.kind == "review":
        first = done[(model.name, item.family, item.id, "single", 1, -1)]
        return run_review(model, item, first.calls[0].output, job.n_agents - 1)
    if job.kind == "pipeline":
        return run_chain_pipeline(model, item, job.n_agents)
    if job.kind == "leader":
        return run_split_leader(model, item, job.n_agents)
    if job.kind == "team":
        return run_tool_team(model, item)
    raise ValueError(f"unknown job kind {job.kind}")


def suite(family: str, n: int, *, dev: bool = False) -> list[Item]:
    items = build_suite(family, n, DEV_SEED if dev else TEST_SEED)
    if dev:
        return [Item(**{**asdict(it), "id": it.id.replace("-", "-dev-")}) for it in items]
    return items


def pending(
    model_name: str, families: list[str], n: int, out: Path, plan: StudyPlan, *, dev: bool = False
) -> Iterator[tuple[Item, Job]]:
    """Families are interleaved item by item, so a run cut short still covers every family
    with the same number of finished items."""
    done = {r.key for r in load_rows(out)}
    suites = {f: suite(f, n, dev=dev) for f in families}
    for i in range(n):
        for family in families:
            item = suites[family][i]
            for job in jobs_for(item, plan):
                key = (model_name, family, item.id, job.kind, job.n_agents, job.sample)
                if key not in done:
                    yield item, job


def run_chunk(
    model: ChatModel,
    families: list[str],
    n: int,
    out: Path,
    *,
    max_seconds: float,
    plan: StudyPlan = PLAN,
    dev: bool = False,
    clock: Any = time.monotonic,
) -> dict[str, int]:
    """Run pending jobs until none are left or the time limit is reached. Each row is
    appended and flushed before the next job starts."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r.key: r for r in load_rows(out)}
    start = clock()
    ran = skipped = 0
    with out.open("a") as fh:
        for item, job in pending(model.name, families, n, out, plan, dev=dev):
            if clock() - start > max_seconds:
                break
            try:
                ep = run_job(model, item, job, done)
            except KeyError:
                skipped += 1
                log.warning("missing prerequisite for %s %s", item.id, job)
                continue
            row = _episode_row(model, item, job, ep)
            fh.write(row.model_dump_json() + "\n")
            fh.flush()
            done[row.key] = row
            ran += 1
    left = sum(1 for _ in pending(model.name, families, n, out, plan, dev=dev))
    return {"ran": ran, "skipped": skipped, "left": left}


def job_count(families: list[str], n: int, plan: StudyPlan = PLAN) -> int:
    return sum(len(jobs_for(it, plan)) for f in families for it in suite(f, n))


def write_manifest(path: Path, families: list[str], n: int, plan: StudyPlan = PLAN) -> None:
    """Record the frozen plan and item answers so a reader can check the labels."""
    data = {
        "test_seed": TEST_SEED,
        "dev_seed": DEV_SEED,
        "n_per_family": n,
        "plan": asdict(plan),
        "items": {f: [{"id": it.id, "answer": it.answer} for it in suite(f, n)] for f in families},
    }
    path.write_text(json.dumps(data, indent=1) + "\n")
