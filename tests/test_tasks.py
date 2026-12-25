from __future__ import annotations

import re

import pytest

from agentscale.scripted import apply_step, solve_arith
from agentscale.tasks import FAMILIES, build_suite, segment, shard


@pytest.mark.parametrize("family", FAMILIES)
def test_suites_are_deterministic(family: str) -> None:
    assert build_suite(family, 5, 1) == build_suite(family, 5, 1)
    assert build_suite(family, 5, 1) != build_suite(family, 5, 2)


def test_arith_labels_match_an_independent_parse() -> None:
    for item in build_suite("arith", 40, 3):
        assert solve_arith(item.question) == item.answer
        assert item.answer >= 0


def test_split_labels_are_the_sum_of_target_records() -> None:
    for item in build_suite("split", 40, 3):
        nums = [int(f.split()[3]) for f in item.facts if f.endswith(f"of {item.target}.")]
        assert len(nums) == 5
        assert sum(nums) == item.answer
        assert len(item.facts) == 16


def test_chain_labels_replay_from_the_step_text() -> None:
    for item in build_suite("chain", 40, 3):
        state = dict(item.start)
        for step, checkpoint in zip(item.steps, item.checkpoints, strict=True):
            apply_step(state, step)
            assert state == checkpoint
            assert min(state.values()) >= 0
        assert state[item.target] == item.answer


def test_tool_labels_use_hidden_prices() -> None:
    for item in build_suite("tool", 20, 3):
        assert item.answer == sum(item.prices[g] * q for g, q in item.order)
        for g, q in item.order:
            assert re.search(rf"{q} {g}s", item.question)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 16])
def test_shard_covers_every_fact_once_in_order(n: int) -> None:
    facts = tuple(f"fact {i}" for i in range(16))
    parts = shard(facts, n)
    assert len(parts) == n
    assert [f for p in parts for f in p] == list(facts)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
def test_segment_keeps_start_indices(n: int) -> None:
    steps = tuple(f"s{i}" for i in range(8))
    segs = segment(steps, n)
    assert [s for _, part in segs for s in part] == list(steps)
    for start, part in segs:
        assert steps[start] == part[0]
