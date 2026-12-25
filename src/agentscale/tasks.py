"""Synthetic task families whose labels are known by construction.

Each family is built to stress one property of a multi-agent system:
- arith: short multi-step word problems, the classic home of self-consistency.
- split: the facts needed are spread over many records, so sharding them across agents
  gives each agent less to read. More agents should help here.
- chain: a state that every step depends on, so splitting the steps forces handoffs.
  More agents may hurt here.
- tool: prices sit behind a tool in a small shop environment, so the answer needs calls.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

FAMILIES = ("arith", "split", "chain", "tool")
FRUITS = ("apples", "pears", "plums")


@dataclass(frozen=True)
class Item:
    family: str
    id: str
    question: str
    answer: int
    facts: tuple[str, ...] = ()
    target: str = ""
    start: dict[str, int] = field(default_factory=dict)
    steps: tuple[str, ...] = ()
    checkpoints: tuple[dict[str, int], ...] = ()
    order: tuple[tuple[str, int], ...] = ()
    prices: dict[str, int] = field(default_factory=dict)


_SUBJECTS = (
    ("A baker", "rolls"),
    ("A library", "books"),
    ("A farm shop", "eggs"),
    ("A stationery shop", "pens"),
    ("A school", "chairs"),
    ("A garage", "tyres"),
    ("A florist", "roses"),
    ("A cafe", "muffins"),
)


def make_arith(rng: random.Random, idx: int) -> Item:
    subject, things = rng.choice(_SUBJECTS)
    value = rng.randint(20, 60)
    sentences = [f"{subject} starts the day with {value} {things}."]
    ops = ["box", rng.choice(["sub", "add"]), "sub", rng.choice(["half", "add", "sub"])]
    rng.shuffle(ops)
    for op in ops:
        if op == "box":
            k, m = rng.randint(2, 6), rng.randint(3, 12)
            value += k * m
            sentences.append(f"It receives {k} boxes with {m} {things} in each box.")
        elif op == "add":
            x = rng.randint(4, 30)
            value += x
            sentences.append(f"Then it gets {x} more {things}.")
        elif op == "half" and value % 2 == 0:
            value //= 2
            sentences.append(f"Then half of all its {things} are sent to another branch.")
        else:
            x = rng.randint(3, max(3, min(25, value - 1)))
            value -= x
            sentences.append(f"Then {x} {things} are sold.")
    sentences.append(f"How many {things} does it have at the end?")
    return Item("arith", f"arith-{idx:03d}", " ".join(sentences), value)


_DEPOTS = (
    "Kestrel",
    "Heron",
    "Osprey",
    "Wren",
    "Plover",
    "Finch",
    "Lark",
    "Swift",
    "Robin",
    "Egret",
    "Ibis",
    "Tern",
    "Merlin",
    "Curlew",
    "Dunlin",
    "Avocet",
)
_MATERIALS = ("salt", "tin", "wool", "glass", "rice")


def make_split(rng: random.Random, idx: int, n_facts: int = 16, n_relevant: int = 5) -> Item:
    target = rng.choice(_MATERIALS)
    others = [m for m in _MATERIALS if m != target]
    depots = list(_DEPOTS)
    rng.shuffle(depots)
    facts: list[str] = []
    total = 0
    for i in range(n_facts):
        n = rng.randint(3, 19)
        material = target if i < n_relevant else rng.choice(others)
        if material == target:
            total += n
        facts.append(f"Depot {depots[i]} holds {n} crates of {material}.")
    rng.shuffle(facts)
    question = f"How many crates of {target} are there in total across all depots?"
    return Item("split", f"split-{idx:03d}", question, total, facts=tuple(facts), target=target)


def _chain_step(rng: random.Random, state: dict[str, int], doubles_left: int) -> tuple[str, int]:
    kinds = ["buy", "eat", "trade"] + (["double"] if doubles_left > 0 else [])
    while True:
        kind = rng.choice(kinds)
        f = rng.choice(FRUITS)
        if kind == "buy":
            k = rng.randint(2, 9)
            state[f] += k
            return f"She buys {k} {f}.", doubles_left
        if kind == "eat" and state[f] >= 2:
            k = rng.randint(1, min(6, state[f]))
            state[f] -= k
            return f"She eats {k} {f if k != 1 else f[:-1]}.", doubles_left
        if kind == "trade" and state[f] >= 2:
            g = rng.choice([x for x in FRUITS if x != f])
            k, j = rng.randint(1, min(5, state[f])), rng.randint(1, 6)
            state[f] -= k
            state[g] += j
            g_word = g if j != 1 else g[:-1]
            f_word = f if k != 1 else f[:-1]
            return f"She trades {k} {f_word} for {j} {g_word}.", doubles_left
        if kind == "double" and 0 < state[f] <= 25:
            state[f] *= 2
            return f"Her aunt gives her as many {f} as she already has.", doubles_left - 1


def make_chain(rng: random.Random, idx: int, n_steps: int = 8) -> Item:
    start = {f: rng.randint(2, 9) for f in FRUITS}
    state = dict(start)
    steps: list[str] = []
    checkpoints: list[dict[str, int]] = []
    doubles = 2
    for _ in range(n_steps):
        text, doubles = _chain_step(rng, state, doubles)
        steps.append(text)
        checkpoints.append(dict(state))
    target = rng.choice(FRUITS)
    question = f"At the end, how many {target} does Mira have?"
    return Item(
        "chain",
        f"chain-{idx:03d}",
        question,
        state[target],
        target=target,
        start=start,
        steps=tuple(steps),
        checkpoints=tuple(checkpoints),
    )


_GOODS = ("lamp", "kettle", "mug", "towel", "candle", "basket", "teapot", "blanket")


def make_tool(rng: random.Random, idx: int, n_lines: int = 3) -> Item:
    prices = {g: rng.randint(2, 20) for g in _GOODS}
    goods = rng.sample(_GOODS, n_lines)
    order = tuple((g, rng.randint(2, 6)) for g in goods)
    parts = [f"{q} {g}s" for g, q in order]
    question = f"A customer orders {', '.join(parts[:-1])} and {parts[-1]}. What is the total cost?"
    total = sum(prices[g] * q for g, q in order)
    return Item("tool", f"tool-{idx:03d}", question, total, order=order, prices=prices)


_MAKERS = {"arith": make_arith, "split": make_split, "chain": make_chain, "tool": make_tool}


def build_suite(family: str, n: int, seed: int) -> list[Item]:
    """Items depend only on (family, seed, index), so a suite can be regenerated exactly."""
    out = []
    for i in range(n):
        rng = random.Random(f"{family}:{seed}:{i}")
        out.append(_MAKERS[family](rng, i))
    return out


def shard(facts: tuple[str, ...], n: int) -> list[list[str]]:
    """Contiguous, near-equal shards; with more agents each one reads fewer records."""
    size, extra = divmod(len(facts), n)
    out, pos = [], 0
    for i in range(n):
        take = size + (1 if i < extra else 0)
        out.append(list(facts[pos : pos + take]))
        pos += take
    return out


def segment(steps: tuple[str, ...], n: int) -> list[tuple[int, list[str]]]:
    """Split the steps into n consecutive segments, keeping each segment's start index."""
    size, extra = divmod(len(steps), n)
    out, pos = [], 0
    for i in range(n):
        take = size + (1 if i < extra else 0)
        out.append((pos, list(steps[pos : pos + take])))
        pos += take
    return out
