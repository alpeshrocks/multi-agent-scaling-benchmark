"""The ways agents are wired together. Each function runs one episode on one item and
returns every call it made, so cost and error spread can be read from the transcript.

Handoff policy, used everywhere a message passes between agents: if the sender's reply
contains the expected tag, the receiver gets the parsed value; otherwise it gets the last
200 characters of the raw reply. A sloppy handoff therefore reaches the next agent as
it would in a real system, and the transcript shows it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from agentscale import prompts
from agentscale.llm import ChatModel, Completion, Message
from agentscale.parse import format_state, parse_answer, parse_calls, parse_state, parse_tagged
from agentscale.tasks import Item, segment, shard

SAMPLE_TEMPERATURE = 0.7
MAX_TOOL_TURNS = 4


@dataclass
class Call:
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


@dataclass
class Episode:
    answer: int | None
    how: str
    calls: list[Call]
    extra: dict[str, object] = field(default_factory=dict)


def _ask(
    model: ChatModel,
    user: str,
    *,
    temperature: float,
    seed: int,
    max_tokens: int,
    system: str = prompts.SYSTEM,
) -> Completion:
    msgs = [Message("system", system), Message("user", user)]
    return model.complete(msgs, temperature=temperature, seed=seed, max_tokens=max_tokens)


def chain_value(text: str, target: str) -> tuple[int | None, dict[str, int] | None, str]:
    """Score a chain reply by the asked fruit, read from the final STATE line when present."""
    state = parse_state(text)
    if state is not None:
        return state[target], state, "state"
    hits = re.findall(rf"{target}\s*[:=]\s*(\d+)", text, re.IGNORECASE)
    if hits:
        return int(hits[-1]), None, "target-only"
    return None, None, "none"


def read_value(item: Item, text: str) -> tuple[int | None, str]:
    if item.family == "chain":
        v, _, how = chain_value(text, item.target)
        return v, how
    return parse_answer(text)


def _call(agent: str, role: str, rnd: int, c: Completion, value: int | None, **kw: object) -> Call:
    return Call(agent, role, rnd, c.text, c.prompt_tokens, c.output_tokens, value, c.error, **kw)  # type: ignore[arg-type]


def _max_tokens(item: Item) -> int:
    return {"arith": 200, "split": 260, "chain": 320, "tool": 160}[item.family]


def run_single(model: ChatModel, item: Item, *, temperature: float = 0.0, seed: int = 0) -> Episode:
    """One agent, the whole task. Greedy by default; sampled when used for a vote pool."""
    if item.family == "tool":
        return run_tool_single(model, item, temperature=temperature, seed=seed)
    c = _ask(
        model, prompts.solve(item), temperature=temperature, seed=seed, max_tokens=_max_tokens(item)
    )
    value, how = read_value(item, c.text)
    state = parse_state(c.text) if item.family == "chain" else None
    return Episode(value, how, [_call("A1", "solver", 1, c, value, state=state)])


def run_sample(model: ChatModel, item: Item, k: int) -> Episode:
    return run_single(model, item, temperature=SAMPLE_TEMPERATURE, seed=1000 + k)


def vote_credit(answers: list[int | None], gold: int) -> float:
    """Majority vote; abstentions are ignored and ties are broken uniformly at random, so the
    credit is the probability that the vote returns the gold answer."""
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return 0.0
    top = max(counts.values())
    modes = [a for a, n in counts.items() if n == top]
    return 1.0 / len(modes) if gold in modes else 0.0


def run_debate(model: ChatModel, item: Item, round1: list[str]) -> Episode:
    """One extra round in the style of Du et al. (2023): each agent sees its own first answer
    and every peer's, then answers again. Round one is taken from the sample pool."""
    calls: list[Call] = []
    answers: list[int | None] = []
    for j, own in enumerate(round1):
        peers = [r for i, r in enumerate(round1) if i != j]
        c = _ask(
            model,
            prompts.debate(item, own, peers),
            temperature=SAMPLE_TEMPERATURE,
            seed=2000 + j,
            max_tokens=_max_tokens(item),
        )
        v, _ = read_value(item, c.text)
        answers.append(v)
        calls.append(_call(f"A{j + 1}", "debater", 2, c, v))
    counts = Counter(a for a in answers if a is not None)
    final = counts.most_common(1)[0][0] if counts else None
    return Episode(final, "vote", calls, {"round2_answers": answers})


def run_review(model: ChatModel, item: Item, first: str, stages: int) -> Episode:
    """A sequential pipeline of reviewers. Each sees only the previous agent's reply. The
    answer after every stage is kept, so one chain gives the curve for every length."""
    calls: list[Call] = []
    previous = first
    stage_answers: list[int | None] = []
    for s in range(stages):
        c = _ask(model, prompts.review(item, previous), temperature=0.0, seed=0, max_tokens=200)
        v, _ = parse_answer(c.text)
        stage_answers.append(v)
        calls.append(_call(f"A{s + 2}", "reviewer", s + 2, c, v))
        previous = c.text
    final = stage_answers[-1] if stage_answers else None
    return Episode(final, "last-stage", calls, {"stage_answers": stage_answers})


def _handoff(text: str, value: int | None, tag: str) -> str:
    return f"{tag}: {value}" if value is not None else f"(unclear reply) ...{text.strip()[-200:]}"


def run_chain_pipeline(model: ChatModel, item: Item, n: int) -> Episode:
    """Split the steps into n consecutive segments, one agent per segment. Each agent gets
    only the state handed over by the previous one."""
    calls: list[Call] = []
    state_text = format_state(item.start)
    last = ""
    for i, (start, steps) in enumerate(segment(item.steps, n)):
        prompt = prompts.chain_segment(state_text, steps, start, header=(i == 0))
        c = _ask(model, prompt, temperature=0.0, seed=0, max_tokens=60 + 35 * len(steps))
        v, state, _ = chain_value(c.text, item.target)
        calls.append(_call(f"A{i + 1}", "segment", i + 1, c, v, state=state))
        state_text = format_state(state) if state else f"(unclear) ...{c.text.strip()[-200:]}"
        last = c.text
    value, _, how = chain_value(last, item.target)
    return Episode(value, how, calls)


def run_split_leader(model: ChatModel, item: Item, n: int) -> Episode:
    """Centralised: n workers each read one shard; a leader adds their subtotals."""
    calls: list[Call] = []
    reports: list[str] = []
    for i, part in enumerate(shard(item.facts, n)):
        c = _ask(model, prompts.split_worker(item, part), temperature=0.0, seed=0, max_tokens=140)
        v = parse_tagged(c.text, "SUBTOTAL")
        calls.append(_call(f"W{i + 1}", "worker", 1, c, v))
        reports.append(_handoff(c.text, v, "SUBTOTAL"))
    c = _ask(model, prompts.split_leader(item, reports), temperature=0.0, seed=0, max_tokens=160)
    value, how = parse_answer(c.text)
    calls.append(_call("L", "leader", 2, c, value))
    return Episode(value, how, calls)


def run_split_relay(model: ChatModel, item: Item, n: int) -> Episode:
    """Decentralised chain over shards: each agent adds its shard to the running total."""
    calls: list[Call] = []
    running = "0"
    value: int | None = None
    for i, part in enumerate(shard(item.facts, n)):
        c = _ask(
            model, prompts.split_relay(item, part, running), temperature=0.0, seed=0, max_tokens=140
        )
        value = parse_tagged(c.text, "SUBTOTAL")
        calls.append(_call(f"A{i + 1}", "relay", i + 1, c, value))
        running = str(value) if value is not None else f"(unclear) ...{c.text.strip()[-200:]}"
    how = "tag" if value is not None else "none"
    if value is None and calls:
        value, how = parse_answer(calls[-1].output)
    return Episode(value, how, calls)


def _shop(item: Item, products: list[str]) -> str:
    lines = []
    for p in products:
        price = item.prices.get(p)
        lines.append(
            f"price({p}) = {price}" if price is not None else f"price({p}) = unknown product"
        )
    return "Shop replies:\n" + "\n".join(lines)


def run_tool_single(
    model: ChatModel, item: Item, *, temperature: float = 0.0, seed: int = 0
) -> Episode:
    """A small ReAct loop. Tool calls in a reply are always executed and the loop continues,
    so an answer written in the same reply as a call (a guess) is not accepted."""
    msgs = [Message("system", prompts.TOOL_SYSTEM), Message("user", item.question)]
    calls: list[Call] = []
    value: int | None = None
    how = "none"
    for turn in range(MAX_TOOL_TURNS):
        c = model.complete(msgs, temperature=temperature, seed=seed + turn, max_tokens=160)
        products = parse_calls(c.text)
        value, how = parse_answer(c.text)
        calls.append(_call("A1", "tool-agent", turn + 1, c, value, tool_calls=len(products)))
        if not products or c.error:
            break
        msgs += [Message("assistant", c.text), Message("user", _shop(item, products))]
    return Episode(value, how, calls)


_TASK = re.compile(r"TASK\s*:\s*(\d+)\s+([A-Za-z]+)", re.IGNORECASE)


def run_tool_team(model: ChatModel, item: Item) -> Episode:
    """Planner and workers: the planner splits the order, one worker prices each line with
    the tool, and the planner adds the line costs."""
    calls: list[Call] = []
    c = _ask(model, prompts.tool_planner(item), temperature=0.0, seed=0, max_tokens=80)
    tasks = [(m[1].lower().rstrip("s"), int(m[0])) for m in _TASK.findall(c.text)]
    calls.append(_call("P", "planner", 1, c, len(tasks)))
    reports: list[str] = []
    for i, (product, qty) in enumerate(tasks):
        msgs = [
            Message("system", prompts.TOOL_SYSTEM),
            Message("user", prompts.tool_worker(product, qty)),
        ]
        cost: int | None = None
        for turn in range(2):
            w = model.complete(msgs, temperature=0.0, seed=turn, max_tokens=100)
            products = parse_calls(w.text)
            cost = parse_tagged(w.text, "COST")
            calls.append(_call(f"W{i + 1}", "worker", turn + 1, w, cost, tool_calls=len(products)))
            if not products or w.error:
                break
            msgs += [Message("assistant", w.text), Message("user", _shop(item, products))]
        reports.append(f"{qty} {product}s: " + _handoff(w.text, cost, "COST"))
    leader = _ask(
        model, prompts.tool_leader(item, reports), temperature=0.0, seed=0, max_tokens=120
    )
    value, how = parse_answer(leader.text)
    calls.append(_call("P", "leader", 2, leader, value))
    return Episode(value, how, calls, {"tasks": [list(t) for t in tasks]})
