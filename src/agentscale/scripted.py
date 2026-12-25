"""A rule-based agent that reads the same prompts the models read and solves them by
parsing, with a seeded error rate. It checks the wiring, the parsers and the labels end to
end without a model. Its numbers say nothing about any language model."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

from agentscale.llm import Message, ScriptedModel
from agentscale.parse import format_state
from agentscale.tasks import FRUITS


def _plural(word: str) -> str:
    return word if word.endswith("s") else word + "s"


def apply_step(state: dict[str, int], step: str) -> None:
    """Apply one chain step written in the generator's wording."""
    if m := re.search(r"buys (\d+) (\w+)", step):
        state[_plural(m[2])] += int(m[1])
    elif m := re.search(r"eats (\d+) (\w+)", step):
        state[_plural(m[2])] -= int(m[1])
    elif m := re.search(r"trades (\d+) (\w+) for (\d+) (\w+)", step):
        state[_plural(m[2])] -= int(m[1])
        state[_plural(m[4])] += int(m[3])
    elif m := re.search(r"as many (\w+) as", step):
        state[_plural(m[1])] *= 2


def solve_arith(text: str) -> int:
    value = int(re.search(r"starts the day with (\d+)", text)[1])  # type: ignore[index]
    for sentence in re.split(r"(?<=\.)\s+", text):
        if m := re.search(r"receives (\d+) boxes with (\d+)", sentence):
            value += int(m[1]) * int(m[2])
        elif m := re.search(r"gets (\d+) more", sentence):
            value += int(m[1])
        elif "half of all" in sentence:
            value //= 2
        elif m := re.search(r"(\d+) \w+ are sold", sentence):
            value -= int(m[1])
    return value


def _records(text: str, target: str) -> int:
    return sum(int(n) for n in re.findall(rf"holds (\d+) crates of {target}\b", text))


def _respond(messages: Sequence[Message], rng: random.Random, error_rate: float) -> str:
    user = messages[-1].content
    noise = rng.random() < error_rate
    bump = rng.choice([-2, -1, 1, 3]) if noise else 0
    if messages[0].content.startswith("You work at a shop"):
        if user.startswith("Shop replies"):
            prices = {p: int(v) for p, v in re.findall(r"price\((\w+)\) = (\d+)", user)}
            task = messages[1].content
            if m := re.search(r"cost of (\d+) (\w+?)s\.", task):
                return f"COST: {int(m[1]) * prices[m[2]] + bump}"
            order = re.findall(r"(\d+) (\w+?)s\b", task)
            return f"ANSWER: {sum(int(q) * prices.get(g, 0) for q, g in order) + bump}"
        products = re.findall(r"\d+ (\w+?)s\b", user)
        return "\n".join(f"CALL price({p})" for p in products)
    if "Split this order" in user:
        return "\n".join(f"TASK: {q} {g}" for q, g in re.findall(r"(\d+) (\w+?)s\b", user))
    if "line costs" in user:
        costs = [int(c) for c in re.findall(r"COST: (-?\d+)", user)]
        return f"ANSWER: {sum(costs) + bump}"
    if "Mira" in user:
        m = re.search(r"apples=(\d+), pears=(\d+), plums=(\d+)", user)
        state = (
            dict(zip(FRUITS, map(int, m.groups()), strict=True)) if m else dict.fromkeys(FRUITS, 0)
        )
        for step in re.findall(r"^\d+\. (.*)$", user, re.MULTILINE):
            apply_step(state, step)
        state["apples"] += bump
        return f"STATE: {format_state(state)}"
    if "Worker 1:" in user:
        subs = [int(s) for s in re.findall(r"SUBTOTAL: (-?\d+)", user)]
        return f"ANSWER: {sum(subs) + bump}"
    target_m = re.search(r"crates of (\w+) are there", user)
    if target_m:
        target = target_m[1]
        if "running total" in user:
            run = re.search(r"running total: (-?\d+)", user)
            base = int(run[1]) if run else 0
            return f"SUBTOTAL: {base + _records(user, target) + bump}"
        if "SUBTOTAL" in user:
            return f"SUBTOTAL: {_records(user, target) + bump}"
        return f"ANSWER: {_records(user, target) + bump}"
    problem = user.split("Problem: ", 1)[-1]
    return f"ANSWER: {solve_arith(problem) + bump}"


def scripted_agent(error_rate: float = 0.2, seed: int = 0) -> ScriptedModel:
    """Errors depend on the call's own seed and temperature, so sampled calls disagree
    while greedy calls repeat themselves, as they would with a real model."""

    def responder(messages: Sequence[Message], temperature: float, call_seed: int) -> str:
        key = f"{seed}:{temperature}:{call_seed}:{messages[-1].content}"
        return _respond(messages, random.Random(key), error_rate)

    return ScriptedModel(responder, name=f"scripted-{error_rate:g}")
