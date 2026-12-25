"""Every prompt the agents see. Kept in one place so the topologies differ only in wiring,
not in wording, and so DESIGN.md can point at one file."""

from __future__ import annotations

from agentscale.parse import format_state
from agentscale.tasks import Item

SYSTEM = "You are a careful assistant. Keep your working short."

TOOL_SYSTEM = (
    "You work at a shop counter. You cannot see prices. To look up the unit price of a "
    "product, write a line 'CALL price(<product>)'. You may write several CALL lines in one "
    "reply. The shop replies with the prices. Never guess a price. When you know the total "
    "cost, finish with 'ANSWER: <number>'."
)

FINISH_ANSWER = "Finish with 'ANSWER: <number>'."
FINISH_STATE = "Finish with 'STATE: apples=<n>, pears=<n>, plums=<n>'."


def records(lines: list[str] | tuple[str, ...]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def numbered(steps: list[str], start: int) -> str:
    return "\n".join(f"{start + i + 1}. {s}" for i, s in enumerate(steps))


def task_block(item: Item) -> str:
    """The full task as a single agent sees it; also the shared context in a debate."""
    if item.family == "arith":
        return item.question
    if item.family == "split":
        return f"Depot records:\n{records(item.facts)}\n\n{item.question}"
    if item.family == "chain":
        return chain_segment(format_state(item.start), list(item.steps), 0, header=True)
    return item.question


def solve(item: Item) -> str:
    if item.family == "arith":
        return f"{item.question}\nThink step by step in a few short lines. {FINISH_ANSWER}"
    if item.family == "split":
        return (
            f"{task_block(item)}\nList the records about {item.target} with their numbers, "
            f"add them up, then {FINISH_ANSWER[0].lower()}{FINISH_ANSWER[1:]}"
        )
    if item.family == "chain":
        return task_block(item)
    return item.question


def chain_segment(state_text: str, steps: list[str], start: int, *, header: bool = False) -> str:
    intro = "Mira starts with" if header else "Mira's fruit right now:"
    return (
        f"{intro} {state_text}.\nThese things happen next, in order:\n{numbered(steps, start)}\n"
        f"Track her fruit after each step, one short line per step. {FINISH_STATE}"
    )


def debate(item: Item, own: str, peers: list[str]) -> str:
    finish = FINISH_STATE if item.family == "chain" else FINISH_ANSWER
    peer_text = "\n\n".join(f"Agent {i + 2} wrote:\n{p.strip()[:600]}" for i, p in enumerate(peers))
    return (
        f"{task_block(item)}\n\nYou answered earlier:\n{own.strip()[:600]}\n\n"
        f"Other agents answered the same task:\n{peer_text}\n\n"
        f"Use their answers as extra information. Check the task again yourself and give "
        f"your updated answer in a few short lines. {finish}"
    )


def review(item: Item, previous: str) -> str:
    return (
        f"Problem: {item.question}\n\nA colleague's solution:\n{previous.strip()[:800]}\n\n"
        f"Check every step. If the solution is right, keep its answer. If it is wrong, "
        f"fix it. Keep it short. {FINISH_ANSWER}"
    )


def split_worker(item: Item, shard: list[str]) -> str:
    body = records(shard) if shard else "- (no records)"
    return (
        f"You hold part of the depot records:\n{body}\n\nThe team must answer: {item.question}\n"
        f"List the records in your part that are about {item.target} (say 'none' if there are "
        f"none), then give their sum as 'SUBTOTAL: <number>'."
    )


def split_leader(item: Item, reports: list[str]) -> str:
    lines = "\n".join(f"Worker {i + 1}: {r}" for i, r in enumerate(reports))
    return (
        f"{item.question}\nEach of your {len(reports)} workers checked a different part of "
        f"the records and reported:\n{lines}\n\nAdd up the workers' subtotals. {FINISH_ANSWER}"
    )


def split_relay(item: Item, shard: list[str], running: str) -> str:
    body = records(shard) if shard else "- (no records)"
    return (
        f"You hold part of the depot records:\n{body}\n\nThe team must answer: {item.question}\n"
        f"The agents before you passed on this running total: {running}.\n"
        f"Add the {item.target} crates in your part to it and give the new running total as "
        f"'SUBTOTAL: <number>'."
    )


def tool_planner(item: Item) -> str:
    return (
        f"{item.question}\nSplit this order into one line per product, written as "
        f"'TASK: <quantity> <product>'. Do not compute anything."
    )


def tool_worker(product: str, quantity: int) -> str:
    return (
        f"Find the cost of {quantity} {product}s. First look up the unit price with "
        f"'CALL price({product})'. When you have the price, finish with 'COST: <number>'."
    )


def tool_leader(item: Item, reports: list[str]) -> str:
    lines = "\n".join(f"- {r}" for r in reports)
    return (
        f"{item.question}\nYour workers found these line costs:\n{lines}\n\n"
        f"Add them. {FINISH_ANSWER}"
    )
