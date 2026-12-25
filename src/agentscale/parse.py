"""Parsers for model replies. They never raise: a reply that cannot be read gives None,
and callers record that as a format failure rather than guessing."""

from __future__ import annotations

import re

from agentscale.tasks import FRUITS

_NUM = r"-?\d[\d,]*"
_ANSWER = re.compile(rf"ANSWER\s*[:=]\s*\**\s*\$?\s*({_NUM})", re.IGNORECASE)
_SUBTOTAL = re.compile(rf"SUBTOTAL\s*[:=]\s*\**\s*({_NUM})", re.IGNORECASE)
_COST = re.compile(rf"COST\s*[:=]\s*\**\s*\$?\s*({_NUM})", re.IGNORECASE)
_ANY_NUM = re.compile(_NUM)
_CALL = re.compile(r"price\s*\(\s*['\"]?([A-Za-z]+?)s?['\"]?\s*\)", re.IGNORECASE)
_STATE_LINE = re.compile(r"STATE\s*:(.*)", re.IGNORECASE)


def _to_int(s: str) -> int | None:
    try:
        return int(s.replace(",", ""))
    except ValueError:
        return None


def parse_answer(text: str, *, lenient: bool = True) -> tuple[int | None, str]:
    """Return (value, how). `how` is 'tag', 'last-number' or 'none'.

    The lenient fallback takes the last number in the reply. It is applied the same way to
    every topology, and the rate at which it was needed is reported per configuration."""
    tags = _ANSWER.findall(text)
    if tags:
        return _to_int(tags[-1]), "tag"
    if lenient:
        nums = _ANY_NUM.findall(text)
        if nums:
            return _to_int(nums[-1]), "last-number"
    return None, "none"


def parse_tagged(text: str, tag: str) -> int | None:
    pattern = {"SUBTOTAL": _SUBTOTAL, "COST": _COST, "ANSWER": _ANSWER}[tag]
    found = pattern.findall(text)
    return _to_int(found[-1]) if found else None


def parse_state(text: str) -> dict[str, int] | None:
    """Read the last 'STATE: apples=.., pears=.., plums=..' line. Falls back to the last
    'fruit = n' mention of each fruit anywhere in the reply."""
    lines = _STATE_LINE.findall(text)
    sources = [lines[-1]] if lines else []
    sources.append(text)
    for src in sources:
        state: dict[str, int] = {}
        for f in FRUITS:
            hits = re.findall(rf"{f}\s*[:=]\s*({_NUM})", src, re.IGNORECASE)
            if hits:
                v = _to_int(hits[-1])
                if v is not None:
                    state[f] = v
        if len(state) == len(FRUITS):
            return state
    return None


def format_state(state: dict[str, int]) -> str:
    return ", ".join(f"{f}={state[f]}" for f in FRUITS)


def parse_calls(text: str) -> list[str]:
    """Tool calls written as `CALL price(lamp)`; plural forms are folded to the singular."""
    out: list[str] = []
    for line in text.splitlines():
        if "price" in line.lower():
            out.extend(m.lower() for m in _CALL.findall(line))
    return out
