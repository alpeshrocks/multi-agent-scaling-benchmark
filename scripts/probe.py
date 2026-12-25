"""Measure call cost and whether concurrent requests raise throughput, to size the study.

Run it through the heavy lane. It appends one row per call to results/probe.jsonl, with the
load average, because the Mac is shared and seconds alone would mislead.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentscale.llm import Message, OllamaModel

PROMPT = (
    "A baker has 37 rolls. She sells 12, bakes 3 trays of 8 more, then gives away 9. "
    "How many rolls does she have now? Think in at most 3 short lines, "
    "then finish with 'ANSWER: <number>'."
)
OUT = Path(__file__).resolve().parents[1] / "results" / "probe.jsonl"


def one(model: OllamaModel, seed: int, mode: str) -> dict[str, object]:
    t0 = time.time()
    c = model.complete([Message("user", PROMPT)], temperature=0.7, seed=seed, max_tokens=160)
    return {
        "model": model.name,
        "mode": mode,
        "seed": seed,
        "prompt_tokens": c.prompt_tokens,
        "output_tokens": c.output_tokens,
        "seconds": round(time.time() - t0, 2),
        "load_avg_1m": round(os.getloadavg()[0], 2),
        "error": c.error,
        "text": c.text,
    }


def main() -> int:
    rows: list[dict[str, object]] = []
    for name in sys.argv[1:]:
        m = OllamaModel(name)
        rows.append(one(m, 0, "warmup"))
        t0 = time.time()
        rows += [one(m, s, "sequential") for s in range(1, 5)]
        seq = time.time() - t0
        t0 = time.time()
        with ThreadPoolExecutor(4) as ex:
            rows += list(ex.map(one, [m] * 4, range(5, 9), ["concurrent4"] * 4))
        conc = time.time() - t0
        rows.append(
            {
                "model": name,
                "mode": "summary",
                "sequential_4_s": round(seq, 1),
                "concurrent_4_s": round(conc, 1),
                "load_avg_1m": round(os.getloadavg()[0], 2),
                "shared_machine": True,
            }
        )
    with OUT.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for r in rows:
        print({k: v for k, v in r.items() if k != "text"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
