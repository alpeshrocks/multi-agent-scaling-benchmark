"""Run the study in chunks through the machine-wide heavy queue until no job is left.

Each chunk is one `agentscale run` call that stops starting new jobs after --chunk-seconds,
so it fits under the queue's limit. Raw rows are appended as they finish, so this script
can be stopped and restarted at any point.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE = ROOT.parent / "build-queue" / "heavy.py"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2:latest")
    ap.add_argument("--families", default="split,chain")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--chunk-seconds", type=int, default=420)
    ap.add_argument("--max-chunks", type=int, default=20)
    ap.add_argument("--queue", default=os.environ.get("HEAVY_QUEUE", str(DEFAULT_QUEUE)))
    a = ap.parse_args()
    run = [
        "uv",
        "run",
        "agentscale",
        "run",
        "--model",
        a.model,
        "--families",
        a.families,
        "--n",
        str(a.n),
        "--max-seconds",
        str(a.chunk_seconds),
    ]
    queue = Path(a.queue)
    for chunk in range(a.max_chunks):
        cmd = run
        if queue.exists():
            minutes = str(a.chunk_seconds / 60 + 1)
            cmd = [
                sys.executable,
                str(queue),
                "--name",
                ROOT.name,
                "--max-minutes",
                minutes,
                "--",
                *run,
            ]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S603
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
        if out.returncode != 0 or not lines:
            print(out.stdout + out.stderr, file=sys.stderr)
            return out.returncode or 1
        stats = json.loads(lines[-1])
        print(f"chunk {chunk + 1}: {stats}")
        if stats["left"] == 0:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
