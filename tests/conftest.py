from __future__ import annotations

from pathlib import Path

import pytest

from agentscale.runner import run_chunk, write_manifest
from agentscale.scripted import scripted_agent

FAMILIES = ["arith", "split", "chain", "tool"]


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    """A complete scripted run of every family, written the way the real study writes."""
    (tmp_path / "raw").mkdir()
    write_manifest(tmp_path / "manifest.json", FAMILIES, 3)
    run_chunk(scripted_agent(0.3), FAMILIES, 3, tmp_path / "raw" / "s.jsonl", max_seconds=60)
    return tmp_path
