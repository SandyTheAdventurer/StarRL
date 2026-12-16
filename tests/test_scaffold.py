"""Scaffold on a live game: every action, the observation and the reward. Needs StarCraft
II (SC2PATH, by default the repo's StarCraftII folder) and takes a few minutes, so it is
marked game, which the default test run leaves out:
    python3 -m pytest tests/test_scaffold.py -m game -s
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.game


def test_scaffold_actions():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.setdefault("SC2PATH", str(ROOT / "StarCraftII"))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("scaffold_check.py"))],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=ROOT,
        env=env,
    )
    print(result.stdout)
    print(result.stderr)
    assert result.returncode == 0, f"Test failed: {result.stderr}"
