"""The arch5 action API on a live game (tests/arch5_check.py). Needs StarCraft II
(SC2PATH, by default the repo's StarCraftII folder) and takes a few minutes, so it is
marked game, which the default test run leaves out:
    python3 -m pytest tests/test_teacher_game.py -m game -s
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.game


def test_example_teacher_plays_and_records():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.setdefault("SC2PATH", str(ROOT / "StarCraftII"))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("arch5_check.py"))],
        capture_output=True, text=True, timeout=600, cwd=ROOT, env=env,
    )
    print(result.stdout)
    print(result.stderr[-4000:])
    assert result.returncode == 0, result.stdout


def test_own_losses_never_pay():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.setdefault("SC2PATH", str(ROOT / "StarCraftII"))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("reward_check.py"))],
        capture_output=True, text=True, timeout=300, cwd=ROOT, env=env,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr[-4000:]
