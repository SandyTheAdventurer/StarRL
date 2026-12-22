"""Pause the RL run when its log shows the policy going wrong.

    python3 tools/rl_guard.py LOG [SERVICE]

Every minute it reads the training log. When a rule below trips, it writes the reason and
stops SERVICE, which finishes its games and saves first. Without SERVICE it checks once."""
import ast
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

GAMES = 6                      # rules on orders look at the last few games together
KL_LIMIT = 0.25                # mean kl_ref of the last 10 updates, if it also wins under half its games
KL_LIMIT_ALWAYS = 0.6          # and this far whatever the results: worth a look before going on
ORDERS_PER_STEP = 1.5          # the imitation student gives about 0.35, its teacher 0.1 to 0.6
BANELING_ORDERS_PER_MINUTE = 10  # the teacher gives about 2
NO_WIN_GAMES = 12              # in a row, against KNOWN; the imitation student wins about half of those
MIN_FREE_MB = 700              # on the log's disk; a full disk breaks the snapshots
KNOWN = "VeryEasy|Easy|Medium"  # losing streaks against anything harder are expected


def problem(text: str) -> str | None:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    results = [float(x) for x in re.findall(rf"Round \d+/\d+, slot \d+ vs (?:{KNOWN}): ([\d.]+)", text)][-NO_WIN_GAMES:]
    enough = len(results) == NO_WIN_GAMES
    kl = [float(x) for x in re.findall(r"PPO update .*kl_ref ([\d.]+)", text)][-10:]
    drift = sum(kl) / 10 if len(kl) == 10 else 0.0
    losing = enough and results.count(1.0) < NO_WIN_GAMES / 2
    if drift > KL_LIMIT_ALWAYS or drift > KL_LIMIT and losing:
        return f"the policy is far from the imitation policy: mean kl_ref {drift:.3f} over 10 updates"
    games = re.findall(r"game over: \w+ at ([\d.]+) min, style \d+, (\{.*?\}), friendly fire [\d.-]+, orders (\{.*?\})", text)
    if len(games) >= GAMES:
        last = games[-GAMES:]
        minutes = sum(float(m) for m, _, _ in last)
        orders = sum(ast.literal_eval(stats).get("commands", 0) for _, stats, _ in last)
        if orders / (minutes * 336) > ORDERS_PER_STEP:
            return f"order spam: {orders / (minutes * 336):.2f} orders a step over {GAMES} games"
        banelings = sum(ast.literal_eval(o).get("MORPHZERGLINGTOBANELING_BANELING", 0) for _, _, o in last)
        if banelings / minutes > BANELING_ORDERS_PER_MINUTE:
            return f"baneling spam: {banelings / minutes:.1f} orders a minute over {GAMES} games"
    if enough and 1.0 not in results:
        return f"no win in the last {NO_WIN_GAMES} games against {KNOWN.replace('|', ', ')}"
    return None


if __name__ == "__main__":
    log, service = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
    while True:
        found = problem(log.read_text(errors="replace")) if log.exists() else None
        free = shutil.disk_usage(log.parent).free / 2**20
        if free < MIN_FREE_MB:
            found = f"only {free:.0f} MB of disk left"
        if found or service is None:
            print(time.strftime("%F %T"), "PAUSING:" if found and service else "check:", found or "healthy", flush=True)
            if found and service:
                subprocess.run(["systemctl", "--user", "stop", "--no-block", service], check=False)
            break
        if subprocess.run(["systemctl", "--user", "is-active", "-q", service], check=False).returncode:
            print(time.strftime("%F %T"), f"{service} is not running; guard done", flush=True)
            break
        time.sleep(60)
