"""Count opening construction labels and consecutive requests in training recordings."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from hannibal.actions import ABILITIES, ACTION_API_VERSION
from hannibal.imitation import _meta, demo_files
from hannibal.teachers.base import GAME_STEP


def audit(folder: Path, seconds: int = 120):
    steps = round(seconds * 22.4 / GAME_STEP)
    counts = {i: Counter() for i, spec in enumerate(ABILITIES) if spec.kind == "build"}
    games = 0
    for path in demo_files(folder, held_out=False):
        if _meta(path).get("api_version") != ACTION_API_VERSION:
            continue
        with np.load(path, allow_pickle=False) as demo:
            abilities = demo["ability"][:steps]
        games += 1
        for i, count in counts.items():
            matches = abilities == i
            present = matches.any(axis=1)
            count["games"] += int(present.any())
            count["labels"] += int(matches.sum())
            count["steps"] += int(present.sum())
            # Count gaps between requests for this ability, independent of target or worker.
            gaps = np.diff(np.flatnonzero(present))
            for gap in (1, 2):
                count[f"gap_{gap}"] += int((gaps == gap).sum())
    return games, {ABILITIES[i].ability.name: dict(c) for i, c in counts.items() if c["games"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    for folder in args.folders:
        games, counts = audit(folder, args.seconds)
        print(folder, games, "training games")
        for ability, stats in counts.items():
            print(ability, stats)
