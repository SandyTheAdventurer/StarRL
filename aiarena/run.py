"""AI Arena's entry point for the bot (ladderbots.json names it). With --LadderServer it
joins the ladder game it is given; without, it plays a local game against the built-in AI.
"""

import os
import sys

# Ensure cache dirs are writable in containers without a user entry.
_cache_root = os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(_cache_root, "torchinductor"))
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

from sc2 import maps
from sc2.data import Difficulty, Race
from sc2.main import run_game
from sc2.player import Bot, Computer

# In the zip AI Arena runs, bot.py and ladder.py sit next to this file.
from bot import CompetitiveBot  # pyright: ignore[reportImplicitRelativeImport]
from ladder import run_ladder_game  # pyright: ignore[reportImplicitRelativeImport]

bot = Bot(Race.Zerg, CompetitiveBot())

if __name__ == "__main__":
    if "--LadderServer" in sys.argv or "--GamePort" in sys.argv:
        print("Starting ladder game...")
        result, opponent_id = run_ladder_game(bot)
        print(result, "against opponent", opponent_id)
    else:
        print("Starting local game...")
        run_game(
            maps.get("Abyssal Reef LE"),
            [bot, Computer(Race.Protoss, Difficulty.VeryHard)],
            realtime=True,
        )
