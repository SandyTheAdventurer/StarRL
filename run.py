import os
import sys

# Ensure cache dirs are writable in containers without a user entry.
_cache_root = os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_cache_root, "matplotlib"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(_cache_root, "torchinductor"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

from sc2 import maps
from sc2.data import Difficulty, Race
from sc2.main import run_game
from sc2.player import Bot, Computer

from bot import CompetitiveBot
from ladder import run_ladder_game

bot = Bot(Race.Zerg, CompetitiveBot())

if __name__ == "__main__":
    if "--LadderServer" in sys.argv:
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
