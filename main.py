"""Play a trained StarAgent checkpoint against a built-in AI or a scripted bot.

All settings live in play.toml next to this file.
"""

import tomllib
from pathlib import Path

from sc2 import maps
from sc2.data import Difficulty, Race
from sc2.main import run_game
from sc2.player import Bot, Computer

from self_play import SCRIPTED_BOTS
from staragent import StarAgent

CONFIG_PATH = Path(__file__).with_name("play.toml")
SCRIPTED_OPPONENTS = {bot_class.__name__: (race, bot_class) for race, bot_class in SCRIPTED_BOTS}


def make_opponent(opponent: dict[str, str]):
    kind = opponent.get("type", "computer")
    if kind == "computer":
        return Computer(Race[opponent.get("race", "Random")], Difficulty[opponent.get("difficulty", "Easy")])
    if kind not in SCRIPTED_OPPONENTS:
        raise ValueError(f"Unknown opponent {kind!r}; expected 'computer' or one of {sorted(SCRIPTED_OPPONENTS)}")
    race, bot_class = SCRIPTED_OPPONENTS[kind]
    return Bot(race, bot_class(), name=kind)


def main() -> None:
    with CONFIG_PATH.open("rb") as f:
        config = tomllib.load(f)

    agent = StarAgent(train_mode=False, log_mlflow=False, compile_model=config.get("compile_model", True))
    agent.load_checkpoint(config["checkpoint"])
    star_bot = Bot(Race.Zerg, agent, name="Hannibal")

    render_config = {"window_size": (1024, 720), "minimap_size": (200, 200)} if config.get("render", True) else None
    episodes = config.get("episodes", 1)

    for episode in range(1, episodes + 1):
        print(f"\n=== Episode {episode}/{episodes} ===")
        result = run_game(
            maps.get(config.get("map", "CeruleanFallLE")),
            [star_bot, make_opponent(config.get("opponent", {}))],
            realtime=config.get("realtime", False),
            rgb_render_config=render_config,
            game_time_limit=config.get("time_limit_minutes", 30) * 60,
        )
        print(f"Episode {episode} result: {result}")


if __name__ == "__main__":
    main()
