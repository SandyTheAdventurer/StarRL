"""Hannibal as AI Arena runs it: the trained network, playing without training."""

from pathlib import Path

from hannibal.agent import StarAgent

# build.py packs the checkpoint play.toml names under this name, next to this file.
CHECKPOINT = Path(__file__).with_name("hannibal.pt")


class CompetitiveBot(StarAgent):
    def __init__(self):
        super().__init__(
            train_mode=False,
            compile_model=False,
        )
        self.load_checkpoint(CHECKPOINT)
