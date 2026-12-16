"""Build hannibal.zip at the repo root: the bot as AI Arena (aiarena.net) runs it.

Run from the repo root:  python -m aiarena.build

The zip holds run.py, ladder.py, bot.py and ladderbots.json from this folder, the
modules of the hannibal package the bot imports, and the checkpoint play.toml names,
saved as hannibal.pt without the optimizer state only training uses. python-sc2 and
torch are not bundled: AI Arena's bot image installs them (it runs Python 3.12).

To try the zip before uploading, extract it into an empty folder and run `python run.py`
there, with SC2PATH set to the StarCraft II folder: it plays one game against the
built-in AI.
"""

import io
import tomllib
import zipfile
from pathlib import Path

import torch

from hannibal.agent import ARCH_VERSION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "hannibal.zip"
LADDER_FILES = ("run.py", "ladder.py", "bot.py", "ladderbots.json")
# agent.py and what it imports; curriculum.py and evaluation.py are only for training.
PACKAGE_FILES = ("__init__.py", "agent.py", "networks.py", "rollout.py", "scaffold.py")
# Checkpoint entries only training uses (see StarAgent.save_checkpoint).
TRAINING_ONLY = ("optimizer", "scheduler")


def main() -> None:
    with (ROOT / "play.toml").open("rb") as f:
        checkpoint_path = ROOT / tomllib.load(f)["checkpoint"]
    if not checkpoint_path.is_file():
        raise SystemExit(
            f"{checkpoint_path} doesn't exist. Set `checkpoint` in play.toml to one that "
            f"train.py saved (in checkpoints/arch{ARCH_VERSION}/)."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    version = checkpoint.get("arch_version", 1)
    if version != ARCH_VERSION:
        raise SystemExit(
            f"{checkpoint_path} is from model architecture {version}, but the bot is "
            f"architecture {ARCH_VERSION}; pick a checkpoint from checkpoints/arch{ARCH_VERSION}/."
        )
    for key in TRAINING_ONLY:
        checkpoint.pop(key, None)
    weights = io.BytesIO()
    torch.save(checkpoint, weights)

    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in LADDER_FILES:
            archive.write(HERE / name, name)
        for name in PACKAGE_FILES:
            archive.write(ROOT / "hannibal" / name, f"hannibal/{name}")
        archive.writestr("hannibal.pt", weights.getvalue())
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB) from {checkpoint_path}")


if __name__ == "__main__":
    main()
