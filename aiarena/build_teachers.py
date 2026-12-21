"""Build separate AI Arena upload archives for the competitive scripted teachers."""

import argparse
import json
import zipfile
from pathlib import Path

from hannibal.teachers import TEACHERS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "submissions"
PACKAGE_FILES = ("__init__.py", "actions.py", "demos.py", "execution.py",
                 "observation.py", "scaffold.py")
BOT_NAMES = {
    "speedling_flood": "StarRL-SpeedlingFlood",
    "roach_timing": "StarRL-RoachTiming",
    "macro_hlb": "StarRL-MacroHLB",
    "lategame": "StarRL-LateGame",
    "ravager_allin": "StarRL-RavagerAllIn",
    "muta_ling_bane": "StarRL-MutaLingBane",
}

BOT_SOURCE = """import torch

from hannibal.teachers import TEACHERS


class CompetitiveBot(TEACHERS[{teacher!r}]):
    def __init__(self):
        torch.set_num_threads(1)
        super().__init__(strict=False)

    async def on_end(self, game_result):
        await super().on_end(game_result)
        print(self.name, game_result.name, self.time_formatted, dict(self.stats), flush=True)
"""


def build(teacher: str, output_dir: Path = OUTPUT) -> Path:
    name = BOT_NAMES[teacher]
    if teacher not in TEACHERS:
        raise ValueError(f"Unknown teacher {teacher}")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{name}.zip"
    entry = json.loads((HERE / "ladderbots.json").read_text())["Bots"]["StarRL"]
    entry["Debug"] = False
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in ("run.py", "ladder.py"):
            archive.write(HERE / filename, filename)
        archive.writestr("bot.py", BOT_SOURCE.format(teacher=teacher))
        archive.writestr("ladderbots.json", json.dumps({"Bots": {name: entry}}, indent=2))
        for filename in PACKAGE_FILES:
            archive.write(ROOT / "hannibal" / filename, f"hannibal/{filename}")
        for path in sorted((ROOT / "hannibal" / "teachers").glob("*.py")):
            archive.write(path, path.relative_to(ROOT))
    print(f"Wrote {output} ({output.stat().st_size / 1024:.1f} KiB)")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teachers", nargs="*", choices=tuple(BOT_NAMES))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for teacher in args.teachers or BOT_NAMES:
        build(teacher, args.output_dir)


if __name__ == "__main__":
    main()
