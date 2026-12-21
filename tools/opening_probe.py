"""Check a student's opening on recordings, without playing.

premature: Spawning Pools it would order before the teacher's Hatchery order, expected per
game (summed over steps, as the step's first order). Pool-first games rose with it across
the Run 4 checkpoints. recovery: its probability of ordering the pool where the teacher
asks for one more than 5 s after first asking, on correction games.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sc2.ids.ability_id import AbilityId

from hannibal.actions import ABILITY_INDEX
from hannibal.imitation import GameData, to_device
from hannibal.student import load_net

POOL = ABILITY_INDEX[AbilityId.ZERGBUILD_SPAWNINGPOOL]
HATCHERY = ABILITY_INDEX[AbilityId.ZERGBUILD_HATCHERY]


@torch.no_grad()
def pool_probability(net, arrays, device):
    b = to_device({k: v[None] for k, v in arrays.items()}, device)
    state, out = None, []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for s in range(0, b["scalars"].shape[1], 48):
            part = {k: b[k][:, s:s + 48] for k in ("spatial", "scalars", "entities", "available")}
            enc, state = net.encode(part["spatial"], part["scalars"], part["entities"],
                                    torch.zeros(1, dtype=torch.long, device=device), state)
            logits = net.ability_logits(enc, torch.tanh(net.context_init(enc.core)), part["available"][0])
            out.append(logits.float().softmax(-1)[:, POOL].cpu())
    return torch.cat(out).numpy()


def probe(net, demos, corrections, device):
    premature, recovery = [], []
    for path in demos:
        game = GameData(path, 1, 0.999)
        ordered = np.flatnonzero((game.ability == HATCHERY).any(1))
        if len(ordered):
            premature.append(pool_probability(net, game.slice(0, ordered[0]), device).sum())
    for path in corrections:
        game = GameData(path, 1, 0.999)
        asked = np.flatnonzero((game.ability[:1344] == POOL).any(1))
        late = asked[asked > asked[0] + 28] if len(asked) else asked
        if len(late):
            recovery.append(pool_probability(net, game.slice(0, late[-1] + 1), device)[late].mean())
    return float(np.mean(premature)), float(np.max(premature)), [round(float(r), 3) for r in recovery]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--corrections", type=Path, default=Path("data/speedling_dagger_split/test"))
    args = parser.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    demos = sorted(Path("data/demos/heldout/speedling_flood").glob("*.npz"))
    demos += sorted(Path("data/demos/speedling_flood").glob("*.npz"))[:6]
    for checkpoint in args.checkpoints:
        mean, worst, recovery = probe(load_net(checkpoint, dev)[0], demos, sorted(args.corrections.rglob("*.npz")), dev)
        print(f"{checkpoint}: premature {mean:.3f} (worst {worst:.2f}), recovery {recovery}", flush=True)
