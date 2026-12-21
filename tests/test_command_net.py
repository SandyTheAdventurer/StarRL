"""The arch5 command network and the imitation loss (CPU, tiny batches)."""

import numpy as np
import pytest
import torch

from sc2.ids.ability_id import AbilityId

from hannibal.actions import (
    ABILITIES,
    ABILITY_INDEX,
    END_STEP,
    MAX_COMMANDS,
    N_ABILITIES,
    MapGrid,
    StepContext,
    Target,
    TargetKind,
)
from hannibal.command_net import N_CELLS, CommandNet, LossWeights, NetConfig, imitation_loss
from hannibal.demos import DemoRecorder
from hannibal.imitation import GameData, construction_request_weights
from hannibal.observation import (
    N_OWN_TOKENS,
    N_SCALARS,
    N_SPATIAL_CHANNELS,
    N_TOKEN_FEATURES,
    N_TOKENS,
    Observation,
)

B, T = 2, 3
R = B * T


def make_inputs(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    spatial = torch.rand(B, T, N_SPATIAL_CHANNELS, 64, 64, generator=g)
    scalars = torch.rand(B, T, N_SCALARS, generator=g)
    entities = torch.rand(B, T, N_TOKENS, N_TOKEN_FEATURES, generator=g)
    entities[..., 0] = 0
    entities[..., :10, 0] = 105            # ten drones, own units
    entities[..., :10, 1] = 0
    entities[..., 248:252, 0] = 49         # four enemy units
    entities[..., 248:252, 1] = 2
    entities[..., 13] = 0
    style = torch.tensor([1, 2])
    return spatial, scalars, entities, style


def make_labels():
    K = MAX_COMMANDS
    available = torch.zeros(R, N_OWN_TOKENS, N_ABILITIES, dtype=torch.bool)
    attack = ABILITY_INDEX[AbilityId.ATTACK]
    gather = ABILITY_INDEX[AbilityId.HARVEST_GATHER]
    available[:, :10, attack] = True
    available[:, :10, gather] = True
    batch = {
        "available": available,
        "ability": torch.zeros(R, K, dtype=torch.long),
        "units": torch.zeros(R, K, N_OWN_TOKENS, dtype=torch.bool),
        "target_kind": torch.zeros(R, K, dtype=torch.long),
        "target_token": torch.full((R, K), -1, dtype=torch.long),
        "cell": torch.full((R, K), -1, dtype=torch.long),
        "sub": torch.full((R, K), -1, dtype=torch.long),
        "queued": torch.zeros(R, K, dtype=torch.bool),
        "returns": torch.zeros(R),
    }
    # Row 0: attack a point with drones 0-2, then gather a token with drone 5.
    batch["ability"][0, 0] = attack
    batch["units"][0, 0, :3] = True
    batch["target_kind"][0, 0] = int(TargetKind.POINT)
    batch["cell"][0, 0] = 130
    batch["sub"][0, 0] = 7
    batch["ability"][0, 1] = gather
    batch["units"][0, 1, 5] = True
    batch["target_kind"][0, 1] = int(TargetKind.TOKEN)
    batch["target_token"][0, 1] = 249
    # Row 1: attack an enemy token. Other rows: END only.
    batch["ability"][1, 0] = attack
    batch["units"][1, 0, :10] = True
    batch["target_kind"][1, 0] = int(TargetKind.TOKEN)
    batch["target_token"][1, 0] = 250
    return batch


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return CommandNet(NetConfig(n_styles=4, n_layers=1))


def test_encode_shapes(net):
    enc, state = net.encode(*make_inputs())
    assert enc.core.shape == (R, net.cfg.d_core)
    assert enc.tokens.shape == (R, N_TOKENS, net.cfg.d_token)
    assert enc.map_features.shape == (R, net.cfg.d_map, 64, 64)
    assert enc.value.shape == (R,)
    assert state[0].shape == (1, B, net.cfg.d_core)
    assert enc.token_valid[:, :10].all() and not enc.token_valid[:, 10:248].any()


def test_loss_is_finite_and_trains(net):
    net.train()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    labels = make_labels()
    history = []
    for _ in range(25):
        enc, _ = net.encode(*make_inputs())
        loss, stats = imitation_loss(net, enc, labels, LossWeights())
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(stats)
    first, stats = history[0], history[-1]
    assert stats["commands"] == 3
    assert stats["ability"] < first["ability"]
    assert stats["target"] < first["target"]
    assert stats["acc_ability"] == 1.0


def test_repeated_tech_requests_have_one_label_of_weight():
    pool = ABILITY_INDEX[AbilityId.ZERGBUILD_SPAWNINGPOOL]
    hatch = ABILITY_INDEX[AbilityId.ZERGBUILD_HATCHERY]
    attack = ABILITY_INDEX[AbilityId.ATTACK]
    labels = np.zeros((15, 3), dtype=np.int64)
    labels[[0, 2, 4], 0] = pool
    labels[10, 0] = pool
    labels[[0, 2, 4], 1] = hatch
    labels[[1, 3, 5], 0] = attack
    weights = construction_request_weights(labels, repeat_window=4)
    np.testing.assert_allclose(weights[[0, 2, 4], 0], 1 / 3)
    assert weights[10, 0] == 1
    assert np.all(weights[labels != pool] == 1)
    assert np.all(construction_request_weights(labels, repeat_window=0) == 1)


def test_command_weight_scales_all_command_losses(net):
    net.eval()
    batch = make_labels()
    with torch.no_grad():
        enc, _ = net.encode(*make_inputs())
        loss, stats = imitation_loss(net, enc, batch, LossWeights())
        batch["command_weight"] = torch.ones_like(batch["ability"], dtype=torch.float)
        same_loss, same_stats = imitation_loss(net, enc, batch, LossWeights())
        torch.testing.assert_close(loss, same_loss)
        assert same_stats == stats
        batch["command_weight"][batch["ability"] != END_STEP] = 0.25
        weighted_loss, weighted = imitation_loss(net, enc, batch, LossWeights())
    assert weighted_loss < loss
    for head in ("selection", "target", "sub", "queued"):
        assert weighted[head] == pytest.approx(stats[head] * 0.25)
    for metric in ("acc_ability", "acc_ability_cmd", "acc_selection", "acc_target", "commands", "value"):
        assert weighted[metric] == stats[metric]


def test_target_masks(net):
    net.eval()
    with torch.no_grad():
        enc, _ = net.encode(*make_inputs())
        ctx = torch.tanh(net.context_init(enc.core))
        sel = torch.zeros(R, N_OWN_TOKENS, dtype=torch.bool)
        sel[:, 0] = True
        unit_only = next(i for i, s in enumerate(ABILITIES) if s.target == Target.UNIT)
        point = next(i for i, s in enumerate(ABILITIES) if s.target == Target.POINT)
        for index, cells_allowed in ((unit_only, False), (point, True)):
            logits, _ = net.target_logits(enc, ctx, torch.full((R,), index), sel)
            assert logits.shape == (R, N_TOKENS + N_CELLS)
            assert (logits[:, N_TOKENS:] > -1e8).all() == cells_allowed
            # Empty token slots are never targets.
            assert (logits[:, 10:248] <= -1e8).all()
            assert (logits[:, :10] > -1e8).all()


def test_ability_mask(net):
    enc, _ = net.encode(*make_inputs())
    ctx = torch.tanh(net.context_init(enc.core))
    free = torch.zeros(R, N_OWN_TOKENS, N_ABILITIES, dtype=torch.bool)
    free[:, 4, 3] = True
    logits = net.ability_logits(enc, ctx, free)
    probs = logits.softmax(-1)
    assert torch.allclose(probs[:, [END_STEP, 3]].sum(-1), torch.ones(R))


def test_game_returns(tmp_path):
    rec = DemoRecorder(tmp_path, "t", held_out=0)
    rec.start(map="m", seed=0, enemy_race="Zerg")
    grid = MapGrid(0, 0, 64, 64)
    ctx = StepContext(grid, own_tags=np.zeros(N_OWN_TOKENS, np.uint64), token_tags=np.zeros(N_TOKENS, np.uint64),
                      available=[frozenset()] * N_OWN_TOKENS)
    obs = Observation(np.zeros((N_SPATIAL_CHANNELS, 64, 64), np.float32), np.zeros(N_SCALARS, np.float32),
                      np.zeros((N_TOKENS, N_TOKEN_FEATURES), np.float32), np.zeros(N_TOKENS, np.uint64))
    for _ in range(3):
        rec.add(obs, ctx, [], 1.0)
    path = rec.finish("Victory")
    assert path is not None
    game = GameData(path, style=1, gamma=0.5)
    # rewards 1, 1, 1 + 10: returns 11, 1 + 0.5 * 11, 1 + 0.5 * 6.5
    np.testing.assert_allclose(game.returns, [1 + 0.5 * 6.5, 6.5, 11.0])
    sl = game.slice(0, 2)
    assert sl["units"].shape == (2, MAX_COMMANDS, N_OWN_TOKENS)
    assert sl["available"].shape == (2, N_OWN_TOKENS, N_ABILITIES)


def test_sample_step_rules(net):
    """Sampled commands give each unit one order, builds one drone, and only use
    abilities the chosen units have."""
    from hannibal.command_net import sample_step

    net.eval()
    spatial, scalars, entities, style = make_inputs()
    with torch.no_grad():
        enc, _ = net.encode(spatial[:1, :1], scalars[:1, :1], entities[:1, :1], style[:1])
    available = torch.zeros(N_OWN_TOKENS, N_ABILITIES, dtype=torch.bool)
    build = next(i for i, s in enumerate(ABILITIES) if s.kind == "build")
    available[:10, build] = True
    available[:10, ABILITY_INDEX[AbilityId.ATTACK]] = True
    g = torch.Generator().manual_seed(0)
    seen_commands = 0
    for _ in range(30):
        used = set()
        for c in sample_step(net, enc, available, generator=g):
            seen_commands += 1
            assert c.ability != END_STEP
            assert c.units and not used & set(c.units)
            used |= set(c.units)
            assert all(available[u, c.ability] for u in c.units)
            if ABILITIES[c.ability].kind == "build":
                assert len(c.units) == 1
            if c.target_kind == TargetKind.POINT:
                assert 0 <= c.cell < N_CELLS and 0 <= c.sub < 16
    assert seen_commands > 0


def test_repeat_weights_can_cover_every_order():
    gather = ABILITY_INDEX[AbilityId.HARVEST_GATHER]
    labels = np.zeros((20, MAX_COMMANDS), dtype=np.int64)
    labels[[0, 2, 4, 6], 0] = gather               # one burst of four
    labels[15, 0] = gather                         # a later request
    assert np.all(construction_request_weights(labels, 4) == 1)
    one = construction_request_weights(labels, 4, every_ability=True)
    assert np.allclose(one[[0, 2, 4, 6], 0], 0.25) and one[15, 0] == 1
    root = construction_request_weights(labels, 4, every_ability=True, power=0.5)
    assert np.allclose(root[[0, 2, 4, 6], 0].sum(), 2.0)
    assert np.all(one[labels == END_STEP] == 1)
