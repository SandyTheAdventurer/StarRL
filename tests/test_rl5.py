"""arch5 PPO (hannibal/rl5.py): policy_eval scores what sample_step drew, and a PPO update
runs on a small CPU network (critic warm-up, then policy with the KL term)."""

import math

import numpy as np
import pytest
import torch
from sc2.ids.ability_id import AbilityId

from hannibal.actions import ABILITY_INDEX, N_ABILITIES, EncodedCommand, pack_commands
from hannibal.command_net import CommandNet, NetConfig, policy_eval, sample_step
from hannibal.curriculum import Curriculum
from hannibal.observation import N_OWN_TOKENS, N_SCALARS, N_SPATIAL_CHANNELS, N_TOKEN_FEATURES, N_TOKENS
from hannibal.rl5 import KL_STOP, CommandAgent, gae, sequence_chunks

SMALL = NetConfig(d_token=32, n_layers=1, n_heads=2, d_vector=32, d_scalar=16, d_core=32, d_context=32, d_map=8)


def observation(seed: int):
    g = torch.Generator().manual_seed(seed)
    spatial = torch.rand(N_SPATIAL_CHANNELS, 64, 64, generator=g)
    scalars = torch.rand(N_SCALARS, generator=g)
    entities = torch.rand(N_TOKENS, N_TOKEN_FEATURES, generator=g)
    entities[:, 0] = 0
    entities[:10, 0] = 105           # ten drones
    entities[:10, 1] = 0
    entities[248:252, 0] = 49        # four enemy units
    entities[248:252, 1] = 2
    entities[:, 13] = 0
    return spatial, scalars, entities


def available() -> torch.Tensor:
    av = torch.zeros(N_OWN_TOKENS, N_ABILITIES, dtype=torch.bool)
    av[:10, ABILITY_INDEX[AbilityId.ATTACK]] = True
    av[:10, ABILITY_INDEX[AbilityId.HARVEST_GATHER]] = True
    av[:10, ABILITY_INDEX[AbilityId.ZERGBUILD_SPAWNINGPOOL]] = True
    return av


def as_batch(commands, av: torch.Tensor) -> dict[str, torch.Tensor]:
    packed = pack_commands([EncodedCommand(c.ability, c.units, c.target_kind, c.target_token, c.cell, c.sub,
                                           c.queued) for c in commands], N_OWN_TOKENS)
    batch = {k: torch.from_numpy(v).unsqueeze(0) for k, v in packed.items()}
    for k in ("ability", "target_kind", "target_token", "cell", "sub"):
        batch[k] = batch[k].long()
    batch["available"] = av.unsqueeze(0)
    return batch


def test_policy_eval_matches_sample_step():
    torch.manual_seed(0)
    net = CommandNet(SMALL).eval()
    with torch.no_grad():
        # A positive selection bias makes multi-unit picks likely.
        net.select_bias.fill_(1.0)
    av = available()
    seen_commands = 0
    for seed in range(12):
        spatial, scalars, entities = observation(seed)
        with torch.no_grad():
            enc, _ = net.encode(spatial[None, None], scalars[None, None], entities[None, None], torch.tensor([1]))
            info: dict[str, float] = {}
            commands = sample_step(net, enc, av, generator=torch.Generator().manual_seed(seed), info=info)
            ev = policy_eval(net, enc, as_batch(commands, av))
        expected = sum(c.log_prob for c in commands) + info["end_log_prob"]
        assert math.isclose(float(ev.log_prob[0]), expected, rel_tol=1e-4, abs_tol=1e-3)
        seen_commands += len(commands)
    assert seen_commands > 0


def test_kl_to_itself_is_zero_and_to_another_net_positive():
    torch.manual_seed(1)
    net, other = CommandNet(SMALL).eval(), CommandNet(SMALL).eval()
    av = available()
    spatial, scalars, entities = observation(3)
    with torch.no_grad():
        enc, _ = net.encode(spatial[None, None], scalars[None, None], entities[None, None], torch.tensor([1]))
        other_enc, _ = other.encode(spatial[None, None], scalars[None, None], entities[None, None], torch.tensor([1]))
        batch = as_batch(sample_step(net, enc, av, generator=torch.Generator().manual_seed(0)), av)
        same = policy_eval(net, enc, batch, net, enc)
        different = policy_eval(net, enc, batch, other, other_enc)
    assert abs(float(same.kl[0])) < 1e-5
    assert float(different.kl[0]) > 1e-3


def test_gae_and_chunks():
    rewards = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    values = np.zeros(5)
    dones = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    adv, ret = gae(rewards, values, dones, bootstrap=2.0, gamma=0.5, lam=1.0)
    assert ret[2] == pytest.approx(1.0)                 # the game ends there: no bootstrap across
    assert ret[1] == pytest.approx(0.5)
    assert ret[4] == pytest.approx(1.0)                 # the unfinished game bootstraps
    assert sequence_chunks(5, 2, dones) == [(0, 2), (2, 3), (3, 4), (4, 5)]


def test_teacher_opponents_in_the_curriculum():
    import random
    config = {"stages": [{"name": "s", "maps": ["Simple64"], "time_limit_minutes": 10, "shaping_scale": 1.0,
                          "ent_coef": 0.0, "opponents": [{"kind": "teacher", "bot": "any"}]}]}
    curriculum = Curriculum.from_config(config, teachers=["macro_hlb", "roach_timing"])
    matchup = curriculum.sample(random.Random(0))
    assert matchup.name in ("teacher_macro_hlb", "teacher_roach_timing")
    assert matchup.bot in ("macro_hlb", "roach_timing")
    with pytest.raises(ValueError):
        Curriculum.from_config(config)                  # no teachers given


def fill(agent: CommandAgent, n: int, seed: int = 0):
    av = available()
    rng = np.random.default_rng(seed)
    state = None
    for t in range(n):
        spatial, scalars, entities = observation(seed * 1000 + t)
        with torch.no_grad():
            enc, new_state = agent.net.encode(spatial[None, None], scalars[None, None], entities[None, None],
                                              torch.tensor([1]), state)
            info = {}
            commands = sample_step(agent.net, enc, av, generator=torch.Generator().manual_seed(t), info=info)
        packed = pack_commands([EncodedCommand(c.ability, c.units, c.target_kind, c.target_token, c.cell, c.sub,
                                               c.queued) for c in commands], N_OWN_TOKENS)
        h = np.zeros(SMALL.d_core, np.float16) if state is None else state[0][0, 0].numpy().astype(np.float16)
        c = np.zeros(SMALL.d_core, np.float16) if state is None else state[1][0, 0].numpy().astype(np.float16)
        state = new_state
        agent.rollout_buffer.add({
            "spatial": (spatial.numpy() * 255).astype(np.uint8),
            "scalars": scalars.numpy().astype(np.float16),
            "entities": entities.numpy().astype(np.float16),
            "available": np.packbits(av.numpy(), axis=-1),
            "ability": packed["ability"], "units": np.packbits(packed["units"], axis=-1),
            "target_kind": packed["target_kind"], "target_token": packed["target_token"],
            "cell": packed["cell"], "sub": packed["sub"], "queued": packed["queued"],
            "log_prob": np.array(info["end_log_prob"] + sum(c.log_prob for c in commands)),
            "style": np.array(1, dtype=np.int64), "h": h, "c": c,
        }, float(enc.value[0]))
        agent.rollout_buffer.rewards[-1] = float(rng.normal())
    agent.rollout_buffer.dones[n // 2] = 1.0


def test_ppo_update_warmup_then_policy(tmp_path):
    torch.manual_seed(2)
    path = tmp_path / "imitation.pt"
    torch.save({"net": CommandNet(SMALL).state_dict(), "net_cfg": SMALL.__dict__,
                "teachers": ["macro_hlb", "roach_timing"]}, path)
    agent = CommandAgent(init_from=path, device="cpu", rollout_size=24, minibatch_size=16, seq_len=8,
                         critic_warmup_updates=1, ppo_epochs=2, lr=1e-3, precision="fp32")
    actor = CommandAgent(init_from=path, device="cpu", rollout_size=24, minibatch_size=16, seq_len=8,
                         critic_warmup_updates=1, ppo_epochs=2, lr=1e-3, precision="fp32")
    actor.share_learner(agent)
    assert actor.net is agent.net and actor.optimizer is agent.optimizer
    assert agent.ref_net is not None
    ref_before = [p.clone() for p in agent.ref_net.parameters()]
    policy_before = {n: p.clone() for n, p in agent.net.named_parameters() if not n.startswith("value_head")}
    value_before = [p.clone() for p in agent.net.value_head.parameters()]

    fill(agent, 24, seed=0)
    warm = agent.ppo_update(bootstrap=0.0)
    assert warm["ppo/critic_warmup"] == 1.0
    assert len(agent.rollout_buffer) == 0
    assert any(not torch.equal(a, b) for a, b in zip(value_before, agent.net.value_head.parameters()))
    for n, p in agent.net.named_parameters():       # the policy (and the encoders) stay frozen
        if n in policy_before:
            assert torch.equal(policy_before[n], p), n

    fill(actor, 24, seed=1)
    stats = actor.ppo_update(bootstrap=0.5)     # the actor updates the shared network
    assert stats["ppo/critic_warmup"] == 0.0
    for key in ("ppo/policy_loss", "ppo/value_loss", "ppo/entropy", "ppo/kl_ref", "ppo/approx_kl",
                "ppo/clip_frac", "ppo/grad_norm", "ppo/explained_var"):
        assert key in stats and math.isfinite(stats[key]), key
    assert agent._shared.ppo_updates_total == 2
    assert all(torch.equal(a, b) for a, b in zip(ref_before, agent.ref_net.parameters()))
    assert not agent.net.training                 # back to eval for playing

    snapshot = tmp_path / "hannibal_v1.pt"
    agent.save_checkpoint(snapshot)
    scipio = CommandAgent(train_mode=False, init_from=path, device="cpu")
    scipio.load_checkpoint(snapshot, load_optimizer=False, load_scheduler=False)
    for a, b in zip(scipio.net.parameters(), agent.net.parameters()):
        assert torch.equal(a, b)
    fresh = CommandAgent(init_from=path, device="cpu")
    fresh.load_checkpoint(snapshot)
    assert fresh._shared.ppo_updates_total == 2


def test_update_is_skipped_when_another_game_moved_the_policy(tmp_path):
    """Games share the network, so one game's update can move the policy past the KL limit
    while another is still being played. That one's update is skipped; it used to raise
    KeyError and end the game."""
    torch.manual_seed(2)
    path = tmp_path / "imitation.pt"
    torch.save({"net": CommandNet(SMALL).state_dict(), "net_cfg": SMALL.__dict__,
                "teachers": ["macro_hlb", "roach_timing"]}, path)
    settings = dict(init_from=path, device="cpu", rollout_size=24, minibatch_size=16, seq_len=8,
                    critic_warmup_updates=0, ppo_epochs=2, lr=1e-2, precision="fp32")
    first = CommandAgent(**settings, target_kl=None)
    second = CommandAgent(**settings, target_kl=0.02)
    second.share_learner(first)

    fill(second, 24, seed=1)                        # played before the first game's update
    fill(first, 24, seed=0)
    moved = first.ppo_update(bootstrap=0.0)
    assert moved["ppo/gradient_steps"] > 0
    assert abs(moved["ppo/kl_at_start"]) < 1e-3     # played with the weights it starts from
    before = [p.clone() for p in second.net.parameters()]
    skipped = second.ppo_update(bootstrap=0.0)      # learned from after it
    assert skipped["ppo/gradient_steps"] == 0 and skipped["ppo/kl_stopped"] == 1
    assert skipped["ppo/kl_at_start"] > KL_STOP * 0.02
    assert "ppo/value_loss" not in skipped          # nothing measured, so nothing logged as 0
    assert all(torch.equal(a, b) for a, b in zip(before, second.net.parameters()))
    assert len(second.rollout_buffer) == 0 and not second.net.training
    assert first._shared.ppo_updates_total == 2
    assert second.pop_stats()["ppo/gradient_steps"] == 0

    fill(second, 24, seed=3)                        # played with the moved policy
    assert second.ppo_update(bootstrap=0.0)["ppo/gradient_steps"] > 0


def test_minibatch_split_into_groups_gives_the_same_update(tmp_path, monkeypatch):
    torch.manual_seed(2)
    path = tmp_path / "imitation.pt"
    torch.save({"net": CommandNet(SMALL).state_dict(), "net_cfg": SMALL.__dict__, "teachers": ["macro_hlb"]}, path)
    results = []
    for groups in (100, 1):                         # the whole minibatch at once, or a sequence at a time
        monkeypatch.setattr("hannibal.rl5.MICRO_CHUNKS", groups)
        agent = CommandAgent(init_from=path, device="cpu", rollout_size=28, minibatch_size=24, seq_len=8,
                             critic_warmup_updates=0, ppo_epochs=2, lr=1e-3, target_kl=None, precision="fp32")
        fill(agent, 28, seed=1)                     # sequences of unequal length
        start = torch.cat([p.detach().flatten().clone() for p in agent.net.parameters()])
        results.append((agent.ppo_update(bootstrap=0.5), torch.cat([p.detach().flatten() for p in agent.net.parameters()]) - start))
    (whole, a), (split, b) = results
    assert whole["ppo/gradient_steps"] == split["ppo/gradient_steps"] == 4
    for key in whole:
        assert split[key] == pytest.approx(whole[key], rel=1e-2, abs=1e-4), key
    # Adam makes full steps out of rounding where a gradient is almost 0, so compare the whole.
    assert float((a - b).norm() / a.norm()) < 0.03


def test_free_style_fraction(tmp_path):
    path = tmp_path / "imitation.pt"
    torch.save({"net": CommandNet(SMALL).state_dict(), "net_cfg": SMALL.__dict__,
                "teachers": ["macro_hlb", "roach_timing"]}, path)
    for fraction, expect_free in ((1.0, True), (0.0, False)):
        agent = CommandAgent(train_mode=False, init_from=path, device="cpu", free_style_fraction=fraction)
        styles = {agent.pick_style() for _ in range(40)}
        assert styles == ({0} if expect_free else {1, 2})
    half = CommandAgent(train_mode=False, init_from=path, device="cpu", free_style_fraction=0.5)
    picks = [half.pick_style() for _ in range(400)]
    assert 0.35 < picks.count(0) / len(picks) < 0.65
    with pytest.raises(ValueError):
        CommandAgent(train_mode=False, init_from=path, device="cpu", free_style_fraction=1.5)


def test_harmful_orders_cannot_target_our_own_units():
    torch.manual_seed(0)
    net = CommandNet(SMALL).eval()
    spatial, scalars, entities = observation(0)
    selected = torch.zeros(1, N_OWN_TOKENS, dtype=torch.bool)
    selected[0, :3] = True
    with torch.no_grad():
        enc, _ = net.encode(spatial[None, None], scalars[None, None], entities[None, None], torch.tensor([0]))
        context = torch.tanh(net.context_init(enc.core))
        for name, own_allowed in (("ATTACK", False), ("EFFECT_CORROSIVEBILE", False), ("MOVE", True)):
            ability = torch.tensor([ABILITY_INDEX[AbilityId[name]]])
            logits, _ = net.target_logits(enc, context, ability, selected)
            assert bool((logits[0, :10] > -1e8).all()) is own_allowed      # our ten drones
            assert bool((logits[0, 248:252] > -1e8).all())                 # the enemy units
            assert bool((logits[0, N_TOKENS:] > -1e8).all())               # every map cell
