"""Offline checks of the StarAgent network and its observation helpers.

No game needed, and everything runs on the CPU, so this file can run next to other
tests. test_model_gpu.py has the GPU memory and speed checks.
"""

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from hannibal.agent import CHECKPOINT_MODULES, StarAgent
from hannibal.networks import EntityEncoder
from hannibal.scaffold import (
    ACTION_IDS,
    ACTION_LOCAL_INDEX,
    ACTION_TYPE_FOR_ACTION,
    ENTITY_BUDGETS,
    ENTITY_GROUP_ENEMY_STRUCTURE,
    ENTITY_GROUP_ENEMY_UNIT,
    ENTITY_GROUP_OWN_STRUCTURE,
    ENTITY_GROUP_OWN_UNIT,
    ENTITY_X_COLUMN,
    ENTITY_Y_COLUMN,
    N_ENTITY_FEATURES,
    N_RESOURCE_FEATURES,
    N_SPATIAL_CHANNELS,
    N_UNIT_TYPES,
    SPATIAL_SIZE,
    Scaffold,
)

N_TOKENS = sum(ENTITY_BUDGETS)
NO_TARGET = N_TOKENS
ATTACK = ACTION_IDS["attack_push"]
RETREAT = ACTION_IDS["retreat_to_location"]
GROUPS = (ENTITY_GROUP_OWN_UNIT, ENTITY_GROUP_ENEMY_UNIT, ENTITY_GROUP_OWN_STRUCTURE, ENTITY_GROUP_ENEMY_STRUCTURE)


def make_agent(seed=0, **kwargs):
    torch.manual_seed(seed)
    settings: dict[str, Any] = dict(
        train_mode=True, compile_model=False, device="cpu", buffer_device="cpu",
        rollout_size=256, minibatch_size=128, seq_len=64,
    )
    settings.update(kwargs)
    agent = StarAgent(**settings)
    agent._reset_lstm_state()
    return agent


def make_obs(rng, counts=(10, 5, 3, 2)):
    """A random observation with `counts` tokens per group (own units, enemy units, own
    structures, enemy structures). Values are rounded to fp16, as the rollout buffer stores
    them, so PPO sees exactly what the rollout saw."""
    image = rng.random((N_SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE), dtype=np.float32)
    resources = rng.random(N_RESOURCE_FEATURES, dtype=np.float32)
    entities = np.zeros((N_TOKENS, N_ENTITY_FEATURES), dtype=np.float32)
    offset = 0
    for group, count, budget in zip(GROUPS, counts, ENTITY_BUDGETS):
        rows = entities[offset:offset + count]
        rows[:, 0] = rng.integers(1, N_UNIT_TYPES, size=count)
        rows[:, 1] = group
        rows[:, 2:] = rng.uniform(0.05, 1.0, size=(count, N_ENTITY_FEATURES - 2))
        offset += budget
    as_fp16 = lambda a: a.astype(np.float16).astype(np.float32)
    return as_fp16(image), as_fp16(resources), as_fp16(entities)


def rows_of(entities, groups):
    return {i for i in range(N_TOKENS) if entities[i, 0] > 0 and int(entities[i, 1]) in groups}


def only(*actions):
    mask = torch.zeros(len(ACTION_IDS), dtype=torch.bool)
    mask[list(actions)] = True
    return mask


def fill_rollout(agent, steps, done_at=(), seed=2):
    """Play `steps` synthetic steps the way StarAgent.on_step stores them. Every third step
    may only attack and every third only retreat, so target log-probs get exercised."""
    rng = np.random.default_rng(seed)
    agent._reset_lstm_state()
    for t in range(steps):
        counts = (int(rng.integers(0, 30)), int(rng.integers(0, 12)), int(rng.integers(0, 8)), int(rng.integers(0, 6)))
        image, resources, entities = make_obs(rng, counts)
        token_mask = (entities[:, 0] > 0).astype(np.float32)
        action_mask = (only(ATTACK), only(RETREAT), torch.ones(len(ACTION_IDS), dtype=torch.bool))[t % 3]
        prev_state = agent.lstm_state
        action, log_prob, value, params, param_log_prob, target = agent.choose_action(
            image, resources, entities, action_mask=action_mask
        )
        idx = int(action.item())
        done = int(t in done_at)
        if done:
            agent._reset_lstm_state()
        agent.rollout_buffer.add(
            obs=(image, resources, entities, token_mask), action=idx, log_prob=log_prob,
            reward=float(rng.normal()), done=done, value=value, lstm_state=prev_state,
            action_mask=action_mask,
        )
        agent.rollout_buffer.add_policy_extras(
            ACTION_TYPE_FOR_ACTION[idx], ACTION_LOCAL_INDEX[idx], target,
            action_params=params, param_log_prob=param_log_prob,
            param_target=agent._compute_param_targets(idx),
        )


# ── Shapes and size ──────────────────────────────────────────────────────────

def test_observation_space_and_model_size():
    agent = make_agent()
    assert GROUPS == (0, 1, 2, 3)   # get_observation lays groups out in this order
    assert agent.observation_space == (
        (N_SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE), N_RESOURCE_FEATURES, (N_TOKENS, N_ENTITY_FEATURES)
    )
    total = sum(p.numel() for p in agent.params)
    lstm = sum(p.numel() for p in agent.lstm.parameters())
    assert 2e6 < total < 10e6, total
    assert lstm < 3e6, lstm      # it was 23M of the old 31M


def test_unit_type_ids_survive_the_fp16_buffer():
    # The buffer stores entities in fp16, exact for integers up to 2048.
    ids = torch.arange(N_UNIT_TYPES, dtype=torch.float32)
    assert torch.equal(ids.half().float(), ids)


def test_choose_action_outputs():
    agent = make_agent()
    obs = make_obs(np.random.default_rng(0))
    for _ in range(30):
        action, log_prob, value, params, param_log_prob, target = agent.choose_action(
            *obs, action_mask=torch.ones(len(ACTION_IDS), dtype=torch.bool)
        )
        idx = int(action.item())
        assert 0 <= idx < len(ACTION_IDS)
        assert log_prob.shape == (1,) and torch.isfinite(log_prob).all()
        assert value.shape == (1,) and torch.isfinite(value).all()
        assert params.shape == (1, 2) and ((params >= 0) & (params <= 1)).all()
        assert param_log_prob.shape == (1,)
        if idx not in (ATTACK, RETREAT):
            assert target == NO_TARGET


def test_masked_actions_are_never_chosen():
    agent = make_agent()
    obs = make_obs(np.random.default_rng(1))
    allowed = {ACTION_IDS["train_zergling"], ACTION_IDS["scout"]}
    for _ in range(50):
        action, *_ = agent.choose_action(*obs, action_mask=only(*allowed))
        assert int(action.item()) in allowed


# ── Target pointer ───────────────────────────────────────────────────────────

def test_attack_targets_an_enemy_or_nothing():
    agent = make_agent()
    obs = make_obs(np.random.default_rng(3))
    enemies = rows_of(obs[2], {ENTITY_GROUP_ENEMY_UNIT, ENTITY_GROUP_ENEMY_STRUCTURE})
    targets = set()
    for _ in range(100):
        action, *_, target = agent.choose_action(*obs, action_mask=only(ATTACK))
        assert int(action.item()) == ATTACK
        assert target == NO_TARGET or target in enemies
        targets.add(target)
    assert targets & enemies, "the pointer should pick real targets too"
    assert NO_TARGET in targets, "no target (the scripted default) starts out likely"


def test_retreat_targets_one_of_our_structures():
    agent = make_agent()
    obs = make_obs(np.random.default_rng(4))
    structures = rows_of(obs[2], {ENTITY_GROUP_OWN_STRUCTURE})
    for _ in range(50):
        *_, target = agent.choose_action(*obs, action_mask=only(RETREAT))
        assert target in structures
    no_structures = make_obs(np.random.default_rng(4), counts=(10, 5, 0, 2))
    *_, target = agent.choose_action(*no_structures, action_mask=only(RETREAT))
    assert target == NO_TARGET


def test_target_valid_mask():
    entities = torch.zeros(3, N_TOKENS, N_ENTITY_FEATURES)
    token_mask = torch.zeros(3, N_TOKENS)
    for row, group in ((0, ENTITY_GROUP_OWN_UNIT), (1, ENTITY_GROUP_ENEMY_UNIT),
                       (2, ENTITY_GROUP_OWN_STRUCTURE), (3, ENTITY_GROUP_ENEMY_STRUCTURE)):
        entities[:, row, 0] = 10
        entities[:, row, 1] = group
        token_mask[:, row] = 1
    actions = torch.tensor([ATTACK, RETREAT, ACTION_IDS["train_roach"]])
    valid = StarAgent._target_valid_mask(entities, token_mask, actions)
    assert valid.shape == (3, N_TOKENS + 1)
    assert valid[0].nonzero().flatten().tolist() == [1, 3, NO_TARGET]
    assert valid[1].nonzero().flatten().tolist() == [2]
    assert valid[2].nonzero().flatten().tolist() == [NO_TARGET]


def test_execution_params_take_the_target_position():
    entities = np.zeros((N_TOKENS, N_ENTITY_FEATURES), dtype=np.float32)
    entities[7, ENTITY_X_COLUMN] = 0.25
    entities[7, ENTITY_Y_COLUMN] = 0.75
    policy_params = torch.tensor([[0.3, 0.6]])
    params = StarAgent._execution_params(policy_params, entities, 7)
    assert params.tolist() == pytest.approx([0.3, 0.6, 0.25, 0.75, 0.0, 0.0])
    params = StarAgent._execution_params(policy_params, entities, NO_TARGET)
    assert params[2:].tolist() == [0.0, 0.0, 0.0, 0.0]   # 0,0 = scripted default target


def test_entity_encoder_handles_empty_observations():
    encoder = EntityEncoder(N_UNIT_TYPES, N_ENTITY_FEATURES - 2)
    entities = torch.zeros(2, N_TOKENS, N_ENTITY_FEATURES)
    token_mask = torch.zeros(2, N_TOKENS)
    entities[1, :3, 0] = 5
    token_mask[1, :3] = 1
    tokens, pooled = encoder(entities, token_mask)
    assert torch.isfinite(tokens).all() and torch.isfinite(pooled).all()
    assert (tokens[0] == 0).all() and (tokens[1, 3:] == 0).all()


# ── PPO ──────────────────────────────────────────────────────────────────────

def test_sequence_chunks_split_at_episode_ends():
    dones = torch.zeros(10)
    dones[5] = 1
    assert StarAgent._sequence_chunks(10, 4, dones) == [(0, 4), (4, 6), (6, 8), (8, 10)]
    dones = torch.zeros(10)
    dones[9] = 1
    assert StarAgent._sequence_chunks(10, 4, dones) == [(0, 4), (4, 8), (8, 10)]


def test_ppo_recomputes_the_rollout_policy_exactly():
    """With a learning rate of 0, PPO's ratio must be 1 everywhere: chunks start from the
    stored LSTM state, never cross an episode end, and use the stored masks and targets."""
    agent = make_agent()
    fill_rollout(agent, 256, done_at={100})
    for group in agent.optimizer.param_groups:
        group["lr"] = 0.0
    stats = agent.ppo_update(epochs=1, bootstrap_value=torch.tensor(0.0), minibatch_size=128)
    assert stats["ppo/clip_frac"] == 0.0
    assert abs(stats["ppo/approx_kl"]) < 1e-4, stats["ppo/approx_kl"]
    assert stats["ppo/minibatches"] == 5          # 4 chunks of 64, one split at step 100
    assert 0 < stats["ppo/grad_norm"] < math.inf  # a learning rate of 0 still computes gradients
    assert "ppo/loss_scale" not in stats           # no AMP on the CPU
    assert len(agent.rollout_buffer) == 0


def test_ppo_update_trains_every_part_of_the_network():
    agent = make_agent()
    fill_rollout(agent, 128, done_at={60})
    modules = ("image_extractor", "resource_extractor", "entity_extractor", "lstm", "mlp",
               "factorized_action_head", "target_head", "param_head", "critic")
    before = {name: [p.detach().clone() for p in getattr(agent, name).parameters()] for name in modules}
    stats = agent.ppo_update(epochs=2, bootstrap_value=torch.tensor(0.0), minibatch_size=128)
    assert all(math.isfinite(value) for value in stats.values()), stats
    for name in modules:
        after = list(getattr(agent, name).parameters())
        assert any(not torch.equal(b, a) for b, a in zip(before[name], after)), f"{name} did not change"
        assert all(torch.isfinite(a).all() for a in after), f"{name} has non-finite weights"


def test_target_kl_stops_later_epochs_but_never_the_first():
    agent = make_agent(target_kl=1e-9)
    fill_rollout(agent, 256, done_at={100})
    stats = agent.ppo_update(epochs=3, bootstrap_value=torch.tensor(0.0), minibatch_size=128)
    assert stats["ppo/epochs"] == 1.0
    assert stats["ppo/minibatches"] == 5        # the whole first epoch
    agent = make_agent(target_kl=None)
    fill_rollout(agent, 256, done_at={100})
    assert agent.ppo_update(epochs=3, bootstrap_value=torch.tensor(0.0), minibatch_size=128)["ppo/epochs"] == 3.0


def test_pop_stats_reports_a_rounds_updates_once():
    agent = make_agent()
    updates = []
    for _ in range(2):
        fill_rollout(agent, 128, done_at={60})
        updates.append(agent.ppo_update(epochs=1, bootstrap_value=torch.tensor(0.0), minibatch_size=128))
    agent._episode_stats = {"env/result": 1.0}   # as on_end leaves it
    stats = agent.pop_stats()
    for key in ("ppo/policy_loss", "ppo/grad_norm"):   # measurements: the mean over the updates
        assert stats[key] == pytest.approx((updates[0][key] + updates[1][key]) / 2)
    assert stats["ppo/updates_total"] == 2.0             # totals: the latest value
    assert stats["env/result"] == 1.0
    assert agent.pop_stats() == {}


# ── Checkpoints ──────────────────────────────────────────────────────────────

def test_checkpoint_round_trip(tmp_path):
    agent = make_agent(seed=0)
    agent.return_rms.update(torch.randn(500) * 3 + 1)
    agent._ppo_updates_total = 7
    path = tmp_path / "hannibal.pt"
    agent.save_checkpoint(path)
    other = make_agent(seed=1)
    other.load_checkpoint(path)
    for name in CHECKPOINT_MODULES:
        theirs = getattr(other, name).state_dict()
        for key, value in getattr(agent, name).state_dict().items():
            assert torch.equal(value, theirs[key]), f"{name}.{key}"
    assert float(other.return_rms.mean) == pytest.approx(float(agent.return_rms.mean))
    assert float(other.return_rms.var) == pytest.approx(float(agent.return_rms.var))
    assert other._ppo_updates_total == 7   # LR warmup and ppo/updates_total carry on


def test_old_architecture_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "hannibal_v53.pt"
    torch.save({"image_extractor": {}, "lstm": {}}, path)   # no arch_version: architecture 1
    with pytest.raises(ValueError, match="architecture"):
        make_agent().load_checkpoint(path)


# ── Curriculum hooks ─────────────────────────────────────────────────────────

def test_apply_curriculum():
    agent = make_agent()
    agent.apply_curriculum(shaping_scale=0.25, ent_coef=0.01, locked_actions=["morph_to_lair", "morph_to_hive"])
    assert agent.shaping_scale == 0.25
    assert agent._ent_coef_base == agent._ent_coef_adaptive == 0.01
    assert agent._locked_actions.tolist() == sorted([ACTION_IDS["morph_to_lair"], ACTION_IDS["morph_to_hive"]])
    agent.apply_curriculum(shaping_scale=1.0, ent_coef=0.05)
    assert agent._locked_actions.numel() == 0
    default_gamma = agent.gamma
    agent.apply_curriculum(shaping_scale=1.0, ent_coef=0.05, gamma=0.9997)
    assert agent.gamma == 0.9997            # PPO and the reward shaping read the same gamma
    agent.apply_curriculum(shaping_scale=1.0, ent_coef=0.05)
    assert agent.gamma == default_gamma     # a stage without gamma restores the default
    with pytest.raises(ValueError, match="build_death_star"):
        agent.apply_curriculum(shaping_scale=1.0, ent_coef=0.05, locked_actions=["build_death_star"])


def test_a_new_stage_resets_the_return_statistics():
    """Returns change scale with the shaping and the discount, so a stage that changes
    either starts the return statistics over, once for every agent sharing them."""
    agent = make_agent()
    actor = make_agent(seed=1)
    actor.share_learner(agent)
    agent.apply_curriculum(shaping_scale=1.0, ent_coef=0.05, gamma=0.999)
    agent.return_rms.update(torch.randn(500) * 3 + 1)
    count = agent.return_rms.count
    actor.apply_curriculum(shaping_scale=1.0, ent_coef=0.05, gamma=0.999)   # same stage
    assert agent.return_rms.count == count
    actor.apply_curriculum(shaping_scale=0.75, ent_coef=0.012, gamma=0.9995)  # promoted
    assert agent.return_rms.count < 1.0 and float(agent.return_rms.mean) == 0.0
    agent.return_rms.update(torch.randn(100))
    agent.apply_curriculum(shaping_scale=0.75, ent_coef=0.012, gamma=0.9995)
    assert agent.return_rms.count > 100      # the second agent's first game: no reset again


def test_a_crashed_game_leaves_the_finished_ones_in_the_buffer():
    agent = make_agent()
    fill_rollout(agent, 50, done_at={29})
    agent.rollout_buffer.drop_unfinished()
    buffer = agent.rollout_buffer
    assert len(buffer) == 30 and float(buffer.dones[-1]) == 1.0
    assert all(len(values) == 30 for values in vars(buffer).values() if isinstance(values, list))
    fill_rollout(agent, 10)
    agent.rollout_buffer.drop_unfinished()
    assert len(agent.rollout_buffer) == 30


def test_precision_is_bf16_or_fp32():
    assert make_agent(precision="fp32").use_amp is False
    assert make_agent().use_amp is False        # no mixed precision on the CPU
    with pytest.raises(ValueError, match="precision"):
        make_agent(precision="fp16")


# ── Observation helpers ──────────────────────────────────────────────────────

def _unit(type_id, x, y, display_type=1, health=50.0):
    proto = SimpleNamespace(
        unit_type=type_id, health=health, health_max=100.0, shield=0.0, shield_max=0.0,
        energy=0.0, energy_max=0.0, is_flying=False, is_burrowed=False, build_progress=1.0,
        weapon_cooldown=0.0, display_type=display_type, pos=SimpleNamespace(x=x, y=y),
    )
    return SimpleNamespace(_proto=proto)


def test_density_layer_is_indexed_row_y_column_x():
    grid = Scaffold._density_layer(np.array([[150.0, 50.0]], dtype=np.float32), 200.0, 200.0, 64)
    assert grid[16, 48] > 0
    assert grid.sum() == grid[16, 48]


def test_entity_rows_keep_the_nearest_enemies_within_budget():
    units = [_unit(48, 100, 100), _unit(48, 10, 10, display_type=2), _unit(48, 50, 50)]
    positions = Scaffold._positions(units)
    bases = np.array([[0.0, 0.0]], dtype=np.float32)
    rows = Scaffold._entity_rows(
        units, positions, ENTITY_GROUP_ENEMY_UNIT, 2, bases, None, True, 200.0, 200.0, math.hypot(200, 200)
    )
    assert rows.shape == (2, N_ENTITY_FEATURES)
    assert rows[:, ENTITY_X_COLUMN].tolist() == pytest.approx([10 / 200, 50 / 200])
    assert rows[0, 0] == 49                       # type id + 1; 0 is padding
    assert rows[0, 1] == ENTITY_GROUP_ENEMY_UNIT
    assert rows[0, 2] == pytest.approx(0.5)       # health ratio
    assert rows[0, 11] == 1.0 and rows[1, 11] == 0.0   # snapshot flag


def test_income_ema_measures_lumpy_income():
    """Minerals arrive 5 at a time. The smoothed income must still read the true rate,
    which is what the observation uses."""
    bot = Scaffold()
    bot.reset_cumulative_stats()
    collected = 0.0
    value = 0.0
    for step in range(600):                        # game_step 4: ~107 s of game time
        if step % 3 == 0:
            collected += 5.0
        bot.state = SimpleNamespace(score=SimpleNamespace(collected_minerals=collected), game_loop=4 * step)
        value = bot._update_income_ema()
    true_rate = 5.0 / (3 * 4 / 22.4)
    assert value == pytest.approx(true_rate, rel=0.06)
    bot.state = SimpleNamespace(score=SimpleNamespace(collected_minerals=0.0), game_loop=0)
    assert bot._update_income_ema() == 0.0          # a new game resets it
