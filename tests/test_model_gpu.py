"""GPU checks at the real rollout size: speed, memory, and the torch.compile path.

Run this file on its own (the laptop GPU has 4 GB), with -s to see the timings. It is
marked gpu, which the default test run leaves out:
    python3 -m pytest tests/test_model_gpu.py -m gpu -s
"""

import math
import statistics
import time

import numpy as np
import pytest
import torch

from hannibal.agent import StarAgent
from hannibal.scaffold import ACTION_IDS
# pytest puts tests/ on sys.path, so test_model.py imports as test_model.
from test_model import fill_rollout, make_obs  # pyright: ignore[reportImplicitRelativeImport]

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


def cuda_agent(**kwargs):
    torch.manual_seed(0)
    agent = StarAgent(train_mode=True, **kwargs)   # CUDA, rollout of 2048
    agent._reset_lstm_state()
    return agent


@pytest.fixture(autouse=True)
def free_gpu_memory():
    yield
    torch.cuda.empty_cache()


def test_choose_action_latency():
    agent = cuda_agent(compile_model=False)
    obs = make_obs(np.random.default_rng(0))
    mask = torch.ones(len(ACTION_IDS), dtype=torch.bool)
    for _ in range(20):
        agent.choose_action(*obs, action_mask=mask)
    times = []
    for _ in range(200):
        start = time.perf_counter()
        agent.choose_action(*obs, action_mask=mask)
        times.append(time.perf_counter() - start)
    median_ms = 1000 * statistics.median(times)
    print(f"\nchoose_action: median {median_ms:.2f} ms")
    assert median_ms < 30


def test_full_rollout_ppo_update_fits_in_memory():
    agent = cuda_agent(compile_model=False)
    fill_rollout(agent, agent.rollout_size, done_at={1500})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    stats = agent.ppo_update(
        epochs=agent.ppo_update_epochs,
        bootstrap_value=torch.tensor(0.0, device=agent.device),
        minibatch_size=agent.minibatch_size,
    )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"\nPPO update, {agent.rollout_size} steps x {agent.ppo_update_epochs} epochs: "
        f"{seconds:.1f} s, peak {peak_gib:.2f} GiB, clip_frac {stats['ppo/clip_frac']:.3f}"
    )
    assert all(math.isfinite(value) for value in stats.values()), stats
    assert agent.use_amp                  # bfloat16 mixed precision, which needs no loss scale
    assert "ppo/loss_scale" not in stats
    assert peak_gib < 2.0   # the old model ran out of memory at ~3.3 GB


def test_compiled_model_matches_eager(tmp_path):
    """train.py trains with compile_model=True, and torch.compile only fails on the
    first forward pass, mid-game. Check it compiles, agrees with eager, and trains."""
    eager = cuda_agent(compile_model=False)
    path = tmp_path / "weights.pt"
    eager.save_checkpoint(path)
    compiled = cuda_agent(compile_model=True)
    compiled.load_checkpoint(path)

    rng = np.random.default_rng(1)
    for batch in (1, 64, 37):   # rollout steps, then PPO chunks of other lengths
        obs = [make_obs(rng) for _ in range(batch)]
        image, resources, entities = (
            torch.from_numpy(np.stack([o[i] for o in obs])).cuda() for i in range(3)
        )
        token_mask = (entities[..., 0] > 0).float()
        with torch.no_grad():
            fused_e, tokens_e = eager._encode(image, resources, entities, token_mask)
            fused_c, tokens_c = compiled._encode(image, resources, entities, token_mask)
        torch.testing.assert_close(fused_c, fused_e, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(tokens_c, tokens_e, atol=1e-3, rtol=1e-3)

    fill_rollout(compiled, 128, done_at={70})
    stats = compiled.ppo_update(
        epochs=1, bootstrap_value=torch.tensor(0.0, device=compiled.device), minibatch_size=128
    )
    assert all(math.isfinite(value) for value in stats.values()), stats
