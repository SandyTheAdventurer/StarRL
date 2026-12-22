"""Games in processes of their own (hannibal/actors.py): what they record, the network process
that decides for them, and that nothing is left behind. No game and no GPU."""

import asyncio
import queue
import random
import subprocess
import sys
import threading
import time
from multiprocessing import Pipe

import numpy as np
import pytest
import torch
from sc2.data import Result

from hannibal.actions import N_ABILITIES, pack_commands
from hannibal.actors import Collector, RemoteAgent, RemoteGames
from hannibal.command_net import CommandNet, policy_eval, sample_step
from hannibal.deciding import Ask, Decider
from hannibal.network_process import NetworkServer, Request, load_vector, network_vector
from hannibal.observation import N_OWN_TOKENS
from hannibal.playing import PackedRollout, Rollout
from hannibal.rl5 import CommandAgent, gae
from test_rl5 import SMALL, available, fill, observation  # pyright: ignore[reportImplicitRelativeImport]


@pytest.fixture
def settings(tmp_path):
    torch.manual_seed(2)
    path = tmp_path / "imitation.pt"
    net = CommandNet(SMALL)
    with torch.no_grad():
        net.select_bias.fill_(1.0)      # several units an order
    torch.save({"net": net.state_dict(), "net_cfg": SMALL.__dict__, "teachers": ["macro_hlb"]}, path)
    return dict(init_from=str(path), device="cpu", rollout_size=48, minibatch_size=16, seq_len=8,
                critic_warmup_updates=0, ppo_epochs=1, lr=1e-3, precision="fp32", target_kl=None)


def packed_copy(rollout: Rollout, bootstrap: float = 0.0) -> dict:
    buffer = PackedRollout()
    for step, value in zip(rollout.steps, rollout.values):
        buffer.add(step, value)
        buffer.pack()
    buffer.rewards[:], buffer.dones[:] = rollout.rewards, rollout.dones
    return buffer.fragment(bootstrap)


def same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]), key


# ----- what was played -----------------------------------------------------------------


def test_packed_steps_are_the_steps(settings):
    agent = CommandAgent(**settings)
    fill(agent, 150, seed=3)
    plain = agent.rollout_buffer
    packed = PackedRollout()
    for step, value in zip(plain.steps, plain.values):
        packed.add(step, value)
        packed.pack()
    assert len(packed) == 150 and packed.packed == 128 and len(packed.steps) == 22
    rng = random.Random(0)
    for start, stop in [(0, 32), (0, 150), (127, 129), (120, 150), (140, 141)] + [
            tuple(sorted(rng.sample(range(151), 2))) for _ in range(40)]:
        same(plain.window(start, stop), packed.window(start, stop))
    assert np.array_equal(plain.log_probs(), packed.log_probs())


def test_a_map_that_hardly_changes_takes_little_room(settings):
    agent = CommandAgent(**settings)
    fill(agent, 64, seed=3)
    still = PackedRollout()
    for i, step in enumerate(agent.rollout_buffer.steps):
        spatial = agent.rollout_buffer.steps[0]["spatial"].copy()
        spatial[4, i % 64, 5] += 1
        still.add(dict(step, spatial=spatial, entities=np.zeros_like(step["entities"])), 0.0)
    still.pack()
    assert sum(len(data) for _, _, data in still.blocks) < 64 * 8000        # a step is 55 KB


@pytest.mark.parametrize("finished", [None, 39, 63, 64, 100, 140])
def test_a_crashed_games_steps_are_dropped(settings, finished):
    agent = CommandAgent(**settings)
    fill(agent, 150, seed=4)
    plain, packed = agent.rollout_buffer, PackedRollout()
    for step, value in zip(plain.steps, plain.values):
        packed.add(step, value)
        packed.pack()
    for buffer in (plain, packed):
        buffer.dones[:] = [0.0] * 150
        if finished is not None:
            buffer.dones[finished] = 1.0
        buffer.drop_unfinished()
    n = 0 if finished is None else finished + 1
    assert len(plain) == len(packed) == n and plain.values == packed.values
    if n:
        same(plain.window(0, n), packed.window(0, n))
    # Playing on after it works, and so does sending it.
    fill(agent, 20, seed=5)
    for step, value in zip(plain.steps[n:], plain.values[n:]):
        packed.add(step, value)
    buffer = PackedRollout()
    assert buffer.extend(packed.fragment(1.5)) == (n + 20, 1.5)
    same(plain.window(0, n + 20), buffer.window(0, n + 20))


def test_fragments_train_like_the_rollouts_they_came_from(settings):
    """One update on two fragments uses each one's own bootstrap and never joins them."""
    actor = CommandAgent(**settings)
    fragments = []
    for seed, bootstrap in ((1, 5.0), (2, -5.0)):
        fill(actor, 20, seed=seed)
        fragments.append(packed_copy(actor.rollout_buffer, bootstrap))
        actor.rollout_buffer.reset()
    learner = CommandAgent(**settings)
    learner.rollout_buffer = PackedRollout()
    segments = [learner.rollout_buffer.extend(f) for f in fragments]
    assert segments == [(20, 5.0), (20, -5.0)] and len(learner.rollout_buffer) == 40
    stats = learner.ppo_update(0.0, segments)
    assert abs(stats["ppo/kl_at_start"]) < 1e-3     # scored as they were played

    # The mean return equals that of the two rollouts taken apart.
    apart = [gae(np.array(f["rewards"]), np.array(f["values"]), np.array(f["dones"]), f["bootstrap"],
                 learner.gamma, learner.lam)[1] for f in fragments]
    assert stats["ppo/return_mean"] == pytest.approx(np.concatenate(apart).mean())
    with pytest.raises(ValueError, match="add up"):
        fill(learner, 8)
        learner.ppo_update(0.0, [(5, 0.0)])


# ----- deciding for several games ----------------------------------------------------------


def as_observation(seed: int) -> dict[str, np.ndarray]:
    spatial, scalars, entities = observation(seed)
    return {"spatial": (spatial.numpy() * 255).round().astype(np.uint8), "scalars": scalars.numpy().astype(np.float16),
            "entities": entities.numpy().astype(np.float16), "available": np.packbits(available().numpy(), axis=-1)}


def encode(net: CommandNet, seen: dict[str, np.ndarray], state=None, style: int = 0):
    return net.encode(torch.from_numpy(seen["spatial"]).float()[None, None] / 255,
                      torch.from_numpy(seen["scalars"]).float()[None, None],
                      torch.from_numpy(seen["entities"]).float()[None, None], torch.tensor([style]), state)


def orders(commands) -> list[tuple]:
    return [(c.ability, c.units, c.target_kind, c.target_token, c.cell, c.sub, c.queued) for c in commands]


def small_net(seed: int, device: str = "cpu") -> CommandNet:
    torch.manual_seed(seed)
    net = CommandNet(SMALL).eval()
    with torch.no_grad():
        net.select_bias.fill_(1.0)
    return net.to(device)


def alone(net: CommandNet, seen: dict[str, np.ndarray], state=None, style: int = 0):
    """The most likely orders by command_net.sample_step: orders, log-probability, value, state."""
    with torch.no_grad():
        enc, state = encode(net, seen, state, style)
        info: dict[str, float] = {}
        commands = sample_step(net, enc, available(), greedy=True, info=info)
    return orders(commands), info["end_log_prob"] + sum(c.log_prob for c in commands), float(enc.value[0]), state


def test_decides_for_several_games_as_for_each_alone():
    net = small_net(5)
    decider = Decider(net, rows=4, seats=8, seed=0)
    states: dict[int, tuple] = {}
    given = 0
    for t in range(5):
        # Fewer games than rows, other seats each time, and one that only watches.
        seats = [(t + i) % 8 for i in range(3)]
        replies: dict[int, tuple] = {}
        asks, expected = [], {}
        for i, seat in enumerate(seats):
            seen, watch = as_observation(10 * t + i), t == 1 and i == 2
            *want, states[seat] = alone(net, seen, states.get(seat), i % 2)
            if not watch:
                expected[seat] = want
            fresh = not decider.h[seat].any()
            asks.append(Ask(seat, fresh, i % 2, True, seen,
                            None if watch else lambda *reply, seat=seat: replies.__setitem__(seat, reply)))
        decider.decide(asks)
        assert replies.keys() == expected.keys()
        for seat, (commands, log_prob, value) in expected.items():
            got, got_log_prob, got_value, h, c = replies[seat]
            assert orders(got) == commands
            assert got_log_prob == pytest.approx(log_prob, abs=2e-3) and got_value == pytest.approx(value, abs=1e-4)
            assert np.allclose(h, states[seat][0][0, 0].numpy(), atol=1e-3) and h.dtype == np.float16
            assert np.allclose(c, states[seat][1][0, 0].numpy(), atol=1e-3)
            given += len(commands)
    assert given > 5
    with pytest.raises(ValueError, match="rows"):
        decider.decide([Ask(i, True, 0, True, as_observation(i), None) for i in range(5)])


def test_random_orders_are_scored_as_they_were_drawn():
    net = small_net(6)
    decider = Decider(net, rows=4, seats=4, seed=1)
    first = np.zeros(N_ABILITIES)
    seen = as_observation(3)
    n = 0
    for _ in range(60):
        replies: list[tuple] = []
        decider.decide([Ask(i, True, 0, False, seen, lambda *reply: replies.append(reply)) for i in range(4)])
        assert len(replies) == 4
        for commands, log_prob, *_ in replies:
            first[commands[0].ability if commands else 0] += 1
            n += len(commands)
            packed = {k: torch.from_numpy(v)[None] for k, v in pack_commands(commands, N_OWN_TOKENS).items()}
            for k in ("ability", "target_kind", "target_token", "cell", "sub"):
                packed[k] = packed[k].long()
            with torch.no_grad():
                enc, _ = encode(net, seen)
                scored = policy_eval(net, enc, dict(packed, available=available()[None]))
            assert log_prob == pytest.approx(float(scored.log_prob[0]), abs=2e-3)
    assert n > 60
    with torch.no_grad():
        enc, _ = encode(net, seen)
        p = net.ability_logits(enc, torch.tanh(net.context_init(enc.core)), available()[None]).softmax(-1)[0].numpy()
    assert np.abs(first / 240 - p).max() < 0.12          # 240 draws


@pytest.mark.gpu
def test_recorded_work_decides_as_the_plain_code(monkeypatch):
    """CUDA graphs, new weights included: python3 -m pytest -m gpu tests/test_actors.py"""
    # The default low-precision convolutions break near ties differently for other batch sizes.
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    plain, fast = small_net(8), small_net(8, "cuda")
    decider = Decider(fast, rows=3, seats=3, seed=0)
    for seed in (8, 9):
        load_vector(fast, network_vector(small_net(seed)))
        load_vector(plain, network_vector(small_net(seed)))
        for t in range(6):
            replies: dict[int, tuple] = {}
            decider.decide([Ask(i, True, 0, True, as_observation(10 * t + i),
                                lambda *reply, i=i: replies.__setitem__(i, reply)) for i in range(3)])
            for i in range(3):
                commands, log_prob, value, _ = alone(plain, as_observation(10 * t + i))
                assert orders(replies[i][0]) == commands
                assert replies[i][1] == pytest.approx(log_prob, abs=1e-3) and replies[i][2] == pytest.approx(value, abs=1e-4)


def test_the_network_process_serves_games_and_bots_apart():
    net, other = small_net(6), small_net(7)
    server = NetworkServer(2, device="cpu", seed=0)
    server.control(("net", "learner", SMALL.__dict__, network_vector(net)))
    states: dict[tuple, tuple] = {}
    for t in range(4):
        if t == 2:
            server.control(("weights", "learner", network_vector(other)))
        # In turn: each game's own bot, then the first game's second bot (self-play).
        for game, seat in ((0, 0), (1, 0), (0, 1)):
            got: list = []
            seen = as_observation(10 * t + 3 * game + seat)
            server.answer([(game, Request(seat, "learner", t == 0, seat, True, True, seen), got.append)])
            commands, log_prob, value, states[game, seat] = alone(other if t >= 2 else net, seen, states.get((game, seat)), seat)
            assert orders(got[0].commands) == commands and got[0].value == pytest.approx(value, abs=1e-4)
    with pytest.raises(ValueError, match="Unknown"):
        server.control(("what", "learner"))


def test_weights_travel_as_a_vector():
    torch.manual_seed(7)
    a, b = CommandNet(SMALL), CommandNet(SMALL)
    load_vector(b, network_vector(a))
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    with pytest.raises(ValueError, match="fit"):
        load_vector(b, network_vector(a)[:-1])


# ----- the trainer's side ----------------------------------------------------------------


def test_collector_trains_once_enough_was_played(settings):
    async def run():
        learner = CommandAgent(**settings)
        ours, theirs = Pipe()
        got: queue.Queue = queue.Queue()        # what the network process would read

        def read():
            try:
                while True:
                    got.put(theirs.recv())
            except (EOFError, OSError):
                pass

        threading.Thread(target=read, daemon=True).start()
        collector = Collector(learner, ours)
        kind, name, cfg, vector = got.get(timeout=10)
        assert (kind, name) == ("net", "learner") and np.array_equal(vector, network_vector(learner.net))
        CommandNet(type(SMALL)(**cfg))
        line = Pipe()
        agent = RemoteAgent(learner, line[0], collector.add)
        agent.apply_curriculum(shaping_scale=0.5, ent_coef=0.01, gamma=0.99)
        collector.agents = [agent]
        player = CommandAgent(**settings)
        for seed in (1, 2):
            assert collector.task is None
            player.rollout_buffer.reset()
            fill(player, 24, seed=seed)
            collector.add(packed_copy(player.rollout_buffer))
        assert collector.task is not None
        await collector.task
        assert learner._shared.ppo_updates_total == 1 and learner.gamma == 0.99
        kind, name, after = got.get(timeout=10)
        assert (kind, name) == ("weights", "learner") and np.array_equal(after, network_vector(learner.net))
        assert not np.array_equal(after, vector)
        stats = agent.pop_stats()
        assert stats["ppo/rollout_steps"] == 48 and stats["ppo/gradient_steps"] > 0
        await collector.close()

    asyncio.run(run())


def gone(process: subprocess.Popen, seconds: float = 15.0) -> bool:
    try:
        process.wait(seconds)
    except subprocess.TimeoutExpired:
        return False
    return True


def test_processes_start_fail_and_end(settings, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    async def run():
        learner = CommandAgent(**settings)
        remote = RemoteGames(learner, 2)
        processes = [remote.processes.network, *remote.processes.games]
        try:
            remote.start()
            remote.processes.games[0].kill()
            with pytest.raises(RuntimeError, match="died"):
                await asyncio.wait_for(remote.agents[0].play(None, "map", 1.0), 20)
            assert processes[0].poll() is None and processes[2].poll() is None     # the others go on
        finally:
            await remote.close()
        assert all(gone(p, 1.0) for p in processes)

    asyncio.run(run())


def test_nothing_is_left_when_the_trainer_is_killed(tmp_path):
    script = tmp_path / "trainer.py"
    script.write_text("import sys, time\nsys.path.insert(0, '.')\nfrom hannibal.processes import GameProcesses\n"
                      "p = GameProcesses(1)\nprint(p.network.pid, p.games[0].pid, flush=True)\ntime.sleep(60)\n")
    trainer = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True,
                               env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin", "HOME": str(tmp_path),
                                    "PYTHONPATH": ":".join(sys.path)})
    assert trainer.stdout is not None
    pids = [int(pid) for pid in trainer.stdout.readline().split()]
    time.sleep(3.0)
    trainer.kill()
    trainer.wait()

    def running(pid: int) -> bool:
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rpartition(")")[2].split()[0] != "Z"
        except OSError:
            return False

    deadline = time.monotonic() + 15
    while any(map(running, pids)) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not any(map(running, pids))


def test_scores():
    from hannibal.actors import SCORES
    assert [SCORES.get(r.name, 0.5) for r in (Result.Victory, Result.Defeat, Result.Tie)] == [1.0, 0.0, 0.5]


def test_memory_is_pushed_out_only_when_short_and_into_zram(tmp_path, monkeypatch):
    from hannibal import memory
    swaps = ("Filename\tType\tSize\tUsed\tPriority\n/dev/zram0 partition 7864316 5767164 100\n"
             "/dev/nvme0n1p7 partition 5000000 0 -1\n")
    assert memory.free_zram_mb(swaps) == pytest.approx(2048, abs=1)      # the disk's doesn't count
    (tmp_path / "memory.reclaim").write_text("")
    monkeypatch.setattr(memory, "_own_group", lambda: tmp_path)
    for available, room, pushed in ((9000, 5000, False), (3000, 1200, False), (3000, 5000, True)):
        monkeypatch.setattr(memory, "available_mb", lambda available=available: available)
        monkeypatch.setattr(memory, "free_zram_mb", lambda room=room: room)
        assert memory.push_unused(600) == pushed
    assert (tmp_path / "memory.reclaim").read_text() == "600M"
