"""The arch5 action API (hannibal/actions.py), the recorder (hannibal/demos.py) and the
Teacher rules, without a game."""

import asyncio
import time

import numpy as np
import pytest
from sc2.ids.ability_id import AbilityId
from sc2.position import Point2

from hannibal import actions as A
from hannibal.actions import (
    ABILITIES,
    END_STEP,
    MAX_COMMANDS,
    Command,
    EncodedCommand,
    InvalidCommand,
    MapGrid,
    StepContext,
    Target,
    TargetKind,
)
from hannibal.demos import Demo, DemoRecorder, iter_demos, ring_files, trim_ring
from hannibal.observation import (
    N_OWN_TOKENS,
    N_SCALARS,
    N_SPATIAL_CHANNELS,
    N_TOKEN_FEATURES,
    N_TOKENS,
    Observation,
)

GRID = MapGrid(8.0, 4.0, 140.0, 128.0)
I = A.ABILITY_INDEX

# Own slots 0-2: larva, larva, drone; slot 3: a queen. Token 248 is an enemy, 249 a geyser.
LARVA_A, LARVA_B, DRONE, QUEEN, ENEMY, GEYSER, HATCH = 101, 102, 103, 104, 201, 301, 105


def make_context() -> StepContext:
    own = np.zeros(N_OWN_TOKENS, dtype=np.uint64)
    own[:4] = [LARVA_A, LARVA_B, DRONE, QUEEN]
    own[200] = HATCH
    tokens = np.zeros(N_TOKENS, dtype=np.uint64)
    tokens[:N_OWN_TOKENS] = own
    tokens[248] = ENEMY
    tokens[249] = GEYSER
    larva = frozenset({I[AbilityId.LARVATRAIN_DRONE], I[AbilityId.LARVATRAIN_ZERGLING]})
    available = [frozenset()] * N_OWN_TOKENS
    available[0] = available[1] = larva
    available[2] = frozenset({I[AbilityId.ATTACK], I[AbilityId.MOVE], I[AbilityId.HARVEST_GATHER],
                              I[AbilityId.ZERGBUILD_SPAWNINGPOOL], I[AbilityId.ZERGBUILD_EXTRACTOR]})
    available[3] = frozenset({I[AbilityId.ATTACK], I[AbilityId.EFFECT_INJECTLARVA],
                              I[AbilityId.FUNGALGROWTH_FUNGALGROWTH]})
    return StepContext(GRID, own, tokens, available)


# ----- the table ------------------------------------------------------------

def test_table_is_frozen_in_shape():
    assert ABILITIES[END_STEP].ability is None
    names = [s.ability for s in ABILITIES[1:]]
    assert len(names) == len(set(names)), "an ability is in the table twice"
    assert A.N_ABILITIES == 98 and A.ACTION_API_VERSION == 1
    # The first entries are fixed for good: recordings store their indices.
    assert [s.ability for s in ABILITIES[1:4]] == [AbilityId.ATTACK, AbilityId.MOVE, AbilityId.PATROL]
    for spec in ABILITIES:
        if spec.kind == "build":
            assert spec.builds is not None and spec.target in (Target.POINT, Target.UNIT)


@pytest.mark.parametrize("specific, generic", [
    ("ATTACK_ATTACK", "ATTACK"), ("SCAN_MOVE", "ATTACK"), ("BURROWDOWN_ROACH", "BURROWDOWN"),
    ("BURROWUP_LURKER", "BURROWUP"), ("HARVEST_GATHER_DRONE", "HARVEST_GATHER"),
    ("RESEARCH_ZERGMELEEWEAPONSLEVEL2", "RESEARCH_ZERGMELEEWEAPONS"),
    ("BUILD_CREEPTUMOR_TUMOR", "BUILD_CREEPTUMOR"), ("SPORECRAWLERROOT_SPORECRAWLERROOT", "MORPH_ROOT"),
    ("LARVATRAIN_ROACH", "LARVATRAIN_ROACH"),
])
def test_specific_abilities_map_to_their_entry(specific, generic):
    index_map = A.generic_index_map()
    assert ABILITIES[index_map[AbilityId[specific].value]].ability == AbilityId[generic]


# ----- the grid ---------------------------------------------------------------

def test_grid_round_trip_and_precision():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = Point2((rng.uniform(8, 148), rng.uniform(4, 132)))
        cell, sub = GRID.encode(p)
        q = GRID.decode(cell, sub)
        assert abs(q.x - p.x) <= 140 / 256 / 2 + 1e-9 and abs(q.y - p.y) <= 128 / 256 / 2 + 1e-9
        assert GRID.encode(q) == (cell, sub)


def test_grid_layout_is_row_major_from_bottom_left():
    assert GRID.encode((8.0, 4.0)) == (0, 0)
    assert GRID.encode((147.99, 131.99)) == (64 * 64 - 1, 15)
    cell, _ = GRID.encode((8.0 + 140 / 64 * 1.5, 4.0))
    assert cell == 1
    cell, _ = GRID.encode((8.0, 4.0 + 128 / 64 * 1.5))
    assert cell == 64
    assert GRID.encode((-50.0, 500.0))[0] == 63 * 64   # outside points clamp to the edge


# ----- encoding ---------------------------------------------------------------

@pytest.mark.parametrize("command, kind", [
    (Command(AbilityId.LARVATRAIN_ZERGLING, (LARVA_B, LARVA_A)), TargetKind.NONE),
    (Command(AbilityId.ATTACK, (DRONE, QUEEN), Point2((60.3, 70.9))), TargetKind.POINT),
    (Command(AbilityId.ATTACK, (QUEEN,), ENEMY, queued=True), TargetKind.TOKEN),
    (Command(AbilityId.EFFECT_INJECTLARVA, (QUEEN,), HATCH), TargetKind.TOKEN),
    (Command(AbilityId.FUNGALGROWTH_FUNGALGROWTH, (QUEEN,), ENEMY), TargetKind.TOKEN),   # a unit as a point
    (Command(AbilityId.ZERGBUILD_EXTRACTOR, (DRONE,), GEYSER), TargetKind.TOKEN),
    (Command(AbilityId.ZERGBUILD_SPAWNINGPOOL, (DRONE,), Point2((40.0, 40.0))), TargetKind.POINT),
])
def test_commands_round_trip(command, kind):
    context = make_context()
    encoded = context.encode(command)
    assert encoded.target_kind == kind
    assert list(encoded.units) == sorted(encoded.units)
    decoded = context.decode(encoded)
    assert decoded.ability == command.ability and set(decoded.units) == set(command.units)
    assert decoded.queued == command.queued
    if kind == TargetKind.POINT:
        assert decoded.target == GRID.round(command.target)
    else:
        assert decoded.target == command.target
    assert context.encode(decoded) == encoded


@pytest.mark.parametrize("command, reason", [
    (Command(AbilityId.LARVATRAIN_ROACH, (LARVA_A,)), "can't use it"),
    (Command(AbilityId.LARVATRAIN_DRONE, ()), "no units"),
    (Command(AbilityId.LARVATRAIN_DRONE, (999,)), "not an own token"),
    (Command(AbilityId.LARVATRAIN_DRONE, (LARVA_A, LARVA_A)), "twice"),
    (Command(AbilityId.LARVATRAIN_DRONE, (LARVA_A,), Point2((1, 1))), "takes no target"),
    (Command(AbilityId.ATTACK, (DRONE,)), "needs a target"),
    (Command(AbilityId.EFFECT_INJECTLARVA, (QUEEN,), Point2((50, 50))), "needs a unit target"),
    (Command(AbilityId.ATTACK, (DRONE,), 424242), "not an entity token"),
    (Command(AbilityId.ZERGBUILD_SPAWNINGPOOL, (DRONE, QUEEN), Point2((50, 50))), "exactly one"),
    (Command(AbilityId.LARVATRAIN_DRONE, (DRONE,)), "can't use it"),
    (Command(AbilityId.EFFECT_SPRAY_ZERG, (DRONE,)), "not in the action table"),
])
def test_invalid_commands_are_refused(command, reason):
    with pytest.raises(InvalidCommand, match=reason):
        make_context().encode(command)


def test_masks():
    context = make_context()
    mask = context.ability_mask()
    assert mask[END_STEP] and mask[I[AbilityId.LARVATRAIN_DRONE]] and mask[I[AbilityId.EFFECT_INJECTLARVA]]
    assert not mask[I[AbilityId.LARVATRAIN_ROACH]]
    bits = context.availability_bits()
    assert bits.shape == (N_OWN_TOKENS, A.N_ABILITIES)
    assert bits[0, I[AbilityId.LARVATRAIN_DRONE]] and not bits[2, I[AbilityId.LARVATRAIN_DRONE]]
    assert context.can(AbilityId.ATTACK, QUEEN) and not context.can(AbilityId.ATTACK, LARVA_A)


def test_pack_and_unpack_commands():
    context = make_context()
    commands = [
        context.encode(Command(AbilityId.LARVATRAIN_DRONE, (LARVA_A, LARVA_B))),
        context.encode(Command(AbilityId.ATTACK, (QUEEN,), Point2((90, 20)), queued=True)),
        context.encode(Command(AbilityId.ATTACK, (DRONE,), ENEMY)),
    ]
    packed = A.pack_commands(commands, N_OWN_TOKENS)
    assert packed["ability"][3] == END_STEP
    assert A.unpack_commands(packed) == commands
    with pytest.raises(ValueError):
        A.pack_commands(commands * (MAX_COMMANDS // len(commands) + 1), N_OWN_TOKENS)


# ----- the recorder -----------------------------------------------------------

def fake_observation(seed: int) -> Observation:
    rng = np.random.default_rng(seed)
    entities = np.zeros((N_TOKENS, N_TOKEN_FEATURES), dtype=np.float32)
    entities[:10] = rng.random((10, N_TOKEN_FEATURES))
    tags = make_context().token_tags.copy()
    return Observation(
        spatial=rng.random((N_SPATIAL_CHANNELS, 64, 64)).astype(np.float32),
        scalars=rng.random(N_SCALARS).astype(np.float32),
        entities=entities,
        token_tags=tags,
    )


def test_a_recorded_game_reads_back(tmp_path):
    context = make_context()
    recorder = DemoRecorder(tmp_path, "example", held_out=0)
    recorder.start(map="TestMap")
    steps = [
        [context.encode(Command(AbilityId.LARVATRAIN_DRONE, (LARVA_A,)))],
        [],
        [context.encode(Command(AbilityId.ATTACK, (QUEEN, DRONE), Point2((70, 70)))),
         context.encode(Command(AbilityId.EFFECT_INJECTLARVA, (QUEEN,), HATCH))],
    ]
    observations = [fake_observation(i) for i in range(len(steps))]
    for t, (obs, commands) in enumerate(zip(observations, steps)):
        recorder.add(obs, context, commands, reward=0.25 * t)
    path = recorder.finish("Victory")
    assert path is not None and path.parent.name == "example"

    demo = Demo(path)
    assert len(demo) == 3
    assert demo.meta["result"] == "Victory" and demo.meta["map"] == "TestMap"
    assert demo.meta["api_version"] == A.ACTION_API_VERSION
    for t, (obs, commands) in enumerate(zip(observations, steps)):
        assert A.unpack_commands(demo.commands(t)) == commands
        assert np.array_equal(demo.available(t), context.availability_bits())
        assert np.abs(demo.spatial(t) - obs.spatial).max() <= 0.5 / 255 + 1e-6
        assert np.allclose(demo.arrays["entities"][t], obs.entities, atol=1e-3)
        assert np.array_equal(demo.arrays["token_tags"][t], obs.token_tags)
    assert np.allclose(demo.arrays["reward"], [0.0, 0.25, 0.5])


def _record_games(root, teacher, n, held_out, ring_bytes=10**12):
    paths = []
    for i in range(n):
        recorder = DemoRecorder(root, teacher, ring_bytes=ring_bytes, held_out=held_out)
        recorder.start()
        recorder.add(fake_observation(i), make_context(), [], 0.0)
        paths.append(recorder.finish("Tie"))
        time.sleep(0.01)
    return paths


def test_the_ring_deletes_oldest_first_and_keeps_the_held_out_set(tmp_path):
    paths = _record_games(tmp_path, "example", 6, held_out=2)
    held = [p for p in paths if "heldout" in p.parts]
    assert held == paths[:2]
    ring = ring_files(tmp_path)
    assert ring == paths[2:]
    one = ring[0].stat().st_size
    deleted = trim_ring(tmp_path, ring_bytes=int(one * 2.5))
    assert deleted == paths[2:4]
    assert all(p.exists() for p in held)
    assert list(iter_demos(tmp_path, held_out=True)) == held
    assert list(iter_demos(tmp_path)) == paths[4:]


def test_an_empty_game_writes_nothing(tmp_path):
    recorder = DemoRecorder(tmp_path, "example")
    recorder.start()
    assert recorder.finish("Defeat") is None
    assert not list(tmp_path.rglob("*.npz"))


# ----- teacher rules ----------------------------------------------------------

class _Spy:
    def __init__(self):
        self.executed = []


def _run_step(monkeypatch, teacher, spy):
    import hannibal.teachers.base as base

    async def fake_observe(bot, grid, index_map):
        return fake_observation(0), make_context()

    async def fake_execute(bot, grid, command):
        spy.executed.append(command)
        return True

    monkeypatch.setattr(base, "observe", fake_observe)
    monkeypatch.setattr(base, "execute", fake_execute)
    monkeypatch.setattr(type(teacher), "_compute_step_reward", lambda self: 0.0)
    teacher.grid = GRID
    asyncio.run(teacher.on_step(0))


def test_a_teacher_cannot_order_units_directly():
    from hannibal.teachers import DirectOrderError, Teacher

    class Sneaky(Teacher):
        name = "sneaky"

    with pytest.raises(DirectOrderError):
        Sneaky().do(object())
    assert Sneaky().unit_command_uses_self_do is False


def test_extra_commands_are_dropped_and_counted(monkeypatch, tmp_path):
    from hannibal.teachers import Teacher

    class Busy(Teacher):
        name = "busy"

        def decide(self):
            return [Command(AbilityId.ATTACK, (QUEEN,), Point2((50 + i, 50))) for i in range(MAX_COMMANDS + 3)]

    recorder = DemoRecorder(tmp_path, "busy", held_out=0)
    recorder.start()
    teacher = Busy(recorder=recorder)
    spy = _Spy()
    _run_step(monkeypatch, teacher, spy)
    assert len(spy.executed) == MAX_COMMANDS
    assert teacher.stats["dropped"] == 3
    path = recorder.finish("Tie")
    assert path is not None
    demo = Demo(path)
    assert len(A.unpack_commands(demo.commands(0))) == MAX_COMMANDS


def test_invalid_commands_raise_when_strict_and_are_skipped_otherwise(monkeypatch):
    from hannibal.teachers import Teacher

    class Wrong(Teacher):
        name = "wrong"

        async def decide(self):     # decide may be a coroutine
            return [Command(AbilityId.LARVATRAIN_ROACH, (LARVA_A,)),
                    Command(AbilityId.LARVATRAIN_DRONE, (LARVA_A,))]

    with pytest.raises(InvalidCommand):
        _run_step(monkeypatch, Wrong(strict=True), _Spy())
    teacher, spy = Wrong(strict=False), _Spy()
    _run_step(monkeypatch, teacher, spy)
    assert teacher.stats["invalid"] == 1
    assert [c.ability for c in spy.executed] == [AbilityId.LARVATRAIN_DRONE]


def test_every_teacher_is_registered_by_name():
    from hannibal.teachers import TEACHERS, Teacher

    assert TEACHERS and all(issubclass(c, Teacher) and c.name == n for n, c in TEACHERS.items())


def test_encoded_command_defaults():
    e = EncodedCommand(1, (0,), TargetKind.NONE)
    assert e.target_token == -1 and e.cell == -1 and e.sub == -1 and not e.queued
