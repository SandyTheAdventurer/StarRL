"""Offline checks for the scripted arch5 teachers and StepPlan helper."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from hannibal.actions import ABILITY_INDEX, MAX_COMMANDS, MapGrid, StepContext
from hannibal.teachers import (
    TEACHERS,
    DirectOrderError,
    LateGameTeacher,
    MacroHlbTeacher,
    MutaLingBaneTeacher,
    RavagerAllInTeacher,
    RoachTimingTeacher,
    SpeedlingFloodTeacher,
)
from hannibal.teachers.common import StepPlan
from test_actions import DRONE, ENEMY, GEYSER, HATCH, LARVA_A, LARVA_B, QUEEN, make_context


def test_all_new_teachers_registered():
    for key, cls in (
        ("roach_timing", RoachTimingTeacher),
        ("macro_hlb", MacroHlbTeacher),
        ("lategame", LateGameTeacher),
        ("muta_ling_bane", MutaLingBaneTeacher),
        ("ravager_allin", RavagerAllInTeacher),
        ("speedling_flood", SpeedlingFloodTeacher),
    ):
        assert TEACHERS[key] is cls
        assert cls().unit_command_uses_self_do is False


def test_new_teachers_forbid_direct_orders():
    for cls in TEACHERS.values():
        with pytest.raises(DirectOrderError):
            cls().do(object())


def test_step_plan_respects_budget_tokens_and_max_commands():
    teacher = RoachTimingTeacher(strict=True)
    teacher.context = make_context()
    teacher.minerals = 300
    teacher.vespene = 0
    teacher.supply_left = 2

    plan = StepPlan(teacher)
    # 2 larva available, 2 supply -> affordable_count caps at 2 drones (costs 100m, leaving 200m).
    assert plan.affordable_count(AbilityId.LARVATRAIN_DRONE, 5) == 2
    assert plan.add(AbilityId.LARVATRAIN_DRONE, (LARVA_A, LARVA_B))
    # Remaining budget is now 200m, 0 supply: another drone train must fail.
    assert not plan.add(AbilityId.LARVATRAIN_DRONE, (LARVA_A,))
    # Unknown target tag (not in token_slot) is refused safely before encode().
    assert not plan.add(AbilityId.EFFECT_INJECTLARVA, (QUEEN,), target=999999)
    # Valid target tag in token_slot succeeds.
    assert plan.add(AbilityId.EFFECT_INJECTLARVA, (QUEEN,), target=HATCH)
    # Point target with valid unit succeeds (costs 200m, leaving 0m).
    assert plan.add(AbilityId.ZERGBUILD_SPAWNINGPOOL, (DRONE,), target=Point2((40.0, 40.0)))
    # Only 1 slot left up to MAX_COMMANDS (4).
    assert plan.remaining == MAX_COMMANDS - 3
    # Geyser target in token_slot (with 0m left) is refused by cost check for extractor (25m).
    assert not plan.add(AbilityId.ZERGBUILD_EXTRACTOR, (DRONE,), target=GEYSER)
    # Attack with already-used queen in this step is skipped.
    assert not plan.add(AbilityId.ATTACK, (QUEEN,), target=ENEMY)
    assert len(plan.commands) <= MAX_COMMANDS


def test_rebuild_state_reconstructs_enemy_intel(monkeypatch):
    teacher = LateGameTeacher()
    e_struct = SimpleNamespace(position=Point2((100.0, 100.0)))
    monkeypatch.setattr(type(teacher), "enemy_start_locations", property(lambda _self: [Point2((120.0, 120.0))]))
    teacher.enemy_structures = [e_struct]  # type: ignore[assignment]
    teacher.units = SimpleNamespace(of_type=lambda *_: SimpleNamespace(ready=[]))  # type: ignore[assignment]
    monkeypatch.setattr(teacher, "is_visible", lambda _pos: False)
    teacher.rebuild_state()
    assert Point2((100.0, 100.0)) in teacher._known_enemy_bases
    assert Point2((120.0, 120.0)) in teacher._known_enemy_bases
    assert not teacher._attacking


def test_step_plan_tracks_research_costs_and_blocks_overspend():
    from hannibal.actions import ABILITY_INDEX
    from hannibal.teachers.common import COSTS

    assert COSTS[AbilityId.RESEARCH_ZERGLINGMETABOLICBOOST] == (100, 100, 0)
    assert COSTS[AbilityId.RESEARCH_GROOVEDSPINES] == (100, 100, 0)

    teacher = MacroHlbTeacher(strict=True)
    ctx = make_context()
    # Allow HATCH slot (200) to also run RESEARCH_ZERGLINGMETABOLICBOOST for this budget check.
    ctx.available[200] = ctx.available[200] | {ABILITY_INDEX[AbilityId.RESEARCH_ZERGLINGMETABOLICBOOST]}
    teacher.context = ctx
    teacher.minerals = 100
    teacher.vespene = 100
    teacher.supply_left = 4

    plan = StepPlan(teacher)
    assert plan.add(AbilityId.LARVATRAIN_DRONE, (LARVA_A,))
    assert plan.minerals == 50
    # After spending 50m on a drone in the same step, 100m research must be rejected.
    assert not plan.add(AbilityId.RESEARCH_ZERGLINGMETABOLICBOOST, (HATCH,))


class _FakeUnits(list):
    """Minimal burnysc2 Units stand-in for offline army logic unit tests."""

    @property
    def amount(self) -> int:
        return len(self)

    @property
    def ready(self) -> _FakeUnits:
        return self

    @property
    def idle(self) -> _FakeUnits:
        return _FakeUnits(u for u in self if u.is_idle)

    @property
    def first(self):
        return self[0]

    @property
    def center(self) -> Point2:
        if not self:
            return Point2((0.0, 0.0))
        return Point2((
            sum(u.position.x for u in self) / len(self),
            sum(u.position.y for u in self) / len(self),
        ))

    def filter(self, fn) -> _FakeUnits:
        return _FakeUnits(u for u in self if fn(u))

    def of_type(self, types) -> _FakeUnits:
        return _FakeUnits(u for u in self if u.type_id in types)

    def closer_than(self, dist: float, pos: Point2) -> _FakeUnits:
        target_pos = pos.position if hasattr(pos, "position") else pos
        return _FakeUnits(u for u in self if u.position.distance_to(target_pos) < dist)

    def closest_to(self, pos: Point2):
        target_pos = pos.position if hasattr(pos, "position") else pos
        return min(self, key=lambda u: u.position.distance_to(target_pos))

    def __call__(self, unit_type) -> _FakeUnits:
        return self.of_type({unit_type})


class _FakeUnit(SimpleNamespace):
    def __int__(self) -> int:
        return int(self.tag)


def _fake_unit(
    tag: int,
    type_id: UnitTypeId,
    pos: Point2,
    *,
    health: float,
    shield: float = 0.0,
    ground_dps: float = 10.0,
    air_dps: float = 0.0,
    ground_range: float = 5.0,
    air_range: float = 0.0,
    can_attack_air: bool = False,
    is_idle: bool = True,
    is_moving: bool = False,
    is_attacking: bool = False,
):
    return _FakeUnit(
        tag=tag,
        type_id=type_id,
        position=pos,
        health=health,
        shield=shield,
        ground_dps=ground_dps,
        air_dps=air_dps,
        ground_range=ground_range,
        air_range=air_range,
        armor_upgrade_level=0,
        shield_upgrade_level=0,
        attack_upgrade_level=0,
        can_attack_air=can_attack_air,
        is_flying=False,
        is_hallucination=False,
        is_structure=False,
        is_ready=True,
        is_active=True,
        is_idle=is_idle,
        is_moving=is_moving,
        is_attacking=is_attacking,
        orders=[],
        distance_to=lambda other: pos.distance_to(other.position if hasattr(other, "position") else other),
    )


def _make_teacher_context(own_units, enemy_base):
    all_own = list(own_units)
    avail = frozenset({
        ABILITY_INDEX[AbilityId.ATTACK],
        ABILITY_INDEX[AbilityId.MOVE],
        ABILITY_INDEX[AbilityId.STOP],
    })
    own_tags = np.array([u.tag for u in all_own], dtype=np.int64)
    token_tags = np.array([u.tag for u in all_own] + [enemy_base.tag], dtype=np.int64)
    return StepContext(
        grid=MapGrid(0.0, 0.0, 160.0, 160.0),
        own_tags=own_tags,
        token_tags=token_tags,
        available=[avail for _ in all_own],
    )


def _setup_army_teacher(monkeypatch, own_units, enemy_units, *, time: float = 400.0, supply_used: float = 150.0):
    teacher = MacroHlbTeacher(strict=True)
    rally_hatch = SimpleNamespace(
        tag=9001,
        position=Point2((30.0, 30.0)),
        is_ready=True,
        distance_to=lambda o: Point2((30.0, 30.0)).distance_to(o.position if hasattr(o, "position") else o),
    )
    enemy_base = SimpleNamespace(tag=9002, type_id=UnitTypeId.NEXUS, position=Point2((120.0, 120.0)), is_ready=True, is_flying=False, is_structure=True, distance_to=lambda o: Point2((120.0, 120.0)).distance_to(o.position if hasattr(o, "position") else o))
    teacher.context = _make_teacher_context(list(own_units) + [rally_hatch], enemy_base)
    teacher._test_rally_hatch = rally_hatch  # type: ignore[attr-defined]
    teacher._test_enemy_base = enemy_base  # type: ignore[attr-defined]
    teacher.minerals = 500
    teacher.vespene = 300
    teacher.supply_left = 40
    teacher.supply_used = supply_used
    teacher._test_time = time  # type: ignore[attr-defined]
    monkeypatch.setattr(type(teacher), "time", property(lambda s: getattr(s, "_test_time", 400.0)))
    monkeypatch.setattr(type(teacher), "start_location", property(lambda _s: Point2((20.0, 20.0))))
    monkeypatch.setattr(type(teacher), "enemy_start_locations", property(lambda _s: [Point2((120.0, 120.0))]))
    teacher.townhalls = _FakeUnits([rally_hatch])  # type: ignore[assignment]
    teacher.units = _FakeUnits(own_units)  # type: ignore[assignment]
    teacher.enemy_units = _FakeUnits(enemy_units)  # type: ignore[assignment]
    teacher.enemy_structures = _FakeUnits([enemy_base])  # type: ignore[assignment]
    teacher._known_enemy_bases = [Point2((120.0, 120.0))]
    monkeypatch.setattr(teacher, "is_visible", lambda _pos: False)
    return teacher


def test_remembered_enemy_army_blocks_blind_attack(monkeypatch):
    # Weak Zergling/Hydra force above attack_supply (70 supply) at rally.
    own = [
        _fake_unit(100 + i, UnitTypeId.HYDRALISK, Point2((35.0, 35.0)), health=90.0, ground_dps=20.4, can_attack_air=True)
        for i in range(36)
    ]
    # Strong Protoss deathball seen earlier with Colossi and Immortals.
    enemies = [
        _fake_unit(500 + i, UnitTypeId.COLOSSUS, Point2((90.0, 90.0)), health=200.0, shield=150.0, ground_dps=18.7, ground_range=7.0)
        for i in range(12)
    ]
    teacher = _setup_army_teacher(monkeypatch, own, enemies, time=260.0)
    teacher._record_seen_enemies()
    # Long-unseen enemy (180 seconds later, 0 visible enemies) stays remembered.
    teacher._test_time = 440.0  # type: ignore[attr-defined]
    teacher.enemy_units = _FakeUnits([])  # type: ignore[assignment]
    teacher._record_seen_enemies()
    teacher._step_count = 100

    plan = StepPlan(teacher)
    teacher._manage_army(plan, attack_supply=68.0, keep_attack_supply=36.0)
    assert not teacher._attacking
    assert all(cmd.target != Point2((120.0, 120.0)) for cmd in plan.commands)

    # Once our army grows strong enough to beat the remembered enemy by margin, push commits.
    grown = own + [
        _fake_unit(200 + i, UnitTypeId.HYDRALISK, Point2((35.0, 35.0)), health=90.0, ground_dps=20.4, can_attack_air=True)
        for i in range(55)
    ]
    teacher.units = _FakeUnits(grown)  # type: ignore[assignment]
    teacher.context = _make_teacher_context(grown + [teacher._test_rally_hatch], teacher._test_enemy_base)  # type: ignore[attr-defined]
    teacher._step_count = 110
    plan2 = StepPlan(teacher)
    teacher._manage_army(plan2, attack_supply=68.0, keep_attack_supply=36.0)
    assert teacher._attacking
    assert any(cmd.ability == AbilityId.ATTACK for cmd in plan2.commands)


def test_approach_retreat_and_regrow_lock_on_large_army(monkeypatch):
    # Large 65-unit forward army (~80 supply > old <55 cap, supply_used=185 >= old <180 skip).
    own = [
        _fake_unit(100 + i, UnitTypeId.ZERGLING, Point2((75.0, 75.0)), health=35.0, ground_dps=10.0, ground_range=0.1, is_idle=False, is_attacking=True)
        for i in range(60)
    ] + [
        _fake_unit(160 + i, UnitTypeId.HYDRALISK, Point2((73.0, 73.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=False, is_attacking=True)
        for i in range(25)
    ]
    # Stronger enemy ball spotted 23 units ahead of army_center (outside old radius 18, within approach lookahead).
    enemies = [
        _fake_unit(500 + i, UnitTypeId.COLOSSUS, Point2((91.0, 91.0)), health=200.0, shield=150.0, ground_dps=18.7, ground_range=7.0)
        for i in range(18)
    ] + [
        _fake_unit(600 + i, UnitTypeId.STALKER, Point2((91.0, 91.0)), health=80.0, shield=80.0, ground_dps=9.7, ground_range=6.0)
        for i in range(16)
    ]
    teacher = _setup_army_teacher(monkeypatch, own, enemies, time=500.0, supply_used=185.0)
    teacher._attacking = True
    teacher._step_count = 200
    retreat_supply = teacher._combat_supply()

    plan = StepPlan(teacher)
    teacher._manage_army(plan, attack_supply=68.0, keep_attack_supply=36.0)
    assert not teacher._attacking
    assert teacher._retreating
    assert teacher._retreat_regrow_supply >= retreat_supply * 1.1  # capped at 194 non-army room or 1.3x
    assert any(cmd.ability == AbilityId.MOVE for cmd in plan.commands)

    # Next step: enemies no longer ahead, supply still > attack_supply, yet retreat lock holds attacking out!
    teacher.enemy_units = _FakeUnits([])  # type: ignore[assignment]
    teacher._step_count = 215
    plan_locked = StepPlan(teacher)
    teacher._manage_army(plan_locked, attack_supply=68.0, keep_attack_supply=36.0)
    assert teacher._retreating
    assert not teacher._attacking
    assert all(cmd.ability != AbilityId.ATTACK for cmd in plan_locked.commands)

    # Even once regrouped at rally, before 1.3x regrowth retreat remains locked (remembered peak cleared on kill).
    regrouped_small = [
        _fake_unit(100 + i, UnitTypeId.ZERGLING, Point2((35.0, 35.0)), health=35.0, ground_dps=10.0, ground_range=0.1, is_idle=True)
        for i in range(60)
    ] + [
        _fake_unit(160 + i, UnitTypeId.HYDRALISK, Point2((35.0, 35.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=True)
        for i in range(25)
    ]
    teacher.units = _FakeUnits(regrouped_small)  # type: ignore[assignment]
    teacher._peak_enemy_power = 0.0
    teacher._peak_enemy_units = {}
    teacher._step_count = 230
    plan_not_regrown = StepPlan(teacher)
    teacher._manage_army(plan_not_regrown, attack_supply=68.0, keep_attack_supply=36.0)
    assert teacher._retreating
    assert not teacher._attacking

    # Once regrouped at rally AND grown to >= _retreat_regrow_supply, lock releases and attack resumes.
    regrown = regrouped_small + [
        _fake_unit(260 + i, UnitTypeId.HYDRALISK, Point2((35.0, 35.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=True)
        for i in range(15)
    ]
    teacher.units = _FakeUnits(regrown)  # type: ignore[assignment]
    teacher.context = _make_teacher_context(regrown + [teacher._test_rally_hatch], teacher._test_enemy_base)  # type: ignore[attr-defined]
    teacher._step_count = 240
    plan_unlocked = StepPlan(teacher)
    teacher._manage_army(plan_unlocked, attack_supply=68.0, keep_attack_supply=36.0)
    assert not teacher._retreating
    assert teacher._attacking
    assert any(cmd.ability == AbilityId.ATTACK for cmd in plan_unlocked.commands)


def test_reinforcements_wait_for_group_and_stage_until_tight(monkeypatch):
    # Forward main push stretched across the approach (fast lings ran ahead of hydras).
    front_lings = [
        _fake_unit(100 + i, UnitTypeId.ZERGLING, Point2((103.0, 103.0)), health=35.0, ground_dps=10.0, ground_range=0.1, is_idle=False, is_attacking=True)
        for i in range(10)
    ]
    back_hydras = [
        _fake_unit(120 + i, UnitTypeId.HYDRALISK, Point2((84.0, 84.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=False, is_attacking=True)
        for i in range(18)
    ]
    # Single idle reinforcement hatched near rally (35, 35) must NOT attack-move alone to (120, 120).
    single_reinf = _fake_unit(300, UnitTypeId.HYDRALISK, Point2((35.0, 35.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=True)

    teacher = _setup_army_teacher(monkeypatch, front_lings + back_hydras + [single_reinf], [], time=420.0)
    teacher._attacking = True
    teacher._step_count = 300
    plan = StepPlan(teacher)
    teacher._manage_army(plan, attack_supply=68.0, keep_attack_supply=36.0)

    # 1) Single reinforcement stays held at rally, never ordered to enemy target (120, 120).
    assert all(single_reinf.tag not in cmd.units for cmd in plan.commands)
    assert all(cmd.target != Point2((120.0, 120.0)) for cmd in plan.commands)
    assert teacher._staging_active

    # 2) Add a full reinforcement wave at rally (8 units) and tighten main_force at staging point.
    tight_main = [
        _fake_unit(100 + i, UnitTypeId.ZERGLING, Point2((100.0, 100.0)), health=35.0, ground_dps=10.0, ground_range=0.1, is_idle=True)
        for i in range(10)
    ] + [
        _fake_unit(120 + i, UnitTypeId.HYDRALISK, Point2((97.0, 97.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=True)
        for i in range(18)
    ]
    rally_wave = [
        _fake_unit(300 + i, UnitTypeId.HYDRALISK, Point2((35.0, 35.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=True)
        for i in range(8)
    ]
    teacher2 = _setup_army_teacher(monkeypatch, tight_main + rally_wave, [], time=425.0)
    teacher2._attacking = True
    teacher2._staging_active = True
    teacher2._step_count = 320
    plan2 = StepPlan(teacher2)
    teacher2._manage_army(plan2, attack_supply=68.0, keep_attack_supply=36.0)

    assert not teacher2._staging_active
    target_cmds = [cmd for cmd in plan2.commands if cmd.ability == AbilityId.ATTACK and cmd.target == Point2((120.0, 120.0))]
    reinf_cmds = [cmd for cmd in plan2.commands if cmd.ability == AbilityId.ATTACK and cmd.target != Point2((120.0, 120.0))]
    assert len(target_cmds) == 1 and len(target_cmds[0].units) == 28
    assert len(reinf_cmds) == 1 and len(reinf_cmds[0].units) == 8


def test_staging_timeout_has_cooldown_and_lurkers_skip_base_defense(monkeypatch):
    # Spread main force in staging zone whose staging timer expired must commit and stay on cooldown.
    front = [
        _fake_unit(100 + i, UnitTypeId.ZERGLING, Point2((103.0, 103.0)), health=35.0, ground_dps=10.0, ground_range=0.1, is_idle=True)
        for i in range(10)
    ]
    back = [
        _fake_unit(120 + i, UnitTypeId.HYDRALISK, Point2((84.0, 84.0)), health=90.0, ground_dps=20.4, can_attack_air=True, is_idle=True)
        for i in range(18)
    ]
    teacher = _setup_army_teacher(monkeypatch, front + back, [], time=420.0)
    teacher._attacking = True
    teacher._staging_active = True
    teacher._staging_start_step = 100
    teacher._step_count = 146

    plan = StepPlan(teacher)
    teacher._manage_army(plan, attack_supply=68.0, keep_attack_supply=36.0)
    assert not teacher._staging_active
    assert teacher._last_stage_done_step == 146
    assert any(cmd.target == Point2((120.0, 120.0)) for cmd in plan.commands)

    # Very next step must NOT re-enter staging while marching into the target.
    teacher._step_count = 147
    teacher._manage_army(StepPlan(teacher), attack_supply=68.0, keep_attack_supply=36.0)
    assert not teacher._staging_active

    # Burrowed Lurkers must never receive point-target ATTACK orders during base defense.
    lurker = _fake_unit(400, UnitTypeId.LURKERMPBURROWED, Point2((32.0, 32.0)), health=200.0, ground_dps=14.0, ground_range=9.0, is_idle=True)
    roach = _fake_unit(401, UnitTypeId.ROACH, Point2((32.0, 32.0)), health=145.0, ground_dps=11.2, ground_range=4.0, is_idle=True)
    raider = _fake_unit(501, UnitTypeId.STALKER, Point2((40.0, 40.0)), health=80.0, shield=80.0, ground_dps=9.7, ground_range=6.0)
    teacher_def = _setup_army_teacher(monkeypatch, [lurker, roach], [raider], time=420.0)
    teacher_def._step_count = 200
    plan_def = StepPlan(teacher_def)
    teacher_def._manage_army(plan_def, attack_supply=68.0, keep_attack_supply=36.0)
    assert any(roach.tag in cmd.units for cmd in plan_def.commands)
    assert all(lurker.tag not in cmd.units for cmd in plan_def.commands)


def test_unfinished_natural_counts_once(monkeypatch):
    teacher = RoachTimingTeacher()
    teacher.townhalls = SimpleNamespace(amount=2, ready=SimpleNamespace(amount=1))
    monkeypatch.setattr(teacher, "already_pending", lambda kind: int(kind == UnitTypeId.HATCHERY))
    assert teacher._hatchery_count() == 2


@pytest.mark.parametrize(("supply", "expected"), [(16, False), (19, True)])
def test_second_overlord_leaves_room_for_natural(monkeypatch, supply, expected):
    teacher = RoachTimingTeacher()
    teacher.context = make_context()
    teacher.minerals = 300
    teacher.vespene = 0
    teacher.supply_used = supply
    teacher.supply_cap = 22
    teacher.supply_left = 22 - supply
    teacher.townhalls = _FakeUnits([])
    teacher.larva = _FakeUnits([_FakeUnit(tag=LARVA_A)])
    teacher.context.available[0] = frozenset({ABILITY_INDEX[AbilityId.LARVATRAIN_OVERLORD]})
    monkeypatch.setattr(teacher, "already_pending", lambda kind: 0)
    plan = StepPlan(teacher)
    teacher._ensure_supply(plan)
    assert bool(plan.commands) == expected


def test_only_one_overlord_leaves_to_scout(monkeypatch):
    ov = _fake_unit(101, UnitTypeId.OVERLORD, Point2((20, 20)), health=200)
    teacher = _setup_army_teacher(monkeypatch, [ov], [], time=0)
    teacher.game_info = SimpleNamespace(map_center=Point2((80, 80)))
    teacher._step_count = 1
    plan = StepPlan(teacher)
    teacher._scout(plan)
    assert plan.commands[0].ability == AbilityId.MOVE
    teacher._step_count = 200
    teacher._test_time = 36
    second = StepPlan(teacher)
    teacher._scout(second)
    assert not second.commands


def test_detector_follows_push_without_counting_as_combat_supply(monkeypatch):
    front = _fake_unit(101, UnitTypeId.ROACH, Point2((90, 90)), health=145)
    rear = _fake_unit(102, UnitTypeId.ROACH, Point2((32, 32)), health=145)
    detector = _fake_unit(103, UnitTypeId.OVERSEER, Point2((30, 30)), health=200)
    teacher = _setup_army_teacher(monkeypatch, [front, rear, detector], [])
    teacher._attacking = True
    plan = StepPlan(teacher)
    teacher._escort_army(plan)
    assert teacher._combat_supply() == 4
    assert len(plan.commands) == 1
    move = plan.commands[0]
    assert move.ability == AbilityId.MOVE
    assert move.target.distance_to(front.position) == pytest.approx(3)


def test_reinforcements_guard_mineral_line_during_push(monkeypatch):
    front = [_fake_unit(i, UnitTypeId.ROACH, Point2((90, 90)), health=145) for i in range(1, 36)]
    guard = _fake_unit(101, UnitTypeId.ROACH, Point2((40, 40)), health=145, is_idle=False, is_attacking=True)
    raid = _fake_unit(102, UnitTypeId.ZEALOT, Point2((31, 31)), health=100)
    teacher = _setup_army_teacher(monkeypatch, [*front, guard], [raid])
    teacher._attacking = True
    teacher._step_count = 80
    plan = StepPlan(teacher)
    teacher._manage_army(plan, attack_supply=66, keep_attack_supply=34)
    assert teacher._attacking
    assert [list(cmd.units) for cmd in plan.commands if cmd.target == raid.position] == [[guard.tag]]
    assert any(front[0].tag in cmd.units and guard.tag not in cmd.units for cmd in plan.commands)


@pytest.mark.parametrize("danger", [True, False])
def test_mutas_raid_workers_and_avoid_turrets(monkeypatch, danger):
    flock = _FakeUnits([
        _fake_unit(tag, UnitTypeId.MUTALISK, Point2((100, 100)), health=120)
        for tag in range(1, 7)
    ])
    ling = _fake_unit(20, UnitTypeId.ZERGLING, Point2((30, 30)), health=35)
    worker = _fake_unit(21, UnitTypeId.SCV, Point2((106, 106)), health=45)
    turret = _fake_unit(22, UnitTypeId.MISSILETURRET, Point2((103, 103)), health=250)
    bot = MutaLingBaneTeacher()
    bot.context = _make_teacher_context([*flock, ling], worker)
    bot.units = _FakeUnits([*flock, ling])
    bot.enemy_units = _FakeUnits([worker])
    bot.enemy_structures = _FakeUnits([turret] if danger else [])
    bot._step_count = 24
    bot.minerals = bot.vespene = bot.supply_left = 0
    monkeypatch.setattr(_FakeUnits, "tags", property(lambda units: {u.tag for u in units}), raising=False)
    monkeypatch.setattr(bot, "_rally_point", lambda: ling.position)
    monkeypatch.setattr(bot, "_enemy_threats_near_base", lambda radius: _FakeUnits())
    plan = StepPlan(bot)
    bot._raid(plan)
    assert bot._combat_units() == [ling]
    assert len(plan.commands) == 1
    cmd = plan.commands[0]
    assert set(cmd.units) == flock.tags
    assert cmd.ability == (AbilityId.MOVE if danger else AbilityId.ATTACK)
    assert cmd.target == (ling.position if danger else worker.position)


@pytest.mark.parametrize(("cls", "parent", "end"), [
    (SpeedlingFloodTeacher, MacroHlbTeacher, 340),
    (RavagerAllInTeacher, RoachTimingTeacher, 360),
])
@pytest.mark.parametrize("air", [True, False])
def test_pressure_openings_transition(monkeypatch, cls, parent, end, air):
    import asyncio
    from unittest.mock import AsyncMock

    bot = cls()
    monkeypatch.setattr(cls, "time", property(lambda _: 200 if air else end))
    monkeypatch.setattr(bot, "_enemy_has_air_or_cloak", lambda: air)
    follow_up = AsyncMock()
    monkeypatch.setattr(parent, "decide_style", follow_up)
    plan = StepPlan(bot)
    asyncio.run(bot.decide_style(plan))
    follow_up.assert_awaited_once_with(plan)
