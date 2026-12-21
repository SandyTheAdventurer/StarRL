"""Check scenario balance and that every finished game reaches the report."""

import asyncio
import csv
from collections import Counter
from types import SimpleNamespace

from sc2.data import Result

from tools import teacher_benchmark as bench


def test_matrix_covers_each_race_and_difficulty_once():
    games = list(bench.matrix())
    assert len(games) == 12
    assert {(d, r) for d, r, _, _ in games} == {(d, r) for d in bench.DIFFICULTIES for r in bench.RACES}
    assert Counter(b for _, _, b, _ in games) == dict.fromkeys(bench.BUILDS, 3)
    assert Counter(m for _, _, _, m in games) == dict.fromkeys(bench.MAPS, 4)


def test_csv_keeps_ties_and_refusals(monkeypatch, tmp_path):
    async def fake_game(map_name, players, seconds):
        assert map_name == "AutomatonLE" and seconds == 1800
        teacher = players[0].ai
        teacher.stats.update({"executed": 5, "refused BUILD": 2, "refused TRAIN": 1})
        return Result.Tie

    monkeypatch.setattr(bench, "play_game", fake_game)
    monkeypatch.setattr(bench.TEACHERS["roach_timing"], "time_formatted", property(lambda self: "30:00"))
    args = SimpleNamespace(teachers=["roach_timing"], games=2, minutes=30, csv=tmp_path / "games.csv",
                           matrix=False, difficulty=["VeryHard"], race=["Zerg"], build="Rush", maps=["AutomatonLE"])
    asyncio.run(bench.benchmark(args))
    with args.csv.open() as file:
        rows = list(csv.DictReader(file))
    assert [row["seed"] for row in rows] == ["0", "1"]
    assert all(row["result"] == "Tie" and row["refused"] == "3" for row in rows)
