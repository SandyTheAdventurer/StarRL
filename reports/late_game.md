# Late game, goals and handover, 22 December 2026

All win counts are against the built-in AI, from matched games: same opponent, race, build and
map for every model. p is a two-sided sign test on the matchups with different results.

## RL helped, then stopped helping

[50 matchups](rl_vs_start.jsonl), `tools/rl_vs_start.py`, speedling2 snapshot 26 against the
imitation student it started from:

| Opponent | Start | RL |
|---|---:|---:|
| Medium | 11/20 | 14/20 |
| MediumHard | 4/30 | 17/30 |

21 matchups to 5, p = 0.002. The run's own win rate was flat after the first hours. speedling3
(8192-step batches, a process per game) was flat too: 69-46 over 115 games, 38/59 against
Medium and 9/33 against MediumHard. Both runs win before 12 minutes or hardly at all:
speedling3 won 61 of 65 games shorter than 12 minutes and 3 of 31 longer than 16.

Gradients of single 1024-step rollouts barely agree (mean cosine 0.010 +/- 0.010), so an update
needs roughly 100 of them.

## Why it loses long games

At 5:40 Speedling Flood switches from zerglings to the macro_hlb plan. The student never did.
Medians at 10 minutes: army supply 68 for the teacher and 43 for the student, drones 54 and 45,
bases 4 and 2. Only 12 of the teacher's 41 recordings last past 8 minutes, and training spent
half its windows on openings.

## Teaching the late game (`tools/late_game.py`)

Imitation of play after 5:40 from speedling_flood and macro_hlb, with a KL penalty that holds
play before 5:40 to the RL model. [40 matchups](late_game_matched.jsonl) each
([round 2](late_game2_matched.jsonl)):

| | RL model | Round 1 | Round 2 |
|---|---:|---:|---:|
| Medium | 5/10 | 4/10 | 5/10 |
| MediumHard | 8/20 | 9/20 | 4/20 |
| Hard | 0/10 | 2/10 | 1/10 |
| Won before 8 min | 6/7 | 7/7 | 2/3 |
| Won after 12 min | 2/21 | 3/20 | 4/27 |
| Supply at 10 min (median) | 45 | 78 | 71 |

Round 1 (`checkpoints/arch5_late/best.pt`) builds a much larger economy without winning clearly
more. It never saved for a Lair: most Lair orders in the recordings come before 5:40, where
round 1 didn't look. Round 2 added windows leading up to the tech buildings. Half its long
games then had a Hydralisk Den, but late (9.3 min) and hardly used, and it lost early strength.
Use round 1.

## Goals as an input (`tools/goals.py`): not followed

A goal was given through the style input and learned from recordings labelled with what the
teacher did. In [30 games](goals_check.jsonl) of the first version the goals changed almost
nothing. The second version (one plan per game, the goal added to the core, orders of other
plans penalised) moved the odds a little on held-out games, not enough: at the moment for a
Roach Warren its share was 0.26 with the roach goal and 0.18 with the flood goal.

## A teacher plays the opening, then the model takes over

[20 matchups](handover_check.jsonl), `python3 -m tools.matched tools/handover_check.toml`, round 1
model:

| Opening by | Handover | Won | Alone, same matchups |
|---|---:|---:|---:|
| roach_timing | 5:00 | 12/20 | 9/20 |
| macro_hlb | 7:00 | 17/20 | 9/20 |

macro_hlb: 8 matchups to 0, p = 0.008. The model goes on with the plan it is given: roaches in
all 20 roach games, hydralisks in all 20 macro games. It knows these late games but doesn't get
there by itself. Next: RL with handovers that come earlier as it wins more.
