# Speedling Flood DAgger, 21 December 2026

## Specialist at 6,000 updates

[12 games](speedling_specialist_latest.jsonl): Easy 2/3 (one 30-minute tie), Medium 2/3,
Hard 0/3, VeryHard 0/3; W-D-L 4-1-7, Hatchery first 12/12. The record equals the 18,000
baseline's, so no strength gain is shown.

## First divergence from the teacher

Median over all 12 games against the teacher's 38 recorded wins:

| Minute | Zerglings, teacher / student | Banked gas, teacher / student | Supply cap, teacher / student |
|---|---:|---:|---:|
| 3 | 8 / 7 | 16 / 126 | 44 / 44 |
| 4 | 36 / 24 | 16 / 228 | 60 / 60 |
| 5 | 52 / 26 | 16 / 356 | 68 / 80 |

1. **Missed Spawning Pool.** In three of four CatalystLE/Zerg games no pool stood at two
   minutes. In 18 openings crossing 3 maps, 3 races and 2 seeds, the pool was
   on time (before 85 s) in 11, late in 4 and absent at four minutes in 3. It happened on
   all three maps and against all three races. No pool order was refused. In 8
   on-time openings the probability of Pool as the step's first order jumped to 0.88 or
   more as minerals reached 200. When a drone or Extractor spent
   that money first, the moment passed. The recordings hold no state without a pool after
   about 70 s, so the student never saw how to recover.
2. **Gas.** The teacher takes drones off gas once speed starts. The student keeps mining it.
3. **Overlords.** Supply cap runs ahead of need (116 for 44 supply in one VeryHard game).

## Why the earlier corrections failed (likely)

In the ten earlier correction games, the lategame, macro_hlb and ravager_allin teachers
labelled Pool at 41-46 s, before any Hatchery label, in five of six games, and repeated it
up to 81 times. The student saw them without teacher identity. Only two games
were labelled by Speedling Flood. This is consistent with the Pool-first collapse but has
not been tested on its own.

## Experiment

Three rounds from the 6,000-update specialist, Speedling Flood as the only labeller. Its
decisions depend almost only on the current game state, so its labels stay valid after a
student mistake. Per round: 24 student games (style 0, up to 8 minutes, Easy to VeryHard,
ladder maps without the three benchmark maps), 3,000 updates at 0.00005 with half the
batches from corrections, no repeat weighting, then the 12-game benchmark on the latest
weights.

```sh
systemctl --user status starrl-speedling-dagger
tail -f logs/speedling_dagger.log
systemctl --user stop starrl-speedling-dagger     # pause
```

Rerun `logs/run4_speedling_dagger.py` with the same service command to continue: finished
games, updates and evaluations are kept. Corrections are in `data/speedling_dagger`,
checkpoints in `checkpoints/arch5/run4/speedling_dagger`, results in
`reports/speedling_dagger{1,2,3}.jsonl`.

## Round 1 result: worse, stopped before round 2

[12 games](speedling_dagger1.jsonl): 0-0-12, Pool first in 7/12. Two of the 24 correction
games were on Acid Plant (its "(2)" file name passed the filter), a benchmark map. The
filter is fixed.

`tools/opening_probe.py` scores openings on recordings without playing. "Premature" is the
expected number of Pool orders before the teacher's Hatchery order, on 3 held-out games:

| Checkpoint | Premature | Pool first in 12 games |
|---|---:|---:|
| Specialist 6,000 | 0.02 | 0 |
| Baseline 18,000 | 0.83 | 4 |
| Round 1 | 0.95 | 7 |
| Weighted five-teacher DAgger | 3.05 | 12 |

Because the student doesn't carry them out, the teacher repeats all kinds of requests. Per
game, corrections against demonstrations: HARVEST_GATHER 460 / 28, injects 301 / 25, creep
255 / 12, Hatchery 49 / 1.8, Pool 17 / 1.0.

## Retrain on the same games

Service `starrl-speedling-gentle`, log `logs/speedling_gentle.log`. Bursts of any repeated
order weigh one label in all ("one") or the square root of their length ("sqrt"), with 25%
correction batches, from the specialist. Four correction games are held out (both Acid
Plant games, one Interloper, one Mech Depot).

Result: neither is good enough, and no games were played with them. "Recovery" is the number
of Pool orders to expect while the Pool is missing and the teacher keeps asking for one (one
held-out game, one training game; round 1 trained on both).

| Checkpoint | Premature | Recovery, held out | Recovery, training |
|---|---:|---:|---:|
| Specialist 6,000 | 0.03 | 0.02 | 0.00 |
| Round 1 | 0.66 | 25 | 15 |
| "one", 2,000 updates | 0.03 | 0.07 | 0.03 |
| "sqrt", 2,000 updates | 0.03 | 0.20 | 0.66 |

Strong corrections teach recovery and bring back the early Pool; gentle ones do neither. RL
starts from the specialist instead ([review of the RL code](rl_review.md)).
