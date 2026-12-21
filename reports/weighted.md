# Run 4 weighted correction experiment, 21 December 2026

The experiment started from the original Run 4 best checkpoint at update 18,000.
It reuses the ten student-controlled correction games from December 20 and the
165 training and 15 held-out original demonstration games. It uses the same
30% correction fraction, 0.00005 learning rate and 4,000 updates as the standard
correction run in [the previous comparison](evening.md).

The loss now gives each closely repeated request for a single tech structure a
total weight of one. Requests for the same tech construction ability separated
by up to four game steps are grouped over the full recording before sampling
training windows. The weights apply to ability, selection, target, fine
placement and queue losses, with the original denominators and accuracy
metrics. Original demonstrations, held-out samples, END labels and all other
commands retain their original weight. This is a heuristic for repeated
unfulfilled construction goals.

| Construction command | Raw labels (first 120 seconds) | Effective weight |
|---|---:|---:|
| Spawning Pool | 397 | 19.81 |
| Roach Warren | 14 | 3.00 |
| Hatchery | 3 | 3.00 |
| Extractor | 8 | 8.00 |

The 53 targeted command, action and Run 4 tests passed before launch.

## Running and recovery

The service started at 10:39 IST and is capped at 11:56 IST. The local ALAG
dashboard is at http://localhost:6100. It records training and both live
benchmarks. The best model is saved separately from the resumable model with
optimizer state. Latest checkpoints are written atomically every 250 updates.

```sh
systemctl --user status starrl-weighted
tail -f logs/weighted_train.log
alag status logs/hannibal/run4_weighted
```

The experiment uses `checkpoints/arch5/run4/weighted/config.json` for its
configuration. When no service is using the same checkpoint directory, the
training-only stage can resume using:

```sh
OMP_NUM_THREADS=2 python3 logs/run4_weighted.py train
```

Outputs are `imitation_best.pt`, `imitation_latest.pt` and
`imitation_log.jsonl` in the weighted checkpoint directory. The controller then
tests the best checkpoint in 12 unconditioned games and 12 matched opening
trials. Results are under `reports/weighted_full.jsonl` and
`reports/weighted_paired.jsonl`. The PPO evaluation gate remains in place.

## Completed results

Fitting completed at 11:05 IST and both evaluations ended at 11:34 IST before
the power cut. The best and latest checkpoints loaded at update 4,000, and the
latest contains all 150 optimizer state entries.

| Candidate | Held-out score ↓ | Easy wins | Medium wins | Hard wins | VeryHard wins | Pool first |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2.2952 | 2/3 | 2/3 | 0/3 | 0/3 | 4/12 |
| Standard correction | 2.3261 | 2/3 | 0/3 | 0/3 | 0/3 | 12/12 |
| Light correction | 2.2720 | 0/3 | 3/3 | 0/3 | 0/3 | 12/12 |
| Weighted correction | 2.3104 | 0/3 | 0/3 | 0/3 | 0/3 | 12/12 |

The weighted model lost all twelve games. It also opened Pool first in every
paired opening trial, regardless of style. Downweighting repeated tech requests
alone did not solve the live behavior problem. The baseline remains the
reference checkpoint. The next experiment focuses on a single coherent expert
strategy using the original demonstration data.
