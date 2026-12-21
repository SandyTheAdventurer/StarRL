# Run 4 Speedling Flood specialist, 21 December 2026

The weighted DAgger experiment finished but lost all twelve live evaluation
games. See [the previous results](weighted.md). This independent experiment
starts from the original update 18,000 weights and specializes the unconditioned
policy to Speedling Flood, the strongest teacher in the December 19 benchmark.

The original teacher recordings contain 41 training games (38 wins and three
losses) and three held-out wins for this teacher. All 44 began Hatchery first.
Keep the original network and ordered teacher list for checkpoint compatibility,
but sample only this teacher's demonstrations with style ID zero. Increase the
opening fraction to 45%, reduce episode-start sampling to 5%, and use the
remaining 50% of windows across the full games. Train up to 6,000 updates at
learning rate 0.00005. This experiment tests whether a consistent demonstration
strategy can restore coherent play. The specialist held-out score uses a
different validation set, so comparisons with multi-teacher loss are limited.
The same 12 live benchmark scenarios provide the stronger comparison.

## Background process and recovery

Started at 12:22 IST. The service has no clock cutoff and finishes after fitting
and the live benchmark.

```sh
systemctl --user status starrl-speedling
tail -f logs/speedling_train.log
alag status logs/hannibal/run4_speedling
```

The dashboard is at http://localhost:6100. Checkpoints, configuration and JSONL
training metrics are stored in `checkpoints/arch5/run4/speedling_specialist/`.
Latest weights and optimizer state are checkpointed atomically every 250
updates. The training worker also saves its current update on a graceful
SIGTERM or SIGINT. To pause the background service, use
`systemctl --user stop starrl-speedling`. To resume fitting after the service is
stopped, use `OMP_NUM_THREADS=2 python3 logs/run4_speedling.py train`. The
background controller can also be relaunched to continue through evaluation.
Live game results are written to `reports/speedling_specialist_full.jsonl`.

## Completed results

Fitting completed all 6,000 updates at 12:51 IST. The live evaluation finished
at 13:06 IST. The held-out score selected the update 250 checkpoint (1.4580).
The final update 6,000 checkpoint scored 1.6913 and is also saved with optimizer
state. The live results below are for update 250.

| Candidate | Easy | Medium | Hard | VeryHard | W–D–L | Hatch first |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2/3 | 2/3 | 0/3 | 0/3 | 4–1–7 | 8/12 |
| Weighted correction | 0/3 | 0/3 | 0/3 | 0/3 | 0–0–12 | 0/12 |
| Speedling specialist | 2/3 | 2/3 | 0/3 | 0/3 | 4–0–8 | 8/12 |

The specialist restored Hatchery-first openings for the matched Terran and Zerg
scenarios. All four wins used that opening. The pool-first Protoss scenarios
all lost. Given the small and partly confounded evaluation set, this does not
establish general superiority over the original baseline. The final checkpoint
has yet to play live games. No PPO gate was passed.
