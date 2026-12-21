# StarRL training handoff for Claude

## Objective and working state

Continue developing the arch5 neural Zerg student so it can consistently beat
Hard, then VeryHard and stronger SC2 opponents. The scripted teachers are
already substantially stronger than the neural student. Use their games as
expert references and judge progress in actual games.

The workspace is `/media/sandy/Stuff/Programming/StarRL`. Read the existing
code and reports before changing the training approach. There are many
uncommitted changes from ongoing development. Preserve them, the recorded
demonstrations, and all existing checkpoints. Create a separate experiment
directory for each new training branch.

As of 21 December 2026, the prior fitting and evaluation runs finished. The
final specialist evaluation was launched at 13:48 IST but the background
services were stopped before any game finished. At the time of this handoff
there are no active `starrl-*` services. Confirm the current state before
launching work, and respect the user's laptop availability and pause requests.

## Architecture and relevant files

- `hannibal/command_net.py`: recurrent arch5 policy with entity, map and scalar
  encoders, autoregressive command heads and an END_STEP label.
- `hannibal/imitation.py`: demonstration loading, recurrent sequence sampling,
  behavior cloning loss, validation and atomic best/latest checkpoint saves.
- `hannibal/student.py`: live student inference, legality checks and command
  execution. Style zero is the unconditioned policy.
- `hannibal/teachers/`: the scripted expert implementations.
  `pressure.py` defines Speedling Flood and Ravager All-in.
- `pretrain.py`, `pretrain.toml`: the normal imitation, DAgger, evaluation and
  PPO pipeline. The current experimental runs intentionally use separate output
  paths and do not start the full pipeline automatically.
- `tools/student_benchmark.py`: fixed-scenario neural student evaluation and
  opening tests. It now also records actual economy and army snapshots every
  game minute through minute ten.
- `data/demos`: original teacher recordings, 165 training and 15 held-out.
  Do not overwrite or rotate this reference dataset during experiments.
- `data/run4_evening/1`: ten DAgger correction games from the original baseline.
- `reports/teacher_benchmark.md`, `reports/evening.md`,
  `reports/weighted.md`, `reports/speedling_specialist.md`: detailed results
  and experiment settings. The companion JSONL files contain individual games.
- `logs/run4_speedling.py`: local experiment controller. It is an ignored
  working file that exists on this laptop.

## Evidence so far

All student tests below used one game per race/map combination at each
difficulty, with matched policy seeds and random computer builds. With three
games per difficulty, the results are preliminary.

| Candidate | Easy | Medium | Hard | VeryHard | Wins / 12 | Hatchery first |
|---|---:|---:|---:|---:|---:|---:|
| Original Run 4 best (18,000) | 2 | 2 | 0 | 0 | 4 | 8 |
| Standard DAgger (4,000) | 2 | 0 | 0 | 0 | 2 | 0 |
| Light DAgger (best at 750) | 0 | 3 | 0 | 0 | 3 | 0 |
| Weighted DAgger (4,000) | 0 | 0 | 0 | 0 | 0 | 0 |
| Speedling specialist (best at 250) | 2 | 2 | 0 | 0 | 4 | 8 |
| Speedling specialist (latest at 6,000) | ? | ? | ? | ? | ? | ? |

The original baseline also had one timeout tie. The specialist at 250 lost
all Pool-first games and won four Hatchery-first games, but opening order,
race and map are confounded in this small schedule.

The teacher benchmark found Speedling Flood won 3/3 VeryHard, 3/3 CheatVision
and 2/3 CheatMoney games. Roach Timing won 3/3, 2/3 and 1/3 respectively.
The Speedling dataset contains 41 training episodes (38 wins, three losses)
and three held-out wins. All 44 started Hatchery first.

DAgger generated 397 Spawning Pool labels in the first two minutes of its
ten correction episodes, compared with 165 across 165 original training
episodes. 375 correction requests followed the previous request two steps
later. The student was acting, so the teachers could repeatedly issue labels
for goals that the student had failed to complete. The loss now optionally
weights bursts of repeated single-tech construction requests as one label
(`correction_repeat_window=4`). This reduced the effective Pool label weight
to 19.81 in the first two minutes. Nevertheless, weighted DAgger lost every
evaluation game and retained the Pool-first collapse. Do not treat this
label imbalance as the proven sole cause.

The specialist was trained from the original 18,000 checkpoint using only
Speedling Flood demonstrations, with 100% style dropout (style zero),
45% opening windows, 5% true starts and 50% full-game windows. Its learning
rate was 0.00005 for 6,000 updates. The best held-out total loss was 1.4580
at 250 updates. At 6,000, the score was 1.6913 and command accuracy was
63.9%, higher than the 56.4% at 250. Held-out loss and live performance
may diverge. We have not tested the final weights in live games yet.

## Checkpoints to preserve

All of these were verified after fitting. `imitation_latest.pt` contains
the optimizer state for resuming, while `imitation_best.pt` provides the
weights selected on held-out loss.

- `checkpoints/arch5/run4/pause/imitation_best.pt` — original best, 18,000
  updates. Use as the reference and initialization for independent experiments.
- `checkpoints/arch5/run4/pause/imitation_latest.pt` — original latest, 23,000.
- `checkpoints/arch5/run4/evening/dagger1/imitation_best.pt` — standard DAgger.
- `checkpoints/arch5/run4/evening/dagger2/imitation_best.pt` — light DAgger.
- `checkpoints/arch5/run4/weighted/imitation_latest.pt` — weighted DAgger
  finished at 4,000.
- `checkpoints/arch5/run4/speedling_specialist/imitation_best.pt` — 250 updates.
- `checkpoints/arch5/run4/speedling_specialist/imitation_latest.pt` — 6,000
  updates, all 150 optimizer state entries saved. This is the immediate
  evaluation candidate. The exact config and validation log are in that folder.

## Immediate next task

1. **Evaluate the final Speedling specialist.** Test the 6,000-update
   checkpoint using the same 12 unconditioned scenarios. The following
   controller starts the benchmark without repeating fitting and records
   progress in ALAG. It creates `reports/speedling_specialist_latest.jsonl`
   (or a timestamped retry file if an incomplete result file already exists).

   ```sh
   cd /media/sandy/Stuff/Programming/StarRL
   systemctl --user list-units 'starrl*'
   systemd-run --user --unit=starrl-speedling-latest \
     --working-directory="$PWD" \
     --setenv="SC2PATH=$PWD/StarCraftII" \
     --setenv=OMP_NUM_THREADS=2 \
     --setenv=PYTHONUNBUFFERED=1 \
     --property=TimeoutStopSec=45s \
     --property="StandardOutput=append:$PWD/logs/speedling_latest_controller.log" \
     --property=StandardError=inherit \
     /usr/bin/python3 logs/run4_speedling.py latest
   ```

   The benchmark can also run directly with a fresh output filename.

   ```sh
   SC2PATH="$PWD/StarCraftII" OMP_NUM_THREADS=2 python3 -m tools.student_benchmark \
     checkpoints/arch5/run4/speedling_specialist/imitation_latest.pt \
     reports/speedling_specialist_latest.jsonl
   ```

   These commands are alternatives for the same benchmark. Run one of them.
   The minute-by-minute telemetry code was added after the previous evaluation
   and has only been syntax-checked and launched successfully, so verify that
   the first game writes its full JSONL row. Check results for crashes or ties
   before interpreting win rates.

2. **Diagnose the first gameplay divergence.** Compare the new student telemetry
   with Speedling Flood's successful recordings. Relevant signals are opening
   Hatchery/Pool/Extractor timing, drone count, bases, larva, minerals and gas,
   supply caps, Queen count, Zergling speed research, army supply and resource
   spending at minutes 2–6. Check whether the student builds the economy,
   gets speed and produces the army on schedule. If the timelines match but
   games are still lost, inspect actual attack/retreat decisions, unit
   selection, target placement and command refusals.

   In the recordings, `scalars` are defined in `hannibal/observation.py`.
   Columns 0, 1, 5, 9 and 10 represent gas / 1000, minerals / 1500,
   drones / 50, army supply / 200 and townhalls / 6. Some scalars are capped.
   The teacher game step is 4 loops at 22.4 loops/sec, so 336 steps are
   roughly one game minute. Use timestamps or the time scalar and compare
   only episodes that are still running at each time point. Decode
   `entities`, `ability` and target arrays as needed for unit counts,
   upgrade timings, and commands. Distinguish actions the teacher requested,
   actions the student attempted, and actual game state.

   When necessary, run the scripted Speedling teacher and student on the same
   scenarios with identical telemetry. Existing benchmarks couple races to
   maps and seeds. Vary those factors independently and repeat promising
   matchups before drawing strong conclusions.

3. **Choose a targeted intervention based on the diagnosis.** If development
   is behind early, investigate learning the build order and economy from
   coherent expert trajectories with appropriate action masks and resource
   availability. If macro works, target army production or combat decisions.
   Consider explicit auxiliary losses or better-designed sampling only
   when the observed failure supports them; preserve calibrated command
   frequency and verify that the intervention changes game behavior. Run short
   controlled experiments from a known checkpoint and evaluate multiple saved
   updates in live games. Avoid simply extending failed DAgger runs or selecting
   a model solely because its validation loss improves. Report uncertainty.

4. **Progress toward PPO using live wins.** The existing pipeline's gate
   requires 19/20 Easy, 16/20 Medium, 12/20 Hard and 6/20 VeryHard wins.
   No Run 4 neural candidate has passed it. Evaluate the most promising
   checkpoint more substantially after it improves the preliminary benchmark.
   If you decide the gate or approach needs changing, explain that decision
   to the user and use live results to support it.

## Monitoring and pausing

The GPU is an RTX 3050 Laptop with about 4 GB VRAM and the laptop has 15 GB RAM.
The previous training fits with batch size 4. Three parallel neural SC2
games have worked. Monitor GPU temperature, memory pressure, disk space and
logs while running longer experiments.

```sh
systemctl --user status starrl-speedling-latest
tail -f logs/speedling_latest_eval.log
alag status logs/hannibal/run4_speedling_latest_eval
```

If the dashboard service is inactive, restore it locally:

```sh
systemd-run --user --unit=starrl-alag \
  --working-directory="$PWD" \
  /home/sandy/.local/bin/alag logs --port 6100 --cache-mb 128
```

The dashboard is http://localhost:6100. Training writes its resumable checkpoint
atomically every 250 updates in the specialist configuration. Its training
worker also handles SIGTERM/SIGINT and saves at the current update. Stop
the appropriate service on request and check the checkpoint survives. For a
paused fitting run, `OMP_NUM_THREADS=2 python3 logs/run4_speedling.py train`
resumes from the latest saved state, using its stored configuration.

Relevant tests before launching a changed trainer:

```sh
OMP_NUM_THREADS=2 python3 -m pytest tests/test_run4.py tests/test_command_net.py tests/test_actions.py -q
```

Keep progress and experiments documented in `reports/`. The user wants
independent implementation, proper evaluations, and concise concrete results.

## AI Arena

The two active ladder submissions are Speedling-Flood-V0 (1589) and
Roach-Timing-V0 (1590). The token is configured locally and `python3 -m
aiarena.api my-bots` can read their ratings and results. Use
`python3 -m aiarena.api replays BOT_ID --limit 10` for available replays.
The README documents packaging, API access and competition rotation. The
user is handling uploads and competition enrollment.
